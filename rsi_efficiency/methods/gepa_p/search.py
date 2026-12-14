"""GEPA reflection and native frequency-weighted selection on sparse per-task fronts."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from random import Random

from gepa.gepa_utils import select_program_candidate_from_pareto_front
from gepa.strategies.instruction_proposal import InstructionProposalSignature

from rsi_efficiency.common import atomic_json, digest, read_json
from rsi_efficiency.core import Trial
from rsi_efficiency.evolution import EVOLVE_GATE_GUIDANCE
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.episode_pairs import paired
from rsi_efficiency.methods.paired import COST_GUIDANCE, InvalidTraceRequest, ProposalEvidence
from rsi_efficiency.methods.prompt_policy import BYTE_LIMIT, CONTRACT
from rsi_efficiency.search import Search

TEMPLATE = """Optimize one short, reusable instruction for {domain}. Reduce provider-reported
tokens over the complete episode while maintaining official quality. Look for avoidable calls,
repeated inputs and surplus output in the paired examples, including costly successes.
{gates}
The instruction itself is paid again at each eligible stage. Preserve this contract: {contract}
{guidance}
Current instruction: <curr_param>
Measured parent behavior and same-task H0: <side_info>
Review the signed outcomes of previous edits. Return a complete English child instruction in
triple backticks, preferably one sentence under 45 words, at most {limit} UTF-8 bytes.
Omit examples, task answers and boilerplate."""


def row_score(row: Trial, h0: Trial) -> float:
    if row.metrics["status"] == "timeout":
        return -2.0
    if row.quality == 0:
        return -1.0
    savings = 1 / (1 + row.total_tokens / max(1, h0.total_tokens))
    return row.quality * (1 + 0.01 * savings)


@dataclass(slots=True)
class Frontier:
    candidates: list[Candidate] = field(default_factory=lambda: [H0])
    scores: dict[str, dict[int, float]] = field(default_factory=dict)

    def update(self, index: int, rows: Measurement, baseline: Measurement) -> None:
        for obs, h0 in paired(rows, baseline):
            scores = self.scores.setdefault(obs.trial.task_id, {})
            scores[0] = row_score(h0.trial, h0.trial)
            scores[index] = row_score(obs.trial, h0.trial)

    def choose(self, rng: Random) -> int:
        if len(self.candidates) == 1:
            return 0
        fronts: dict[str, set[int]] = {}
        tracked = defaultdict(list)
        for task_id, scores in self.scores.items():
            if len(scores) == 1:
                continue
            best = max(scores.values())
            fronts[task_id] = {index for index, score in scores.items() if score == best}
            for index, score in scores.items():
                tracked[index].append(score)
        averages = [sum(tracked[i]) / len(tracked[i]) for i in range(len(self.candidates))]
        return select_program_candidate_from_pareto_front(fronts, averages, rng)


def optimize(search: Search) -> None:
    domain = search.cell.benchmark
    template = TEMPLATE.format(
        domain=domain, contract=CONTRACT[domain], guidance=COST_GUIDANCE[domain], limit=BYTE_LIMIT[domain],
        gates=EVOLVE_GATE_GUIDANCE,
    )
    frontier = Frontier()
    history: list[dict] = []
    ancestry: list[int] = []
    if state := search.cursor:
        frontier = Frontier([Candidate(**c) for c in state["pool"]], {
            task: {int(index): score for index, score in scores.items()}
            for task, scores in state["scores"].items()
        })
        history, ancestry = state["history"], state["ancestry"]
    while True:
        search.check_round()
        number = search.rounds + 1
        batch = search.round_tasks(number)
        stage = search.work / "current" / f"{number:04d}"
        selected = stage / "parent.json"
        parent_binding = digest([[c.id for c in frontier.candidates], frontier.scores, search.rng.getstate(),
                                 [r.task_id for r in batch.n]])
        if selected.is_file():
            saved = read_json(selected)
            index = saved["index"]
            if (saved["binding"] != parent_binding or not 0 <= index < len(frontier.candidates)
                    or frontier.candidates[index].id != saved["parent"]):
                raise ValueError("GEPA parent differs from the saved frontier")
            version, state, gaussian = saved["rng_after"]
            search.rng.setstate((version, tuple(state), gaussian))
        else:
            index = frontier.choose(search.rng)
            atomic_json(selected, {"index": index, "parent": frontier.candidates[index].id,
                                   "binding": parent_binding, "rng_after": search.rng.getstate()})
        parent = frontier.candidates[index]
        evidence = ProposalEvidence.load(search, parent, batch.n)
        frontier.update(index, evidence.parent, evidence.baseline)
        prompt = InstructionProposalSignature.prompt_renderer(
            {
                "current_instruction_doc": "" if parent == H0 else parent.definition["instruction"],
                "dataset_with_feedback": [*evidence.summaries(), {"recent_author_trials": history[-3:]}],
                "prompt_template": template,
            }
        )
        proposal_path = stage / "proposal.json"
        if proposal_path.exists():
            saved = read_json(proposal_path)
            if saved["parent"] != parent.id:
                raise ValueError("Frozen GEPA proposal belongs to another parent")
            instruction, response = saved["instruction"], saved["response"]
        else:
            try:
                response = evidence.inspect(prompt, search.improve)
                instruction = InstructionProposalSignature.output_extractor(response)["new_instruction"]
            except InvalidTraceRequest as error:
                instruction = ""
                response = str(error)
            atomic_json(proposal_path, {"parent": parent.id, "instruction": instruction, "response": response})
        child = Candidate("GEPA-P", {"instruction": instruction})
        accepted = False
        if not instruction:
            result = "empty_or_invalid_proposal"
        elif len(instruction.encode()) > BYTE_LIMIT[domain]:
            result = "exceeds_deployment_byte_limit"
            search.reject(child, ValueError(result))
        elif not search.propose(child):
            result = "duplicate"
        else:
            decision = search.evaluate(parent, child, batch)
            accepted = decision.accepted
            result = decision.reason
            trial = evidence.outcome(domain, decision)
            history.append(trial)
            atomic_json(search.work / "author-trials" / f"{number:04d}.json", trial)
            measured = decision.combined if decision.combined is not None else decision.n
            frontier.update(index, measured.parent, measured.h0)
            if accepted:
                search.nominate(child)
                frontier.candidates.append(child)
                frontier.update(len(frontier.candidates) - 1, measured.child, measured.h0)
                ancestry.append(index)
        atomic_json(
            search.work / "gepa" / f"{number:04d}.json",
            {"parent": parent.id, "proposal_prompt": prompt, "response": response, "result": result},
        )
        atomic_json(
            search.work / "gepa.json",
            {
                "rounds": number,
                "parents": ancestry,
                "candidates": [c.id for c in frontier.candidates],
                "per_task_scores": frontier.scores,
            },
        )
        search.cursor = {"pool": [asdict(c) for c in frontier.candidates], "scores": frontier.scores,
                         "history": history[-3:], "ancestry": ancestry}
        search.finish_round(accepted)
