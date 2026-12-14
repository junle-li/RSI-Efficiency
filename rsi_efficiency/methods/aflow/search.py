"""AFlow graph mutations, score-weighted parent sampling and experience."""

from __future__ import annotations

import ast
import math
import re
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING

from rsi_efficiency.common import ROOT, atomic_json, digest, read_json
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.episodes import InvalidCandidate
from rsi_efficiency.evolution import SCORE_ALLOWANCE, Comparison, RoundTasks
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.aflow.evidence import EdgeEvidence
from rsi_efficiency.methods.aflow.experience import Families
from rsi_efficiency.methods.aflow.graph import bundle
from rsi_efficiency.methods.aflow.proposal import StalledReads, propose_graph
from rsi_efficiency.methods.candidate import H0, Candidate

if TYPE_CHECKING:
    from rsi_efficiency.search import Search

FIELDS = ("modification", "graph", "prompt")
EXPRESSION = re.compile(r"<(modification|graph|prompt)>(.*?)</\1>", re.DOTALL)


@dataclass(frozen=True, slots=True)
class Node:
    candidate: Candidate
    utility: float


def parse(text: str, parent: Candidate) -> tuple[Candidate, str]:
    pairs = EXPRESSION.findall(text)
    fields = {name: content.strip() for name, content in pairs}
    if len(pairs) != len(FIELDS) or set(fields) != set(FIELDS):
        raise ValueError("Return the three complete GraphOptimize fields")
    edits = 0
    for name in ("graph", "prompt"):
        previous = parent.definition[name].strip().splitlines()
        updated = fields[name].splitlines()
        matcher = SequenceMatcher(a=previous, b=updated, autojunk=False)
        edits += sum(max(j - i, b - a) for op, i, j, a, b in matcher.get_opcodes() if op != "equal")
    if not 0 < edits <= 5:
        raise ValueError("An AFlow mutation changes one to five source lines")
    decisions = sum(
        isinstance(
            node,
            (
                ast.If,
                ast.IfExp,
                ast.For,
                ast.Try,
                ast.ExceptHandler,
                ast.Match,
                ast.comprehension,
                ast.BoolOp,
            ),
        )
        for node in ast.walk(ast.parse(fields["graph"]))
    )
    if decisions >= 10:
        raise ValueError("AFlow graph complexity exceeds ten")
    source = bundle(parent.definition["domain"], fields["graph"], fields["prompt"])
    return Candidate("AFlow", source), fields["modification"]


class InvalidProposal(ValueError):
    """A submitted edit failed the graph contract."""


def propose_candidate(search, parent, records, baseline, current, families, folder):
    raw = propose_graph(search, parent, records, baseline, current, families, folder)
    path = folder / "proposal.json"
    saved = read_json(path)
    try:
        if saved.get("final_submission_only") and EXPRESSION.sub("", raw).strip():
            raise ValueError("The final reply must contain only the three GraphOptimize fields")
        return parse(raw, parent)
    except (ValueError, SyntaxError, RecursionError) as exc:
        if not saved.get("final_submission_only"):
            raise InvalidProposal(str(exc)) from exc
        detail = f"Invalid graph on the final submission-only call: {exc}"
        atomic_json(path, {**saved, "exit_reason": "read_no_progress", "detail": detail})
        raise StalledReads(detail) from exc


def utility(root: Measurement, current: Measurement, tolerance: float) -> float:
    floor = max(0, root.quality - tolerance)
    if current.quality + 1e-12 < floor:
        return 0.49 * current.quality / floor
    return 0.5 + 0.5 * root.tokens / max(1, root.tokens + current.tokens)


def draw(search: Search, nodes: list[Node]) -> Node:
    choices = sorted(nodes, key=lambda node: -node.utility)[:4]
    maximum = choices[0].utility
    weights = [math.exp(20 * (node.utility - maximum)) for node in choices]
    total = sum(weights)
    probabilities = [0.3 / len(choices) + 0.7 * weight / total for weight in weights]
    return search.rng.choices(choices, weights=probabilities, k=1)[0]


def root_graph(domain: str) -> Candidate:
    folder = ROOT / "configs/aflow" / domain / "round_1"
    return Candidate(
        "AFlow", bundle(domain, (folder / "graph.py").read_text(), (folder / "prompt.py").read_text())
    )


def _report(comparison: Comparison, evidence: EdgeEvidence) -> dict:
    return {**comparison.record(), **evidence.record()}


def _evaluate(
    search: Search, tasks: RoundTasks, parent: Candidate, child: Candidate, edge: dict, checkpoint: Path | None = None,
) -> Node | None:
    binding = ([parent.id, child.id, search.seeds.test, [r.task_id for r in tasks.n]]
               if checkpoint is not None else None)
    if checkpoint is not None and checkpoint.exists():
        saved = read_json(checkpoint)
        report = saved["n"]
        if saved["binding"] != binding or saved["sha256"] != digest([binding, report]):
            raise ValueError("Frozen AFlow screen differs from the generating edge")
        if [(r["task_id"], r["seed"]) for r in report["pairs"]] != [(r.task_id, search.seeds.test) for r in tasks.n]:
            raise ValueError("Frozen AFlow screen differs from its sampled tasks")

        def arm_rows(name: str, candidate: Candidate) -> Measurement:
            return Measurement(candidate, [Observation(Trial(row["task_id"], row["seed"], **row[name],
                                                               answer=None, metrics={}), ()) for row in report["pairs"]])
        first = Comparison(arm_rows("h0", H0), arm_rows("parent", parent), arm_rows("child", child))
        first_effect = EdgeEvidence.from_record(report)
        if (saved["screen_passed"], saved["triggered"]) != (first.screen_passed, first_effect.triggered):
            raise ValueError("Frozen AFlow screening decisions differ from their evidence")
        edge["n"] = report
    else:
        first = search.compare(parent, child, tasks.n, stage="n")
        if first.parent.candidate != parent or first.child.candidate != child:
            raise ValueError("AFlow evidence must use the actual generating parent and child")
        first_effect = EdgeEvidence.compare(first.parent, first.child)
        edge["n"] = _report(first, first_effect)
        if checkpoint is not None:
            atomic_json(checkpoint, {"binding": binding, "n": edge["n"], "sha256": digest([binding, edge["n"]]),
                                     "screen_passed": first.screen_passed, "triggered": first_effect.triggered})
    if not first.screen_passed or not first_effect.triggered:
        edge["reason"] = (
            "no_changed_workflow_triggered" if not first_effect.triggered else "parent_screen_failed"
        )
        return None

    extra = search.compare(parent, child, tasks.m, stage="m")
    if extra.parent.candidate != parent or extra.child.candidate != child:
        raise ValueError("AFlow expansion changed the paired candidate identities")
    extra_effect = EdgeEvidence.compare(extra.parent, extra.child)
    edge["m"] = _report(extra, extra_effect)
    combined = first.combine(extra)
    effect = EdgeEvidence(first_effect.tasks + extra_effect.tasks)
    edge["n+m"] = _report(combined, effect)
    if not combined.qualified or effect.savings <= 0:
        edge["reason"] = "no_attributable_net_savings" if effect.savings <= 0 else "pooled_gate_failed"
        return None
    edge["reason"] = "qualified"
    return Node(child, utility(combined.h0, combined.child, SCORE_ALLOWANCE / len(combined.child.observations)))


def optimize(search: Search) -> None:
    root = root_graph(search.cell.benchmark)
    # For the root, parent and H0 are the very same archived executions.
    nodes = [Node(root, 0.75)]
    families = Families(search.work / "aflow", root.id, search.rounds, search.cursor.get("families"))
    if state := search.cursor:
        nodes = [Node(Candidate(**node["candidate"]), node["utility"]) for node in state["nodes"]]

    def commit(improved):
        search.cursor = {"nodes": [asdict(node) for node in nodes], "families": families.index}
        search.finish_round(improved)

    for number in count(search.rounds + 1):
        search.check_round()
        tasks = search.round_tasks(number)
        parent = draw(search, nodes).candidate
        execution_parent = H0 if parent == root else parent
        folder = search.work / "aflow" / f"{number:04d}"
        try:
            current = search.parent_evidence(execution_parent, tasks.n)
        except InvalidCandidate as error:
            search.reject(execution_parent, error)
            edge = {
                "round": number, "parent": parent.id, "execution_parent": execution_parent.id, "reason": "invalid_parent", "failure": error.record(),
                "child_executed": False, "n": None, "m": None, "n+m": None,
            }
            atomic_json(folder / "evaluation.json", edge)
            families.add(number, edge)
            commit(False)
            continue
        baseline = current if execution_parent == H0 else search.evolve(H0, tasks.n)
        edge = {"round": number, "parent": parent.id, "execution_parent": execution_parent.id,
                "n": None, "m": None, "n+m": None}
        qualified = False
        try:
            candidate, change = propose_candidate(search, parent, tasks.n, baseline, current, families, folder)
        except StalledReads as error:
            edge.update(reason="read_no_progress", detail=str(error))
        except InvalidProposal as error:
            edge.update(reason="invalid_proposal", detail=str(error))
        else:
            edge.update(candidate=candidate.id, change=change)
            if candidate.id == root.id or not search.propose(candidate):
                edge["reason"] = "duplicate"
            else:
                try:
                    winner = _evaluate(search, tasks, execution_parent, candidate, edge,
                                       search.work / "current" / folder.name / "screen.json")
                except InvalidCandidate as error:
                    failed = candidate if error.role == "child" else H0 if error.role == "h0" else execution_parent
                    search.reject(failed, error)
                    edge.update(
                        reason="invalid_graph" if error.role == "child" else "invalid_parent",
                        detail=str(error), failure=error.record(),
                        child_stage_executed=error.role == "child",
                    )
                else:
                    if winner is not None:
                        nodes.append(winner)
                        search.nominate(candidate)
                        qualified = True
        atomic_json(folder / "evaluation.json", edge)
        families.add(number, edge)
        commit(qualified)
