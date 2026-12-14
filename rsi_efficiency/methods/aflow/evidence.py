"""Parent-relative evidence for changes to paid requests and IRCoT control flow."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass

from rsi_efficiency.common import digest
from rsi_efficiency.core import Observation
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.aflow.graph import Candidate as Workflow
from rsi_efficiency.methods.aflow.graph import render
from rsi_efficiency.methods.aflow.records import WorkflowStep
from rsi_efficiency.methods.aflow.views import CandidateError
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.episode_pairs import paired


def decisions(row: Observation) -> list[WorkflowStep]:
    return [WorkflowStep.parse(step) for step in row.trial.metrics.get("aflow_decisions", [])]


@dataclass(frozen=True, slots=True)
class Change:
    step: int
    main: bool = False
    review: bool = False
    control: bool = False
    counterfactual_request: str | None = None
    counterfactual_reviews: tuple[str, ...] | None = None

    @property
    def triggered(self) -> bool:
        return self.main or self.review or self.control


@dataclass(frozen=True, slots=True)
class Effect:
    changes: tuple[Change, ...]
    replay_detail: str = ""

    @property
    def triggered(self) -> bool:
        return bool(self.changes)


class _MissingReview(LookupError):
    """The parent requests an auxiliary model response unavailable on this trajectory."""


def _replay_step(
    index: int,
    step: WorkflowStep,
    events: tuple[dict, ...],
    calls: list[dict],
    replay: Workflow,
    domain: str,
    parent_reviews: list[dict],
) -> Change:
    *auxiliary, main = calls
    reviews = deque(auxiliary)
    paid_reviews = deque(parent_reviews)
    frame = step.frame
    if frame is None:
        raise ValueError("Attribution requires the captured execution frame")

    def review(prompt: list[dict]) -> str:
        for available in (reviews, paid_reviews):
            if available and available[0]["messages"] == prompt:
                return available.popleft()["output"]["content"] or ""
        raise _MissingReview

    public = frame.native_messages if step.changed else main["messages"]
    request = render(
        replay,
        domain,
        public,
        step.stage,
        frame.state,
        events[: frame.event_count],
        review,
        parameters=frame.parameters,
    )
    depth = step.continuation_depth
    parent_forced = depth is not None and replay.finish_after is not None and depth >= replay.finish_after
    return Change(
        index,
        digest([frame.parameters, request]) != step.request,
        replay.decisions[-1].review_requests != step.review_requests,
        parent_forced != step.forced_final,
        digest([frame.parameters, request]),
        tuple(replay.decisions[-1].review_requests),
    )


def _paid_step(index: int, step: WorkflowStep, matches: list[WorkflowStep], *, review_changed: bool = False) -> Change:
    # A missing counterfactual review prevents advancing the stateful parent.
    # Its actual paid decision can still identify later changes on a common input.
    if len(matches) != 1:
        return Change(index, review=review_changed)
    parent = matches[0]
    if step.input_history is None or parent.input_history != step.input_history:
        return Change(index, review=review_changed)
    same_depth = parent.continuation_depth == step.continuation_depth
    return Change(
        index,
        parent.request != step.request,
        review_changed or parent.review_requests != step.review_requests,
        same_depth and parent.forced_final != step.forced_final,
        parent.request,
        tuple(parent.review_requests),
    )


def _effect(parent: Candidate, before: Observation, observed: Observation) -> Effect:
    steps = decisions(observed)
    model_events = [event for event in observed.trace if event["event"] == "model"]
    if observed.trial.metrics.get("status") == "timeout":
        # Partial calls are billed. Only a completed decision proves a change.
        completed = sum(event["stage"] != "review" for event in model_events)
        steps = steps[:completed]
    if parent == H0 or not steps:
        changes = (
            Change(i, s.changed, bool(s.reviews), s.forced_final, s.native_request, ()) for i, s in enumerate(steps)
        )
        return Effect(tuple(change for change in changes if change.triggered))

    # Earlier stochastic answers can change the public inputs of later requests.
    # Replay the parent on each observed child state with matching paid review replies.
    paid_parent = defaultdict(list)
    parent_reviews: dict[str, list[dict]] = {}
    parent_events = [e for e in before.trace if e["event"] == "model"]
    offset = 0
    for step in decisions(before):
        paid_parent[step.native_request].append(step)
        parent_reviews[step.request] = parent_events[offset:offset + step.reviews]
        offset += step.reviews + 1
    changes = []
    offset = 0
    replay_detail = ""
    with Workflow(parent.definition) as replay:
        for index, step in enumerate(steps):
            calls = model_events[offset : offset + step.reviews + 1]
            if [e["stage"] for e in calls] != ["review"] * step.reviews + [step.stage]:
                raise ValueError(
                    f"Model trace does not match paid graph decisions for {observed.trial.task_id}"
                )
            offset += len(calls)
            matches = paid_parent[step.native_request]
            if replay_detail:
                change = _paid_step(index, step, matches)
            else:
                try:
                    reviews = (
                        parent_reviews[matches[0].request]
                        if len(matches) == 1 and step.input_history is not None
                        and matches[0].input_history == step.input_history else []
                    )
                    change = _replay_step(
                        index, step, observed.trace, calls, replay, parent.definition["domain"], reviews
                    )
                except _MissingReview:
                    replay_detail = "unobserved_parent_review"
                    change = _paid_step(index, step, matches, review_changed=True)
                except CandidateError as error:
                    # No hypothetical main cost can be assigned to an invalid decision.
                    replay_detail = f"parent_replay_error: {error}"
                    change = Change(index)
            if change.triggered:
                changes.append(change)
    return Effect(tuple(changes), replay_detail)


@dataclass(frozen=True, slots=True)
class PaidReview:
    request: str | None
    tokens: int


@dataclass(frozen=True, slots=True)
class PaidStep:
    stage: str
    request: str | None
    native_request: str | None
    history: str | None
    native_history: str | None
    response: str | None
    parsed_response: str | None
    main_tokens: int
    reviews: tuple[PaidReview, ...]


def _parsed_reasoning(events: tuple[dict, ...]) -> dict[int, str]:
    """Bind each completed reasoning reply to the state the native parser produced."""
    parsed: dict[int, str] = {}
    pending: int | None = None
    for index, event in enumerate(events):
        if event["event"] == "model":
            pending = index if event["stage"] == "reasoning" else None
        elif (
            pending is not None and event["event"] == "ircot_state"
            and event["stage"] == "step_by_step_cot_reasoning_gen"
        ):
            parsed[pending] = digest(["ircot_reasoning", event["sentences"], event["next"]])
            pending = None
    return parsed


def _trajectory(events: tuple[dict, ...], parsed: dict[int, str]) -> str:
    # Billing receipts are observable by the graph, but are not a change to the
    # native trajectory. IRCoT also consumes its parsed sentence, not the raw
    # reply's whitespace or unused suffix. Only actual parser events establish
    # that equivalence; graph replay still receives every unmodified raw event.
    history = []
    response = None
    for index, event in enumerate(events):
        if event["event"] == "model":
            response = parsed.get(index)
            row = {key: value for key, value in event.items() if key not in {"total_tokens", "request_id"}}
            if response is not None:
                row["output"] = response
        elif event["event"] == "ircot_chat_generation" and response is not None:
            row = {**event, "answer": response}
        else:
            row = event
        history.append(row)
    return digest(history)


def _main_calls(observation: Observation) -> list[PaidStep]:
    steps = decisions(observation)
    events = [(i, e) for i, e in enumerate(observation.trace) if e["event"] == "model" and e["stage"] != "review"]
    parsed = _parsed_reasoning(observation.trace)
    result: list[PaidStep] = []
    reviews: list[PaidReview] = []
    for call in observation.trial.metrics["calls"]:
        if call["stage"] == "review":
            signatures = steps[len(result)].review_requests if len(result) < len(steps) else []
            request = signatures[len(reviews)] if len(reviews) < len(signatures) else None
            reviews.append(PaidReview(request, call["total_tokens"]))
            continue
        index = len(result)
        request = native = history = native_history = response = parsed_response = None
        if index < len(events):
            offset, event = events[index]
            response = digest(event["output"]) if "output" in event else None
            parsed_response = parsed.get(offset)
            if steps:
                step = steps[index]
                request, native = step.request, step.native_request
                if step.frame is not None:
                    offset = step.frame.event_count
            else:
                request = native = digest([event["parameters"], event["messages"]])
            history = _trajectory(observation.trace[:offset], {})
            native_history = _trajectory(observation.trace[:offset], parsed)
        result.append(PaidStep(
            call["stage"], request, native, history, native_history, response, parsed_response,
            call["total_tokens"], tuple(reviews),
        ))
        reviews = []
    if observation.trial.metrics.get("status") != "timeout" and len(result) != len(events):
        raise ValueError("Paid main calls do not match completed public model events")
    return result


def _align_steps(before: list[PaidStep], after: list[PaidStep]) -> list[int | None]:
    stages: dict[str, deque[int]] = defaultdict(deque)
    for index, step in enumerate(before):
        stages[step.stage].append(index)
    return [stages[step.stage].popleft() if stages[step.stage] else None for step in after]


def _review_tokens(row: Observation) -> int:
    return sum(c["total_tokens"] for c in row.trial.metrics["calls"] if c["stage"] == "review")


def _review_credit(before: list[PaidReview], after: list[PaidReview], *, removed: bool) -> int:
    remaining = list(before)
    credit = 0
    for review in after:
        match = next((r for r in remaining if r.request is not None and r.request == review.request), None)
        if match is not None:
            remaining.remove(match)
            credit += review.tokens  # Same request cancels output-length noise.
    return credit + (sum(r.tokens for r in remaining) if removed else 0)


def _causal_end(
    before: list[PaidStep], after: list[PaidStep], parent_start: int, child_start: int,
) -> tuple[int, int]:
    """Stop downstream credit at a stochastic response to an identical request."""
    requests: dict[str, deque[int]] = defaultdict(deque)
    for index in range(parent_start, len(before)):
        if before[index].request is not None:
            requests[before[index].request].append(index)
    for index in range(child_start, len(after)):
        call = after[index]
        if call.request is not None and requests[call.request]:
            match = requests[call.request].popleft()
            if call.response is None or call.response != before[match].response:
                return match, index
    return len(before), len(after)


def _main_savings(before: list[PaidStep], after: list[PaidStep]) -> int:
    prior: dict[str, deque[int]] = defaultdict(deque)
    for call in before:
        if call.request is not None:
            prior[call.request].append(call.main_tokens)
    identical_delta = 0
    for call in after:
        if call.request is not None and prior[call.request]:
            identical_delta += prior[call.request].popleft() - call.main_tokens
    return sum(c.main_tokens for c in before) - sum(c.main_tokens for c in after) - identical_delta


@dataclass(frozen=True, slots=True)
class Attribution:
    task_id: str
    effect: Effect
    raw_savings: int
    parent_review_tokens: int
    child_review_tokens: int
    matched_main_calls: int
    parent_effect_start: int
    child_effect_start: int
    attributable_savings: int
    branches: list[list[object]]
    quality_delta: float
    unsupported_main_steps: tuple[int, ...]

    def record(self) -> dict:
        return {**asdict(self), "triggered": self.effect.triggered}


def _attribute(parent: Candidate, before: Observation, after: Observation) -> Attribution:
    effect = _effect(parent, before, after)
    raw = before.trial.total_tokens - after.trial.total_tokens
    parent_review, child_review = _review_tokens(before), _review_tokens(after)
    parent_calls, child_calls = _main_calls(before), _main_calls(after)
    alignment = _align_steps(parent_calls, child_calls)
    parent_effect_start, child_effect_start = len(parent_calls), len(child_calls)
    intervention = next((c for c in effect.changes if c.main or c.control), None)
    if intervention is not None:
        advance = int(not intervention.main)
        child_effect_start = intervention.step + advance
        anchor = alignment[intervention.step]
        if anchor is not None:
            parent_effect_start = anchor + advance
    savings = 0
    supported: set[int] = set()
    covered_parent: set[int] = set()
    covered_child: set[int] = set()
    review_credit = 0
    # A changed graph is replayed on the child's *same* public input. A local
    # cost comparison needs an actual paid parent request equal to that replay;
    # a stage label alone cannot cancel upstream retrieval/response differences.
    for change in effect.changes:
        if change.step in covered_child:
            supported.add(change.step)
            continue
        call = child_calls[change.step]
        anchor = alignment[change.step]
        if anchor is None:
            continue
        previous = parent_calls[anchor]
        same_input = (
            previous.request is not None and previous.request == change.counterfactual_request
        )
        common_history = (
            call.history is not None and call.history == previous.history
            and call.native_request == previous.native_request
        )
        if same_input and change.main:
            savings += previous.main_tokens - call.main_tokens
            supported.add(change.step)
        # Native parsed state can prove a forced exit despite irrelevant reply
        # text differences. It does not weaken the raw-response barrier for a
        # later identical request: graph code may inspect that raw response.
        common_native_history = (
            call.native_history is not None and call.native_history == previous.native_history
            and call.native_request == previous.native_request
        )
        same_response = call.response is not None and call.response == previous.response
        same_native_response = same_response
        if call.parsed_response is not None and previous.parsed_response is not None:
            same_native_response = call.parsed_response == previous.parsed_response
        causal_suffix = same_input and (
            change.main and common_history and call.response is not None and previous.response is not None
            and call.response != previous.response
            or change.control and common_native_history and same_native_response
        )
        if causal_suffix:
            parent_start, child_start = anchor + 1, change.step + 1
            parent_end, child_end = _causal_end(parent_calls, child_calls, parent_start, child_start)
            before_tail, after_tail = parent_calls[parent_start:parent_end], child_calls[child_start:child_end]
            savings += _main_savings(before_tail, after_tail)
            review_credit += _review_credit(
                [r for c in before_tail for r in c.reviews],
                [r for c in after_tail for r in c.reviews], removed=True,
            )
            covered_parent.update(range(parent_start, parent_end))
            covered_child.update(range(child_start, child_end))
    # New reviews are charged in full. A removed/unchanged review earns credit
    # only on the paired native input, or in an evidenced causal suffix.
    changes = {c.step: c for c in effect.changes}
    for index, call in enumerate(child_calls):
        if index in covered_child:
            continue
        anchor = alignment[index]
        if anchor is None or anchor in covered_parent:
            continue
        previous = parent_calls[anchor]
        change = changes.get(index)
        removed = (
            change is not None and change.review and call.native_request == previous.native_request
            and change.counterfactual_reviews == tuple(r.request for r in previous.reviews)
        )
        review_credit += _review_credit(list(previous.reviews), list(call.reviews), removed=removed)
    savings += review_credit - child_review
    parent_requests = Counter(c.request for c in parent_calls if c.request is not None)
    child_requests = Counter(c.request for c in child_calls if c.request is not None)
    matches = sum((parent_requests & child_requests).values())
    branches = [[s.stage, s.lines, s.operators, s.signals] for s in decisions(after)]
    return Attribution(
        after.trial.task_id,
        effect,
        raw,
        parent_review,
        child_review,
        matches,
        parent_effect_start,
        child_effect_start,
        savings,
        branches,
        after.trial.quality - before.trial.quality,
        tuple(c.step for c in effect.changes if c.main and c.step not in supported and c.step not in covered_child),
    )


@dataclass(frozen=True, slots=True)
class EdgeEvidence:
    tasks: list[Attribution]

    @classmethod
    def compare(cls, parent: Measurement, child: Measurement) -> EdgeEvidence:
        return cls([_attribute(parent.candidate, p, c) for p, c in paired(parent, child)])

    @classmethod
    def from_record(cls, report: dict) -> EdgeEvidence:
        tasks = []
        for item in report["attribution"]:
            fields = dict(item)
            fields.pop("triggered")
            effect = fields.pop("effect")
            changes = tuple(Change(**change) for change in effect["changes"])
            tasks.append(Attribution(effect=Effect(changes, effect["replay_detail"]), **fields))
        return cls(tasks)

    @property
    def triggered(self) -> bool:
        return any(row.effect.triggered for row in self.tasks)

    @property
    def savings(self) -> int:
        return sum(row.attributable_savings for row in self.tasks)

    def summary(self) -> dict:
        changed_paths = {}
        for row in self.tasks:
            # A task with repeated decisions on one changed branch contributes once.
            paths = {str(row.branches[change.step][:3]) for change in row.effect.changes}
            for path in paths:
                totals = changed_paths.setdefault(
                    path, {"tasks": 0, "score_delta": 0, "raw_token_savings": 0}
                )
                totals["tasks"] += 1
                totals["score_delta"] += row.quality_delta
                totals["raw_token_savings"] += row.raw_savings
        return {
            "changed_branch_outcomes": changed_paths,
            "triggered_tasks": sum(row.effect.triggered for row in self.tasks),
            "attributable_net_savings": self.savings,
            "branches": dict(Counter(str(branch) for row in self.tasks for branch in row.branches)),
        }

    def record(self) -> dict:
        return {**self.summary(), "attribution": [row.record() for row in self.tasks]}
