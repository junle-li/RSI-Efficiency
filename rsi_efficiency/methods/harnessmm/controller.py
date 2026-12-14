"""Grouped out-of-fold routing on paid, paired TRAIN episodes."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from math import fsum
from typing import Sequence

from rsi_efficiency.common import digest
from rsi_efficiency.evolution import SCORE_ALLOWANCE
from rsi_efficiency.methods.harnessmm.vendor.harnessmm.harness import codex_chisel as core
from rsi_efficiency.methods.harnessmm.vendor.harnessmm.learning.residual_meta_training import _fit_ridge

DOMAINS = ("airline", "retail", "telecom")


@dataclass(frozen=True)
class PublicFeatures:
    key: str
    values: tuple[float, ...]


def features(text: str, domain: str = "") -> PublicFeatures:
    if text == core.MISSING_PUBLIC_INPUT:
        return PublicFeatures("", ())
    raw = core.public_text_features(text)
    schema = core._feature_schema()
    values = tuple(schema[k].normalize(raw[k]) for k in sorted(schema))
    if domain:
        if domain not in DOMAINS:
            raise ValueError("Unknown TAU domain")
        return PublicFeatures(domain, values + tuple(float(domain == d) for d in DOMAINS))
    return PublicFeatures(core.public_support_key(raw), values)


@dataclass(frozen=True)
class Pair:
    task_id: str
    group: str
    public: PublicFeatures
    quality_delta: float
    token_delta: int


@dataclass(frozen=True)
class Router:
    support: tuple[str, ...]
    intercept: float
    weights: tuple[float, ...]
    threshold: float

    def route(self, public: PublicFeatures) -> bool:
        if not public.key or public.key not in self.support:
            return False
        score = self.intercept + fsum(w * x for w, x in zip(self.weights, public.values, strict=True))
        return score >= self.threshold

    def freeze(self, instruction, audit):
        policy = {
            "schema": "grouped_episode_tokens",
            "instruction": instruction,
            "router": asdict(self),
            "fit": audit,
        }
        return {**policy, "sha256": digest(policy)}


def supported_keys(group_keys) -> tuple[str, ...]:
    groups = defaultdict(set)
    for group, key in group_keys:
        if key:
            groups[key].add(group)
    return tuple(sorted(k for k, units in groups.items() if len(units) >= 2))


def group_folds(groups, seed: int) -> dict[str, int]:
    ordered = sorted(set(groups), key=lambda g: digest([seed, g]))
    folds = min(core.ChiselConfig().crossfit_folds, len(ordered))
    return {group: index % folds for index, group in enumerate(ordered)}


def fit(rows: Sequence[Pair], seed: int, *, assignment: dict[str, int] | None = None) -> tuple[Router | None, dict]:
    groups = {r.group for r in rows}
    expected = group_folds(groups, seed)
    if assignment is not None and assignment != expected:
        raise ValueError("Fitting groups differ from the committed cross-fit assignment")
    assignment = expected if assignment is None else assignment
    config = core.ChiselConfig()
    folds = len(set(assignment.values()))
    population = len(rows)
    eligible = supported_keys((r.group, r.public.key) for r in rows)
    audit = {
        "tasks": population,
        "groups": len(groups),
        "oof_routed": 0,
        "oof_token_delta": 0,
        "oof_score_delta": 0,
        "oof_mean_quality_delta": 0.0,
        "folds": folds,
        "group_folds": assignment,
        "support": eligible,
        "max_oof_score_loss": SCORE_ALLOWANCE,
        "population_sha256": digest(sorted((r.task_id, r.group, r.public.key) for r in rows)),
    }
    if folds < 2 or not eligible:
        return None, audit

    def train(subset: Sequence[Pair]) -> Router | None:
        support = supported_keys((r.group, r.public.key) for r in subset)
        data = [
            (r.task_id, list(r.public.values), -r.token_delta, False, r.token_delta)
            for r in subset
            if r.public.key in support
        ]
        if not data:
            return None
        intercept, weights = _fit_ridge(data, ridge=config.ridge)
        return Router(support, intercept, tuple(weights), 0.0)

    scored = []
    for i in range(folds):
        head = train([r for r in rows if assignment[r.group] != i])
        if head is None:
            continue
        for r in rows:
            if assignment[r.group] == i and r.public.key in head.support:
                score = head.intercept + fsum(
                    w * x for w, x in zip(head.weights, r.public.values, strict=True)
                )
                scored.append((score, r))
    # Every ineligible/unrouted task contributes its H0 outcome and zero delta.
    best = (0, 0.0)
    threshold = None
    for cut in sorted({s for s, _ in scored}, reverse=True):
        routed = [r for score, r in scored if score >= cut]
        delta = sum(r.token_delta for r in routed)
        dq = fsum(r.quality_delta for r in routed)
        if delta < 0 and dq + 1e-12 >= -SCORE_ALLOWANCE and (delta, -dq) < best:
            threshold, best = cut, (delta, -dq)
    audit.update(
        oof_pairs=len(scored),
        oof_enabled_tasks=[r.task_id for s, r in scored if threshold is not None and s >= threshold],
        oof_score_delta=-best[1],
        oof_token_delta=best[0],
        oof_mean_quality_delta=-best[1] / population,
        oof_threshold=threshold,
        oof_routed=sum(s >= threshold for s, _ in scored) if threshold is not None else 0,
    )
    if threshold is None:
        return None, audit
    head = train(rows)
    return Router(eligible, head.intercept, head.weights, threshold), audit
