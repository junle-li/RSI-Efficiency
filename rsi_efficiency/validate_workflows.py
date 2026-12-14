"""Paid evolve-only paired checks for AFlow and HarnessMM. Never opens selection or test episodes."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from dataclasses import asdict, replace
from itertools import islice
from pathlib import Path
from time import time_ns

from rsi_efficiency.api import ApiPool, ApiSettings, CellGate
from rsi_efficiency.common import ROOT, atomic_json, read_json
from rsi_efficiency.core import Observation, Trial, tokens_by_role
from rsi_efficiency.episodes import Episodes
from rsi_efficiency.evolution import Comparison
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.aflow import search as aflow
from rsi_efficiency.methods.aflow.evidence import EdgeEvidence
from rsi_efficiency.methods.aflow.experience import Families
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.episode_pairs import arm, paired
from rsi_efficiency.methods.harnessmm import search as hmm
from rsi_efficiency.protocol import Cell, load_protocol
from rsi_efficiency.provenance import source_tree
from rsi_efficiency.search import Search

CELLS = ("APP", "HQA", "TAU", "ALF", "IFB")


def controls(domain):
    if domain in ("ALF", "TAU", "APP"):
        policy = hmm.control(domain)
        return {
            "h0": H0,
            "authorship_only": hmm.policy_arm(policy, author_only=True),
            "enabled": hmm.policy_arm(policy),
        }
    root = aflow.root_graph(domain)
    graph = root.definition["graph"]

    def child(change):
        return Candidate("AFlow", aflow.bundle(domain, change, root.definition["prompt"]))

    if domain == "IFB":
        first = '        tags = op.constraints(view)\n        path = "developed" if "length_floor" in tags else "counted" if "count" in tags else "structured" if "structure" in tags else "direct"\n        return op.generation(op.answer_path(view, path))'
        return {
            "h0": H0,
            "root": root,
            "constraints": child(graph.replace("        return op.generation(view)", first)),
            "legacy": child(
                graph.replace(
                    "return op.generation(view)",
                    'return op.generation(op.answer_path(view,"direct") if op.explicit_format(view) else view)',
                )
            ),
        }
    compact = graph.replace(
        "view = op.native()", 'view = op.context([0,1,2], list(range(min(4,len(op.state["paragraphs"])))))'
    )
    limited = graph.replace("op.reasoning(view)", "op.reasoning(op.finish_after(view, 1))")
    return {"h0": H0, "root": root, "context_only": child(compact), "hop_only": child(limited)}


def load_arm(folder, candidate, tasks):
    rows = []
    for i, r in enumerate(tasks):
        d = folder / f"{i:03d}"
        t = Trial(**read_json(d / "result.json"))
        if (t.task_id, t.seed) != (r.task_id, read_json(folder / "arm.json")["seed"]):
            raise ValueError("Engineering ledger identity changed")
        rows.append(Observation(t, tuple(read_json(d / "public-trace.json"))))
    return Measurement(candidate, rows)


def run_arms(search, tasks, arms, workers):
    jobs = []
    for label, candidate in arms.items():
        if candidate == H0:
            continue
        folder = search.work / label
        meta = {
            "candidate": asdict(candidate),
            "id": candidate.id,
            "seed": search.seeds.test,
            "tasks": [r.task_id for r in tasks],
        }
        if (folder / "arm.json").exists() and read_json(folder / "arm.json") != meta:
            raise ValueError("Engineering arm manifest differs")
        atomic_json(folder / "arm.json", meta)
        for i, row in enumerate(tasks):
            dest = folder / f"{i:03d}"
            if (dest / "result.json").exists() and (dest / "public-trace.json").exists():
                continue
            if dest.exists():
                receipts = sorted(dest.glob("attempts/*/api.json"))
                if (
                    not receipts
                    or read_json(receipts[-1])["status"] != "discarded"
                    or (dest / "failure.json").exists()
                ):
                    raise FileExistsError(f"Unsettled engineering episode {dest}")
                archive = folder / (
                    "discarded-"
                    + dest.name
                    + "-"
                    + str(len(list(folder.glob("discarded-" + dest.name + "-*"))) + 1)
                )
                dest.rename(archive)
            jobs.append((i, row, candidate, dest))

    def submit(spec):
        _, row, candidate, dest = spec
        search.gate.check()
        return workers.submit(
            search.episodes.one,
            row,
            search.config,
            candidate,
            dest,
            search.seeds.test,
            search.gate,
            search.gate.check,
            True,
        )

    queue = iter(sorted(jobs, key=lambda spec: spec[0]))
    pending = set()
    try:
        pending.update(submit(spec) for spec in islice(queue, search.window))
        while pending:
            completed, pending = wait(pending, return_when=FIRST_COMPLETED)
            for job in completed:
                job.result()
            pending.update(submit(spec) for spec in islice(queue, len(completed)))
    finally:
        for job in pending:
            job.cancel()
        wait(pending)
    search.gate.check()
    return {
        name: search.evolve(H0, tasks) if c == H0 else load_arm(search.work / name, c, tasks)
        for name, c in arms.items()
    }


def summary(measurements):
    root = measurements["h0"]
    result = {}
    for name, m in measurements.items():
        pairs = []
        for a, b in paired(root, m):
            calls = b.trial.metrics["calls"]
            pairs.append(
                {
                    "task_id": b.trial.task_id,
                    "seed": b.trial.seed,
                    **arm(b),
                    "h0": arm(a),
                    "status": b.trial.metrics["status"],
                    "roles": tokens_by_role(b.trial),
                    "input": sum(c["prompt_tokens"] for c in calls),
                    "output": sum(c["completion_tokens"] for c in calls),
                    "slots": sorted({c["slot"] for c in calls}),
                    "hmm": b.trial.metrics.get("harnessmm"),
                    "decisions": b.trial.metrics.get("aflow_decisions"),
                }
            )
        out = {**m.record(), "pairs": pairs}
        if m.candidate.method == "AFlow":
            effect = EdgeEvidence.compare(root, m)
            out.update(effect.summary())
            for row, attribution in zip(pairs, effect.tasks, strict=True):
                row["attribution"] = attribution.record()
        result[name] = out
    return result


def draft(search, tasks, arms, measured):
    work = search.work
    receipt = work / "improver.json"
    if receipt.is_file():
        audit = read_json(receipt)
        if "candidate" not in audit:
            return None
        (source,) = list((work / "proposals").glob("*-" + audit["candidate"][:12] + ".json"))
        candidate = Candidate(**read_json(source))
        if candidate.id != audit["candidate"]:
            raise ValueError("Saved engineering proposal changed")
        change = audit["change"]
        search.budget.proposals.add(candidate.id)
    else:
        root = arms["root"]
        base_arm = measured["h0"]
        families = Families(work / "aflow", root.id, 0, {})
        try:
            candidate, change = aflow.propose_candidate(search, root, tasks, base_arm, base_arm, families, work / "aflow/0001")
        except aflow.StalledReads as exc:
            atomic_json(receipt, {"rejected": "read_no_progress", "detail": str(exc), **search.budget.record()})
            return None
        except aflow.InvalidProposal as exc:
            atomic_json(receipt, {"rejected": str(exc), **search.budget.record()})
            return None
        if candidate.id == root.id or not search.propose(candidate):
            atomic_json(receipt, {"rejected": "duplicate", **search.budget.record()})
            return None
        atomic_json(
            work / "improver.json",
            {"candidate": candidate.id, "change": change, **search.budget.record()},
        )
    return candidate, change


def check(domain, phase, group, base, pool, workers, protocol):
    if domain in ("APP", "TAU", "ALF"):
        from rsi_efficiency.validate_harnessmm import execute, prepare

        plans = prepare(domain, group, base, pool, workers, protocol, source_tree())
        return execute(plans, phase)
    work = base / domain
    method = "AFlow" if domain in ("IFB", "HQA") else "HarnessMM"
    search = Search(
        Cell(method, domain),
        protocol.seeds[group],
        protocol,
        pool,
        CellGate(),
        Episodes(pool, workers),
        work,
        protocol.benchmarks[domain].workers,
    )
    arms = controls(domain)
    batch = search.round_tasks(1)
    tasks = batch.n
    if phase == "expansion":
        pilot = read_json(work / "proposals.json")
        proposal = pilot.get("proposed")
        initial = None
        if proposal is not None and proposal["triggered_tasks"]:
            (source,) = (work / "proposals").glob("*-" + proposal["candidate"][:12] + ".json")
            candidate = Candidate(**read_json(source))
            prior_name = next((name for name, c in arms.items() if c == candidate), "proposed")
            search.restore_evolve(work)
            baseline = search.evolve(H0, tasks)
            initial = Comparison(baseline, baseline, load_arm(work / prior_name, candidate, tasks))
        if initial is None or not initial.screen_passed:
            atomic_json(work / "expansion.json", {"status": "screened_out", "n": pilot, "m": None, "n+m": None})
            return
        extra = batch.m
        search.work = work / "expansion"
        checking = {"h0": H0, "proposed": initial.child.candidate}
        if domain == "HQA":
            checking.update({name: arms[name] for name in ("context_only", "hop_only")})
        added = run_arms(search, extra, checking, workers)
        initial_arms = {"h0": initial.h0, "proposed": initial.child}
        together = {}
        for name, m in added.items():
            prior = initial_arms.get(name) or load_arm(work / name, m.candidate, tasks)
            together[name] = Measurement(m.candidate, prior.observations + m.observations)
        combined = summary(together)
        baseline = together["h0"]
        passed = (
            Comparison(baseline, baseline, together["proposed"]).qualified
            and combined["proposed"]["attributable_net_savings"] > 0
        )
        atomic_json(work / "expansion.json", {
            "status": "completed", "qualified": passed, "n": pilot, "m": summary(added), "n+m": combined,
        })
        return
    if phase == "controls":
        measured = run_arms(search, tasks, arms, workers)
    else:
        measured = {
            name: search.evolve(H0, tasks) if c == H0 else load_arm(work / name, c, tasks)
            for name, c in arms.items()
        }
        search.restore_round()
        proposal = draft(search, tasks, arms, measured)
        if proposal is None:
            atomic_json(work / "proposals.json", summary(measured))
            return
        candidate, change = proposal
        proposal_arms = {"proposed": candidate}
        for name, c in proposal_arms.items():
            prior = next((m for m in measured.values() if m.candidate == c), None)
            measured[name] = prior if prior is not None else run_arms(search, tasks, {name: c}, workers)[name]
    atomic_json(work / (phase + ".json"), summary(measured))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["controls", "proposals", "expansion", "protection"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cells", nargs="+", choices=CELLS)
    parser.add_argument("--group", choices=["S01", "S02"], default="S01")
    args = parser.parse_args()
    available = {"expansion": ("IFB", "HQA"), "protection": ("APP", "ALF", "TAU")}.get(args.phase, CELLS)
    args.cells = args.cells or available
    if set(args.cells) - set(available):
        parser.error(f"Available cells for {args.phase}: {', '.join(available)}")
    folder = args.folder.resolve()
    if not folder.is_relative_to(ROOT / "runs"):
        parser.error("Verification output belongs under runs/")
    protocol = load_protocol()
    settings = ApiSettings.load(
        ROOT / ".env",
        protocol,
        needs_improver=args.phase == "proposals",
        task_slots="0,4,5,6" if set(args.cells) <= {"IFB", "HQA"} else "0,4,6",
        reflection_slots=("OPT" if set(args.cells) <= {"IFB", "HQA"} else "OPT,OPT_spare")
        if args.phase == "proposals" else None,
    )
    settings = replace(settings, standby=())
    capacity = sum(ep.capacity for ep in settings.tasks)
    atomic_json(
        folder / "provenance" / f"{args.phase}-{time_ns()}.json",
        {
            "tree": source_tree()["sha256"],
            "seeds": asdict(protocol.seeds[args.group]),
            "split": "evolve",
            "cells": args.cells,
            "slots": [ep.slot for ep in settings.tasks],
            "task_model": protocol.task_model,
            "improver_model": protocol.improver_model,
        },
    )
    pool = ApiPool(settings, protocol, name=f"{folder.name}-{args.phase}-{time_ns()}")
    failures = []
    try:
        with ThreadPoolExecutor(capacity) as workers, ThreadPoolExecutor(len(args.cells)) as cells:
            jobs = {
                cells.submit(check, d, args.phase, args.group, folder, pool, workers, protocol): d
                for d in args.cells
            }
            for job in as_completed(jobs):
                d = jobs[job]
                try:
                    job.result()
                    print(d, "completed", flush=True)
                except Exception as exc:
                    import traceback

                    failures.append(d)
                    atomic_json(
                        folder / d / (args.phase + "-error.json"),
                        {
                            "error": type(exc).__name__,
                            "detail": str(exc),
                            "traceback": traceback.format_exc(),
                        },
                    )
                    print(d, type(exc).__name__, flush=True)
    finally:
        pool.close()
    if failures:
        raise SystemExit("Failed cells: " + ", ".join(failures))


if __name__ == "__main__":
    main()
