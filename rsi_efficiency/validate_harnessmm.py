"""Source-bound HarnessMM S01/S02 engineering checks on evolve episodes."""

import argparse
import fcntl
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from time import time_ns
from typing import Sequence

from rsi_efficiency.api import ApiPool, ApiSettings, CellGate
from rsi_efficiency.catalog import TaskRecord
from rsi_efficiency.common import ROOT, atomic_json, digest, read_json
from rsi_efficiency.episodes import Episodes
from rsi_efficiency.methods.candidate import H0
from rsi_efficiency.methods.harnessmm import search as hmm
from rsi_efficiency.methods.harnessmm.acceptance import EvolvePanel, bind
from rsi_efficiency.methods.harnessmm.controller import Router
from rsi_efficiency.methods.harnessmm.routing import source_hashes
from rsi_efficiency.methods.harnessmm.training import Population
from rsi_efficiency.protocol import Cell, load_protocol
from rsi_efficiency.provenance import binding, source_tree
from rsi_efficiency.search import Search


def prepare(domain, group, base, pool, workers, protocol, checkout):
    cell = Cell("HarnessMM", domain)
    execution = {
        "cell": asdict(cell),
        "source_tree": checkout["sha256"],
        "commit": checkout["commit"],
        "native_and_method": binding(cell),
        "h0": binding(Cell("H0", domain)),
        "bound_sources": source_hashes(domain),
        "protocol": asdict(protocol),
        "seeds": asdict(protocol.seeds[group]),
        "config": asdict(protocol.benchmarks[domain]),
        "task_slots": ["0", "4", "6"],
        "improver_slots": ["OPT", "OPT_spare"],
        "split": "evolve",
    }
    folder = base / group / domain / digest(execution)
    search = Search(
        cell,
        protocol.seeds[group],
        protocol,
        pool,
        CellGate(),
        Episodes(pool, workers),
        folder,
        protocol.benchmarks[domain].workers,
        checkout["sha256"],
    )
    batch = search.round_tasks(1)
    population = Population.build(search.train, search.seeds.search)
    bind(
        folder / "assignment.json",
        {
            "train": population.excluding(batch.m).manifest(),
            "n": [r.task_id for r in batch.n],
            "m": [r.task_id for r in batch.m],
            "seeds": asdict(search.seeds),
            "fixed_control": hmm.control(domain),
        },
    )
    return search, EvolvePanel(search, execution), population, batch


def fixed_comparison(
    search: Search, panel: EvolvePanel, population: Population, tasks: Sequence[TaskRecord], folder: Path,
) -> None:
    # Label-blind fixed comparator, separate from both OOF learning and the candidate budget.
    dimensions = len(next(f.values for f in population.features.values() if f.key in population.support))
    head = Router(population.support, 0.0, (0.0,) * dimensions, 0.0)
    policy = head.freeze(
        hmm.control(search.cell.benchmark),
        {"origin": "fixed_public_support", "sources": source_hashes(search.cell.benchmark)},
    )
    bind(folder / "frozen-policy.json", policy)
    baseline = panel.measure(H0, tasks)
    outcome, ledger = hmm.routed_measure(
        read_json(folder / "frozen-policy.json"), tasks, baseline, panel.measure
    )
    atomic_json(
        folder / "comparison.json",
        {
            "origin": "fixed_public_support",
            "pairs": ledger,
            "h0": baseline.record(),
            "routed": outcome.record(),
            "policy_sha256": policy["sha256"],
        },
    )


def execute(prepared, phase):
    search, panel, population, batch = prepared
    folder = search.work
    with (folder / "cell.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if phase in ("controls", "chain"):
            arms = hmm.measure_three(panel.measure, batch.n, hmm.control(search.cell.benchmark))
            atomic_json(
                folder / "controls.json",
                {
                    "origin": "fixed_stage_control",
                    "pairs": hmm.panel_feedback(batch.n, arms, population),
                    "arms": {k: v.record() for k, v in arms.items()},
                },
            )
        if phase in ("proposals", "chain") and not (folder / "round/decision.json").exists():
            prev = folder / "round/proposal.json"
            if (folder / "reflection").exists() and not prev.exists():
                raise FileExistsError(
                    "A paid proposal already exists without a settled decision. Reconcile it before resuming."
                )
            if prev.exists():
                receipts = sorted((folder / "reflection").glob("*.json"))
                search.reflection_number = len(receipts)
                search.budget.improver_tokens = sum(read_json(p)["counted_total_tokens"] for p in receipts)
            hmm.run_round(
                search,
                panel.measure,
                population,
                H0,
                batch,
                [],
                folder / "round",
                hmm.Settings.load(),
                saved=read_json(prev) if prev.exists() else None,
            )
            atomic_json(folder / "round/budget.json", search.budget.record())
        if phase in ("protection", "chain"):
            fixed_comparison(
                search, panel, population.excluding(batch.m), batch.all, folder / "fixed-support"
            )
        if phase in ("fixed-fit", "chain") and search.cell.benchmark == "APP":
            if not (folder / "round/fit.json").exists():
                fixed_folder = folder / "fixed-fit"
                fitted = hmm.fit_router(
                    search,
                    panel.measure,
                    population.excluding(batch.m),
                    hmm.control("APP"),
                    fixed_folder,
                )
                candidate = fitted.candidate
                result = "fit_no_threshold"
                if candidate is not None:
                    passed = hmm.promotion(H0, candidate, batch, panel.measure, fixed_folder)
                    result = "accepted" if passed else "promotion_failed"
                atomic_json(
                    folder / "fixed-fit/decision.json",
                    {"origin": "fixed_stage_control", "status": result, "train_fit": fitted.feedback},
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--phase", choices=("chain", "controls", "proposals", "protection", "fixed-fit"), default="chain"
    )
    parser.add_argument("--cells", nargs="+", choices=("APP", "TAU", "ALF"), default=["APP", "TAU", "ALF"])
    parser.add_argument("--group", choices=("S01", "S02"), default="S01")
    args = parser.parse_args()
    base = args.folder.resolve()
    if not base.is_relative_to(ROOT / "runs") or base == ROOT / "runs":
        parser.error("Use a dedicated directory under runs/")
    protocol = load_protocol()
    checkout = source_tree()
    bind(base / "sources" / (checkout["sha256"] + ".json"), checkout)
    needs = args.phase in ("proposals", "chain")
    settings = replace(
        ApiSettings.load(
            ROOT / ".env",
            protocol,
            needs_improver=needs,
            task_slots="0,4,6",
            reflection_slots="OPT,OPT_spare" if needs else None,
        ),
        standby=(),
    )
    capacity = sum(e.capacity for e in settings.tasks)
    pool = ApiPool(settings, protocol, name=f"hmm-engineering-{args.group}-{time_ns()}")
    failures = []
    try:
        with ThreadPoolExecutor(capacity) as workers, ThreadPoolExecutor(len(args.cells)) as cells:
            plans = [prepare(d, args.group, base, pool, workers, protocol, checkout) for d in args.cells]
            jobs = {cells.submit(execute, p, args.phase): p[0] for p in plans}
            for job in as_completed(jobs):
                s = jobs[job]
                try:
                    job.result()
                    print(s.cell.benchmark, args.phase, "completed", flush=True)
                except Exception as error:
                    failures.append(s.cell.benchmark)
                    atomic_json(
                        s.work / f"error-{time_ns()}.json",
                        {
                            "type": type(error).__name__,
                            "detail": str(error),
                            "traceback": traceback.format_exc(),
                        },
                    )
                    print(s.cell.benchmark, type(error).__name__, str(error), flush=True)
    finally:
        pool.close()
    if failures:
        raise SystemExit("Failed cells: " + ", ".join(failures))


if __name__ == "__main__":
    main()
