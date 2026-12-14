from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import get_args

from rsi_efficiency.api import SLOTS, ApiSettings, PoolError, control
from rsi_efficiency.catalog import records
from rsi_efficiency.common import ROOT, read_json
from rsi_efficiency.methods.candidate import caveman
from rsi_efficiency.prepare import check_data, prepare, prepare_tokenizer
from rsi_efficiency.protocol import EvaluationSplit, Protocol, load_protocol
from rsi_efficiency.run import run


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _filters(command: argparse.ArgumentParser, protocol: Protocol) -> None:
    command.add_argument("--method", choices=protocol.methods, action="append")
    command.add_argument("--benchmark", choices=protocol.benchmarks, action="append")


def _check_sources(protocol: Protocol) -> None:
    cells = protocol.cells()
    bound = read_json(ROOT / "sources/bindings.json")["cells"]
    if set(bound) != {f"{cell.method}/{cell.benchmark}" for cell in cells}:
        raise ValueError("Experiment matrix and source bindings differ")
    for name, source in bound.items():
        for key in ("method_source", "h0_source", "harness", "formal_config"):
            if key == "formal_config" and key not in source:
                continue
            if not (ROOT / source[key]).is_file():
                raise ValueError(f"Missing {key} for {name}: {source[key]}")
    caveman()
    for domain in protocol.benchmarks:
        used = set()
        for split in ("evolve", "selection", "test"):
            groups = {record.group_id for record in records(domain, split)}
            if used & groups:
                raise ValueError(f"{domain} contains groups shared across splits")
            used |= groups
            print(f"{domain:3} {split:9} {len(records(domain, split)):4} tasks")
    print(f"{len(cells)} cells with provenance and frozen splits verified")


def main(argv: list[str] | None = None) -> int:
    protocol = load_protocol()
    parser = argparse.ArgumentParser(prog="rsi")
    commands = parser.add_subparsers(dest="command", required=True)
    listed = commands.add_parser("list", help="list the configured experiment cells")
    _filters(listed, protocol)
    preparing = commands.add_parser("prepare", help="fetch and verify pinned public inputs")
    preparing.add_argument("domains", nargs="+", choices=[*protocol.benchmarks, "tokenizer", "all"])
    checking = commands.add_parser("check", help="verify the experiment matrix and data bindings")
    checking.add_argument("--data", choices=[*protocol.benchmarks, "all"], nargs="*")
    running = commands.add_parser("run", help="run the selected cells for one seed pair")
    _filters(running, protocol)
    running.add_argument(
        "--split", choices=get_args(EvaluationSplit),
        help="evaluation split (evolve and selection are available for H0 and Caveman)",
    )
    running.add_argument("--group", choices=protocol.seeds)
    running.add_argument("--env-file", type=Path, default=ROOT / ".env")
    running.add_argument("--task-slots", help="comma-separated TASK pool slots")
    running.add_argument("--reflection-slots", help="comma-separated Reflection pool slots")
    running.add_argument("--validate-proposal", action="store_true",
                         help="run paired evolve rounds with formal sampling and gates, then exit")
    running.add_argument("--validation-rounds", type=_positive, help="number of paired evolve validation rounds")
    running.add_argument("--ace-checkpoint", type=Path, help="resume a matching ACE cell in a new run")
    running.add_argument("--selection-checkpoint", type=Path,
                         help="resume a frozen shortlist.json for one search cell in a new run")
    running.add_argument("--resume", action="store_true", help="continue the frozen matrix under its original --id")
    running.add_argument("--id", help="new run directory name")
    running.add_argument("--parallel-cells", type=_positive, default=4)
    running.add_argument("--workers", type=_positive, help="maximum concurrent native episodes")
    grading = commands.add_parser("regrade", help="score one pending TAU trajectory without repeating dialogue")
    grading.add_argument("episode", type=Path, help="episode directory containing grading-request.json")
    grading.add_argument("--env-file", type=Path, default=ROOT / ".env")
    grading.add_argument("--task-slots", help="comma-separated TASK pool slots")
    pool = commands.add_parser("pool", help="inspect and control the machine-local API pools")
    actions = pool.add_subparsers(dest="action", required=True)
    actions.add_parser("status", help="show endpoint health, capacity and active batches")
    actions.add_parser("disable", help="interrupt a slot across all local batches").add_argument("slot", choices=SLOTS)
    actions.add_parser("enable", help="allow a slot to accept requests again").add_argument("slot", choices=SLOTS)
    add = actions.add_parser("add", help="add configured endpoint slots to an active batch")
    add.add_argument("id", help="active run directory name")
    add.add_argument("--task-slots", help="comma-separated TASK slots to add")
    add.add_argument("--reflection-slots", help="comma-separated Reflection slots to add")
    actions.add_parser("shutdown", help="stop the local broker after the active batches finish")
    args = parser.parse_args(argv)
    if args.command == "regrade":
        from rsi_efficiency.api import ApiFailure
        from rsi_efficiency.grading import GradingIssue
        from rsi_efficiency.regrade import regrade

        try:
            trial = regrade(args.episode, args.env_file, args.task_slots, protocol)
        except (ApiFailure, GradingIssue, PoolError, FileNotFoundError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        print(f"{trial.task_id} quality={trial.quality} total_tokens={trial.total_tokens}")
        return 0
    if args.command == "pool":
        fields = {}
        if args.action in {"disable", "enable"}:
            fields = {"slot": args.slot}
        if args.action == "add":
            fields = {"name": args.id, "tasks": args.task_slots, "reflections": args.reflection_slots}
        try:
            print(json.dumps(control(args.action, **fields), indent=2))
        except PoolError as error:
            parser.error(str(error))
        return 0
    if args.command == "prepare":
        if "tokenizer" in args.domains or "all" in args.domains:
            print("Preparing tokenizer", flush=True)
            prepare_tokenizer()
        domains = protocol.benchmarks if "all" in args.domains else dict.fromkeys(
            d for d in args.domains if d != "tokenizer"
        )
        for domain in domains:
            print(f"Preparing {domain}", flush=True)
            prepare(domain)
        return 0
    if args.command == "check":
        _check_sources(protocol)
        if args.data is not None:
            domains = protocol.benchmarks if "all" in args.data or not args.data else dict.fromkeys(args.data)
            for domain in domains:
                check_data(domain, deep=True)
        return 0
    cells = [
        cell
        for cell in protocol.cells()
        if (args.method is None or cell.method in args.method)
        and (args.benchmark is None or cell.benchmark in args.benchmark)
    ]
    if not cells:
        parser.error("The filters do not match a report cell")
    if args.command == "list":
        for cell in cells:
            print(f"{cell.method:9} {cell.benchmark}")
        print(f"{len(cells)} cells")
        return 0

    if args.resume:
        if not args.id or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.id) is None:
            parser.error("--resume requires a valid original --id")
        path = ROOT / "runs" / args.id / "run.json"
        if not path.is_file():
            parser.error("This run has no committed recovery manifest")
        plan = read_json(path)
        requested = {(c.method, c.benchmark) for c in cells}
        cells = [c for c in protocol.cells() if {"method": c.method, "benchmark": c.benchmark} in plan["cells"]]
        if (args.method or args.benchmark) and requested != {(c.method, c.benchmark) for c in cells}:
            parser.error("Method and benchmark filters differ from the frozen matrix")
        if args.validate_proposal and not plan["validation"]:
            parser.error("Validation mode differs from the frozen run")
        if args.task_slots is None and plan["api"]["task_slots"]:
            args.task_slots = ",".join(plan["api"]["task_slots"])
        args.group = args.group or plan["group"]
        args.split = args.split or plan["split"]
        args.validate_proposal = plan["validation"]
        args.validation_rounds = args.validation_rounds or (plan["validation_rounds"] if plan["validation"] else None)
        if args.ace_checkpoint is None and plan["checkpoint"]:
            args.ace_checkpoint = Path(plan["checkpoint"])
        if args.selection_checkpoint is None and plan["selection_checkpoint"]:
            args.selection_checkpoint = Path(plan["selection_checkpoint"])
    args.group = args.group or "S01"
    args.split = args.split or "test"
    search_domains = {cell.benchmark for cell in cells if not cell.static}
    if args.validation_rounds is not None and not args.validate_proposal:
        parser.error("--validation-rounds requires --validate-proposal")
    if args.validate_proposal and any(cell.static for cell in cells):
        parser.error("--validate-proposal requires a search method")
    if args.ace_checkpoint and (len(cells) != 1 or cells[0].method != "ACE" or args.validate_proposal
                                or not args.ace_checkpoint.is_file()):
        parser.error("--ace-checkpoint requires one formal ACE cell and an existing checkpoint")
    if args.selection_checkpoint and (
        len(cells) != 1 or cells[0].static or args.validate_proposal or args.ace_checkpoint
        or args.selection_checkpoint.name != "shortlist.json" or not args.selection_checkpoint.is_file()
    ):
        parser.error("--selection-checkpoint requires one formal search cell and an existing shortlist.json")
    if args.split != "test" and search_domains:
        parser.error(f"--split {args.split} requires static methods: select --method H0 or --method Caveman")
    run_id = args.id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id) is None:
        parser.error("--id must be a safe relative name")
    folder = ROOT / "runs" / run_id
    if folder.exists() and not args.resume:
        parser.error(f"Run already exists: {folder.relative_to(ROOT)}")
    active = []
    for cell in cells:
        target = folder / args.group / cell.method / cell.benchmark
        summary = target / "summary.json"
        if not args.resume or not summary.is_file() or read_json(summary)["status"] != "completed":
            active.append((cell, target))
    searching = {
        cell.benchmark for cell, target in active if not cell.static and not args.selection_checkpoint
        and not (target / "search/shortlist.json").is_file()
    }
    if args.resume and searching and args.reflection_slots is None and plan["api"]["reflection_slots"]:
        args.reflection_slots = ",".join(plan["api"]["reflection_slots"])
    for domain in dict.fromkeys(cell.benchmark for cell, _ in active):
        if args.validate_proposal:
            check_data(domain, deep=True, splits=("evolve",))
        elif domain in searching:
            check_data(domain, deep=True)
        elif domain in search_domains and any(c.benchmark == domain and not c.static and
                                               not (t / "selected.json").is_file() for c, t in active):
            check_data(domain, deep=True, splits=("selection", "test"))
        else:
            check_data(domain, deep=True, splits=(args.split,))
    methods = {cell.method for cell, _ in active}
    for required, tool in (({"AFlow", "RRSI"}, "bwrap"), ({"HarnessMM"}, "node")):
        if methods & required and shutil.which(tool) is None:
            parser.error(f"{tool} is required by the selected methods")
    try:
        settings = (ApiSettings.load(
            args.env_file, protocol, needs_improver=bool(searching),
            task_slots=args.task_slots, reflection_slots=args.reflection_slots,
        ) if active else ApiSettings((), (), 1))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    if args.validate_proposal and methods.intersection({"ACE", "HarnessMM", "AFlow", "RRSI"}):
        settings = replace(settings, standby=())
    workers = args.workers or max(1, sum(endpoint.capacity for endpoint in settings.tasks))
    try:
        options = {"resume": True} if args.resume else {}
        if args.validate_proposal:
            options["validation"] = True
            options["validation_rounds"] = args.validation_rounds or 1
        if args.ace_checkpoint:
            options["checkpoint"] = args.ace_checkpoint.resolve()
        if args.selection_checkpoint:
            options["selection_checkpoint"] = args.selection_checkpoint.resolve()
        results = run(cells, args.group, folder, protocol, settings, args.parallel_cells, workers, args.split, **options)
    except (PoolError, ValueError, FileExistsError) as error:
        parser.error(str(error))
    print(f"Matrix results: {folder.relative_to(ROOT) / 'matrix.json'}")
    return int(any(result["status"] != "completed" for result in results))
