"""Validated executable bundles. No candidate imports or execution in the controller."""

from __future__ import annotations

import ast
import inspect
import json
import os
import signal
import subprocess
import symtable
import threading
from collections.abc import Callable, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from rsi_efficiency.common import ROOT, digest, read_json
from rsi_efficiency.methods.aflow import operators
from rsi_efficiency.methods.aflow.ircot_view import Frame
from rsi_efficiency.methods.aflow.operators import evidence_view, focus_evidence
from rsi_efficiency.sandbox import python_namespace

from .records import ExecutionFrame, WorkflowStep, public_history
from .views import CandidateError, public_messages, read_line, validate_view

STAGES: dict[str, list[str]] = {"IFB": ["generation"], "HQA": ["reasoning", "final"]}
BUILTINS: tuple[str, ...] = (
    "len",
    "str",
    "int",
    "bool",
    "float",
    "dict",
    "list",
    "tuple",
    "set",
    "min",
    "max",
    "any",
    "all",
    "sum",
    "enumerate",
    "zip",
    "sorted",
    "range",
    "isinstance",
    "abs",
    "reversed",
    "next",
    "iter",
)


def catalog(domain: str) -> dict:
    return read_json(ROOT / "configs/aflow" / domain / "template/operator.json")


def _validate_signature(method: ast.FunctionDef, positional_arguments: int) -> None:
    args = method.args
    positional = len(args.posonlyargs) + len(args.args)
    required = positional - len(args.defaults)
    if (
        required > positional_arguments
        or (positional < positional_arguments and args.vararg is None)
        or any(value is None for value in args.kw_defaults)
    ):
        raise ValueError(f"Workflow.{method.name} cannot accept {positional_arguments - 1} positional arguments")


def validate(domain: str, graph: str, prompt: str) -> tuple[str, dict[str, str]]:
    if len(graph) + len(prompt) > 48000:
        raise ValueError("Source exceeds 48k characters")
    tree, constants = ast.parse(graph), ast.parse(prompt)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.ClassDef) or tree.body[0].name != "Workflow":
        raise ValueError("Supply exactly class Workflow:")
    klass = tree.body[0]
    if klass.bases or klass.keywords or klass.decorator_list:
        raise ValueError("Workflow has no bases or decorators")
    values = {}
    for node in constants.body:
        if not (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id.isupper()
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            raise ValueError("prompt.py accepts only uppercase string constants")
        values[node.targets[0].id] = node.value.value
    methods = {m.name for m in klass.body if isinstance(m, ast.FunctionDef)}
    if "__call__" not in methods:
        raise ValueError("Workflow requires def __call__(self, stage, op)")
    for method in klass.body:
        if isinstance(method, ast.FunctionDef) and method.name in {"__call__", "__init__"}:
            _validate_signature(method, 3 if method.name == "__call__" else 1)
    referenced = set()
    operator_names = set(catalog(domain))
    ops = operator_names | {"state", "events", "memory"}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "op"
            and node.func.attr in operator_names
            and not any(isinstance(a, ast.Starred) for a in node.args)
            and all(k.arg is not None for k in node.keywords)
        ):
            name = node.func.attr
            function = (
                (lambda: None) if name == "native" else
                (lambda messages: None) if name in STAGES[domain] else
                vars(operators)["hint" if name == "review" else name]
            )
            try:
                inspect.signature(function).bind(*node.args, **{k.arg: k.value for k in node.keywords})
            except TypeError as error:
                raise ValueError(f"Invalid operator {name} arguments: {error}") from error
        if isinstance(
            node,
            (
                ast.Import,
                ast.ImportFrom,
                ast.Global,
                ast.Nonlocal,
                ast.With,
                ast.AsyncWith,
                ast.AsyncFunctionDef,
                ast.While,
                ast.Delete,
            ),
        ):
            raise ValueError("Unsupported workflow statement: " + type(node).__name__)
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise ValueError("Private attributes are unavailable")
            base = getattr(node.value, "id", None)
            if base == "prompt_custom":
                referenced.add(node.attr)
            if base == "op" and node.attr not in ops:
                raise ValueError("Undeclared operator: " + node.attr)
            if base == "self" and node.attr not in methods:
                raise ValueError("Undeclared workflow method: " + node.attr)
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("Private names are unavailable")
    if referenced != set(values):
        raise ValueError("prompt_custom references must exactly match prompt.py definitions")

    def names(table: symtable.SymbolTable) -> None:
        for symbol in table.get_symbols():
            if (
                symbol.is_referenced()
                and symbol.is_global()
                and symbol.get_name() not in (*BUILTINS, "prompt_custom")
            ):
                raise ValueError("Unbound workflow symbol: " + symbol.get_name())
        for child in table.get_children():
            names(child)

    names(symtable.symtable(graph, "graph.py", "exec"))
    compile(tree, "graph.py", "exec")
    for body in ast.walk(tree):
        if hasattr(body, "body") and isinstance(body.body, list):
            body.body = [
                n
                for n in body.body
                if not (
                    isinstance(n, ast.Expr)
                    and isinstance(n.value, ast.Constant)
                    and isinstance(n.value.value, str)
                )
            ]
    return digest([ast.dump(tree), values]), values


def bundle(domain: str, graph: str, prompt: str) -> dict:
    semantic, constants = validate(domain, graph, prompt)
    return {
        "domain": domain,
        "graph": graph,
        "prompt": prompt,
        "constants": constants,
        "stages": STAGES[domain],
        "operators": list(catalog(domain)),
        "semantic": semantic,
        "sha256": digest([graph, prompt]),
    }


class Candidate:
    def __init__(self, source: dict) -> None:
        try:
            validated = bundle(source["domain"], source["graph"], source["prompt"])
        except (ValueError, SyntaxError) as error:
            raise CandidateError(str(error)) from error
        if source != validated:
            raise CandidateError("Workflow changed before loading")
        self.buffer: bytearray = bytearray()
        self.last_event: int = 0
        self.decisions: list[WorkflowStep] = []
        self.finish_after: int | None = None
        folder = Path(__file__).parent
        command = python_namespace(
            (folder / "sandbox_worker.py", "/loader.py"), (folder / "operators.py", "/operators.py")
        )
        self.source: dict = source
        self.process: subprocess.Popen[bytes] = subprocess.Popen(
            [*command, "/loader.py"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={},
            start_new_session=True,
        )
        try:
            # The loader acknowledges its environment before executing candidate source.
            # Missing namespaces, libraries or pipes are infrastructure failures.
            try:
                ready = read_line(self.process, self.buffer, 6, 32 * 1024**2)
            except (TimeoutError, EOFError, OSError) as error:
                raise RuntimeError("AFlow sandbox failed to start") from error
            if ready != {"ready": True}:
                raise RuntimeError("Unexpected AFlow sandbox startup response")
            self.exchange({"op": "load", "source": source, "builtins": BUILTINS})
        except BaseException:
            self.close()
            raise

    def exchange(self, command: dict) -> dict:
        wire = json.dumps(command, ensure_ascii=True).encode() + b"\n"
        if len(wire) > 32 * 1024**2:
            raise CandidateError("Public input exceeds worker limit")

        def write() -> None:
            try:
                self.process.stdin.write(wire)
                self.process.stdin.flush()
            except (ValueError, OSError):
                pass

        thread = threading.Thread(target=write, daemon=True)
        thread.start()
        try:
            row = read_line(self.process, self.buffer, 6, 32 * 1024**2)
        except (TimeoutError, EOFError, OSError) as exc:
            self.close()
            raise CandidateError(type(exc).__name__) from exc
        finally:
            thread.join(0.2)
        if "error" in row:
            raise CandidateError(row["error"])
        return row

    def close(self) -> None:
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait()
        self.process.stdout.close()
        self.process.stdin.close()

    def __enter__(self) -> Candidate:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def render(
    candidate: Candidate,
    domain: str,
    messages: list[dict],
    stage: str,
    state: dict,
    events: Sequence[dict],
    review: Callable[[list[dict]], str] | None,
    *,
    parameters: dict | None = None,
    capture_frame: bool = False,
) -> list[dict]:
    public = public_messages(messages)
    frame = None
    if domain == "HQA":
        frame = Frame.read(public[0]["content"], state["native_question"], tuple(state["paragraphs"]))
        state = {**state, "example_count": len(frame.examples), "paragraphs": list(frame.paragraphs)}

    def materialize(view: Any, depth: int = 0) -> list[dict]:
        if depth > 8:
            raise CandidateError("Too many nested HQA view operations")
        if frame is not None and isinstance(view, dict) and set(view) == {"base", "hint"}:
            base = materialize(view["base"], depth + 1)[0]["content"]
            if not isinstance(view["hint"], str):
                raise CandidateError("HQA hint must be text")
            return [
                {
                    "role": "user",
                    "content": base.removesuffix(frame.suffix) + "\n\n" + view["hint"] + frame.suffix,
                }
            ]
        if frame is not None and isinstance(view, dict) and set(view) == {"examples", "paragraphs"}:
            return frame.view(view["examples"], view["paragraphs"])
        validate_view(domain, public, view)
        if (
            frame is not None
            and view != public
            and (
                not isinstance(view[0]["content"], str)
                or not view[0]["content"].endswith(frame.suffix)
                or view not in (focus_evidence(public, state, events), evidence_view(public))
            )
        ):
            raise CandidateError("IRCoT accepts only host-rendered evidence and examples")
        return view

    event_count = len(events)
    unseen = events[candidate.last_event :]
    candidate.last_event = len(events)
    response = candidate.exchange(
        {"op": "step", "stage": stage, "state": state, "messages": public, "events": unseen}
    )
    reviews = 0
    review_requests = []
    while "review" in response:
        reviews += 1
        if domain == "IFB" or reviews > 2:
            raise CandidateError("Auxiliary model operator limit")
        prompt = materialize(response["review"])
        instruction = response["instruction"]
        if not isinstance(instruction, str):
            raise CandidateError("Review instruction must be text")
        review_prompt = [*prompt, {"role": "user", "content": instruction}]
        review_requests.append(digest([parameters, review_prompt]))
        if review is None:
            raise ValueError("Review callback is required for an auxiliary request")
        response = candidate.exchange({"text": review(review_prompt)})
    decision = response.get("decision")
    if not isinstance(decision, dict) or set(decision) != {"node", "view"}:
        raise CandidateError("Workflow must return one native decision")
    if decision["node"] != stage:
        raise CandidateError("Workflow returned an operator for another native stage")
    view = decision["view"]
    candidate.finish_after = None
    if isinstance(view, dict) and set(view) == {"view", "finish_after"}:
        limit = view["finish_after"]
        if domain != "HQA" or stage != "reasoning" or type(limit) is not int or not 1 <= limit <= 10:
            raise CandidateError("Hop bound requires reasoning and a limit of 1..10")
        candidate.finish_after = limit
        view = view["view"]
    rendered = materialize(view)
    candidate.decisions.append(WorkflowStep(
        stage=stage,
        changed=rendered != public,
        request=digest([parameters, rendered]),
        native_request=digest([parameters, public]),
        reviews=reviews,
        review_requests=review_requests,
        lines=response["lines"],
        operators=[n["node"] for n in response["nodes"]],
        signals=[n["signal"] for n in response["nodes"] if n["signal"]],
        context=view if isinstance(view, dict) and set(view) == {"examples", "paragraphs"} else None,
        hop_bound=candidate.finish_after,
        input_history=digest(public_history(list(events[:event_count]))),
        frame=ExecutionFrame(deepcopy(state), deepcopy(public) if rendered != public else None, deepcopy(parameters), event_count)
        if capture_frame else None,
    ))
    return rendered
