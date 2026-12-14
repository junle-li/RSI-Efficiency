"""Candidate execution protocol. This module runs inside a mount, PID and network namespace."""

import builtins
import copy
import ctypes
import errno
import hashlib
import inspect
import json
import resource
import sys
import types

resource.setrlimit(resource.RLIMIT_AS, (384 * 1024**2, 384 * 1024**2))
resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

# Disallow fork/exec and sockets even inside the empty namespace.

seccomp = ctypes.CDLL("libseccomp.so.2")
seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
seccomp.seccomp_init.restype = ctypes.c_void_p
seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
policy = seccomp.seccomp_init(0x7FFF0000)
for name in (
    b"clone",
    b"clone3",
    b"fork",
    b"vfork",
    b"execve",
    b"execveat",
    b"socket",
    b"socketpair",
    b"ptrace",
    b"io_uring_setup",
):
    number = seccomp.seccomp_syscall_resolve_name(name)
    if number >= 0 and seccomp.seccomp_rule_add(policy, 0x00050000 | errno.EPERM, number, 0) != 0:
        raise OSError("seccomp rule rejected")
if seccomp.seccomp_load(policy) != 0:
    raise OSError("seccomp could not load")
seccomp.seccomp_release(policy)


helpers = {}
with open("/operators.py", encoding="utf-8") as source_file:
    exec(compile(source_file.read(), "operators.py", "exec"), helpers)
workflow = None
memory = {}
events = []


def emit(data):
    print(json.dumps(data, ensure_ascii=True, allow_nan=False), flush=True)


def fingerprint(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


class Operators:
    def __init__(self, request):
        self.messages = request["messages"]
        self.state = request["state"]
        self.memory = memory
        self.events = events
        self.nodes = []

    def __getattr__(self, name):
        if name not in source["operators"]:
            raise AttributeError(name)

        def invoke(*args, **kwargs):
            signature = (
                (lambda: None) if name == "native" else
                (lambda messages: None) if name in source["stages"] else
                helpers["hint" if name == "review" else name]
            )
            args = inspect.signature(signature).bind(*args, **kwargs).args
            if len(self.nodes) >= 128:
                raise ValueError("Decision node limit")
            if name == "native":
                value = copy.deepcopy(self.messages)
            elif name in source["stages"]:
                value = {"node": name, "view": args[0]}
            elif name == "hint" and source["domain"] == "HQA":
                base, hint = args
                value = {"base": base, "hint": hint}
            elif name == "review":
                view, instruction = args
                emit({"review": view, "instruction": instruction})
                value = json.loads(sys.stdin.readline())["text"]
            else:
                value = helpers[name](*args)
            self.nodes.append(
                {
                    "node": name,
                    "inputs": [fingerprint(a) for a in args],
                    "output": fingerprint(value),
                    "signal": (
                        args[1]
                        if name == "answer_path"
                        else value
                        if name == "constraints"
                        else value[:160]
                        if isinstance(value, str)
                        else None
                    ),
                }
            )
            return value

        return invoke


emit({"ready": True})
for line in sys.stdin:
    try:
        cmd = json.loads(line)
        if cmd["op"] == "load":
            source = cmd["source"]
            allowed = {k: getattr(builtins, k) for k in cmd["builtins"]}
            allowed["__build_class__"] = builtins.__build_class__
            namespace = {
                "__name__": "graph",
                "__builtins__": allowed,
                "prompt_custom": types.SimpleNamespace(**source["constants"]),
            }
            exec(compile(source["graph"], "graph.py", "exec"), namespace)
            workflow = namespace["Workflow"]()
            inspect.signature(workflow).bind("stage", None)
            emit({"loaded": source["sha256"]})
        elif cmd["op"] == "step":
            events.extend(cmd["events"])
            op = Operators(cmd)
            lines = []

            def trace(frame, event, arg):
                if frame.f_code.co_filename == "graph.py" and event == "line" and len(lines) < 256:
                    lines.append(frame.f_lineno)
                return trace

            sys.settrace(trace)
            try:
                decision = workflow(cmd["stage"], op)
            finally:
                sys.settrace(None)
            emit({"decision": decision, "nodes": op.nodes, "lines": lines})
        else:
            raise ValueError("Unexpected command")
    except Exception as exc:
        emit({"error": type(exc).__name__ + ": " + str(exc)[:240]})
