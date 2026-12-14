"""Filesystem and network isolation for model-authored Python components."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def python_namespace(*bindings: tuple[Path, str], directory: str = "/work") -> list[str]:
    python_root = Path(sys.base_prefix).resolve()
    interpreter = Path(sys.executable).resolve()
    if not interpreter.is_relative_to(python_root):
        raise RuntimeError("Cannot locate the base Python interpreter for the component sandbox")
    command = [
        "bwrap",
        "--unshare-all",
        "--unshare-user",
        "--disable-userns",
        "--die-with-parent",
        "--clearenv",
        "--tmpfs",
        "/work",
        "--chdir",
        directory,
    ]
    for path in (
        python_root,
        *(Path(os.sep) / name for name in ("lib", "lib64") if (Path(os.sep) / name).exists()),
    ):
        command.extend(("--ro-bind", str(path), str(path)))
    for source, target in bindings:
        command.extend(("--ro-bind", str(source), target))
    return [*command, "--", str(interpreter), "-IBS"]
