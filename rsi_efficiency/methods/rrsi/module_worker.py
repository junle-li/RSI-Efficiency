"""One isolated candidate function invocation. No host runtime is imported."""

import contextlib
import importlib.util
import io
import json
import resource
import sys
from pathlib import Path

resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_AS, (268435456, 268435456))
resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
resource.setrlimit(resource.RLIMIT_NPROC, (16, 16))
sys.path.insert(0, "/harness")
request = json.load(sys.stdin)
path, name = request["entry"].split(":")
with contextlib.redirect_stdout(io.StringIO()):
    spec = importlib.util.spec_from_file_location("candidate_entry", Path("/harness") / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = getattr(module, name)(*request["arguments"])
body = json.dumps(result, ensure_ascii=False, allow_nan=False)
if len(body.encode()) > 65536:
    raise ValueError("candidate output exceeds limit")
print(body)
