from __future__ import annotations

from importlib import import_module

from rsi_efficiency.protocol import Method

MODULES = {
    "GEPA-P": "gepa_p.search",
    "ACE": "ace",
    "RRSI": "rrsi.search",
    "AFlow": "aflow.search",
    "HarnessMM": "harnessmm.search",
}


def optimizer(method: Method):
    return import_module(f"rsi_efficiency.methods.{MODULES[method]}").optimize
