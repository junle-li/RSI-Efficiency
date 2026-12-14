"""Experiment role callbacks are passed by the RRSI adapter."""

def generate(*args, **kwargs):
    raise RuntimeError("RRSI role has no experiment API binding")
