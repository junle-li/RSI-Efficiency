"""Load the installed Fast Downward binary in the isolated ALF episode."""

from __future__ import annotations

from ctypes import CDLL, POINTER, c_bool, c_char_p, c_int


def load_library():
    from fast_downward.interface import DOWNWARD_LIB_PATH, Atom, Operator

    # Each episode has its own process. Mapping the packaged library directly
    # avoids unlinking a temporary mapped library on shared filesystems.
    library = CDLL(DOWNWARD_LIB_PATH)
    signatures = {
        "load_sas": ([c_char_p], None),
        "load_sas_replan": ([c_char_p], None),
        "cleanup": ([], None),
        "get_applicable_operators_count": ([], int),
        "get_applicable_operators": ([POINTER(Operator)], None),
        "get_state_size": ([], int),
        "get_state": ([POINTER(Atom)], None),
        "apply_operator": ([c_int, POINTER(Atom)], int),
        "check_goal": ([], bool),
        "solve": ([c_bool], bool),
        "solve_sas": ([c_char_p, c_bool], bool),
        "replan": ([c_bool], bool),
        "get_last_plan_length": ([], int),
        "get_last_plan": ([POINTER(Operator)], None),
        "check_solution": ([c_int, POINTER(Operator)], bool),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(library, name)
        function.argtypes = arguments
        function.restype = result
    return library
