"""The typed readers of every value that a text from outside brings into the agent, with the parameters that the freeze fixes for
them (CausalDiagnosis/docs/general-agent-plan.md, section The check, No text raises; Causal_Diagnosis_Agent_next/plan/readers.py).
Each tests the type of its value before it uses it and returns (value, None) or (None, reason). name is the argument or the
expectation key alone, as "cycles" or "expect.top_rank"; whoever renders the reason puts the head "step k (t): " ahead of it. The
generator of the plan schema (reply_schema.plan_schema_of) writes the shape of each reader from the reader and its bound parameters."""
import re
import sys
from functools import partial

from .plan_schema import HANDLER_OF_TOOL, LARGEST_INTEGER

COUNT_TEXT = re.compile(r"(-?)0*([0-9]+)")  # a count written as a string: the digits 0 to 9 after an optional minus sign
NUMBER_TEXT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")  # a number written as a string, in the digits 0 to 9


def _joined(names):
    names = [str(n) for n in names]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1] if names else "none"


def _integer_text(text):
    """The integer that a string of the digits 0 to 9 after an optional minus sign writes, or None for any other string, a
    superscript, a circled digit or a doubled sign among them. A string with more digits than LARGEST_INTEGER has reads as one past
    it, so no conversion meets the limit that int() sets on the digits of a string."""
    written = COUNT_TEXT.fullmatch(text.strip())
    if written is None:
        return None
    sign, digits = written.groups()
    magnitude = int(digits) if len(digits) <= len(str(LARGEST_INTEGER)) else LARGEST_INTEGER + 1
    return -magnitude if sign else magnitude


def _number(value):
    """The number that a JSON number, or a string of one in the digits 0 to 9, writes, or None; a boolean is no number."""
    if isinstance(value, str):
        return float(value.strip()) if NUMBER_TEXT.fullmatch(value.strip()) else None
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def read_name(value, names, name):
    """A string that is one of the names given; a list or an object is refused before any lookup."""
    if not isinstance(value, str) or value not in tuple(names):
        return None, f"{name} must be one of {_joined(names)}, got {value!r}"
    return value, None


def read_count(value, minimum, name):
    """An integer from minimum to LARGEST_INTEGER, written as a JSON integer that is no boolean, as a float of integral value or as a
    string of the digits 0 to 9 alone, and the reader accepts all three forms; no sign and no digit of another script."""
    if isinstance(value, bool):
        return None, f"{name} must be an integer, got {value!r}"
    number = value
    if isinstance(value, str):
        number = _integer_text(value)
    elif isinstance(value, float):  # an infinity, which no integer reaches, is past the largest
        number = int(value) if value.is_integer() else LARGEST_INTEGER + 1 if value > LARGEST_INTEGER else None
    if not isinstance(number, int) or number < minimum:
        return None, f"{name} must be an integer of at least {minimum}, got {value!r}"
    if number > LARGEST_INTEGER:
        return None, f"{name} must be an integer of at most {LARGEST_INTEGER}, got {value!r}"
    return number, None


def read_number(value, low, high, name):
    """A number that is finite and inside the range given, low or high None for no bound on that side, written as a JSON number or as
    a string of one in the digits 0 to 9; a boolean, a NaN and an infinity are refused."""
    number = _number(value)
    if number is None or (isinstance(number, float) and not -sys.float_info.max <= number <= sys.float_info.max):  # NaN fails the test
        return None, f"{name} must be a finite number, got {value!r}"
    if (low is not None and number < low) or (high is not None and number > high):  # an integer is held against the range as it is
        bounds = (f"between {low} and {high}" if low is not None and high is not None else
                  f"at least {low}" if low is not None else f"at most {high}")
        return None, f"{name} must lie {bounds}, got {value!r}"
    if not -sys.float_info.max <= number <= sys.float_info.max:  # an integer inside the range that no float holds
        return None, f"{name} must be a finite number, got {value!r}"
    return float(number), None


def read_text(value, name):
    """A string that holds more than white space, without the white space around it."""
    if not isinstance(value, str) or not value.strip():
        return None, f"{name} must be a non empty string, got {value!r}"
    return value.strip(), None


def read_list(value, name):
    """A list."""
    if not isinstance(value, list):
        return None, f"{name} must be a list, got {value!r}"
    return value, None


def read_object(value, name):
    """A JSON object."""
    if not isinstance(value, dict):
        return None, f"{name} must be an object, got {value!r}"
    return value, None


def expectation_forms(table, modules):
    """{tool: {expectation key: reader}} of the present agent, with the parameters that the freeze gives the function (advice/__init__.py of
    Causal_Diagnosis_Agent_next); the present agent has no modules and passes none. Each handler has the same keys on every row
    whatever the server: a read the rank and the mass of the ranking, the effective number of hypotheses and the fields outside their
    normal range; a diagnosis the rank on top; a work order the recovery of its warrant; a wait no event of the declared events, where
    the declaration lists any. Every other tool states none."""
    events = tuple(getattr(table.declaration, "events", ()) or ())
    by_handler = {
        "read": {"top_rank": partial(read_count, minimum=1, name="expect.top_rank"),
                 "top_mass_at_least": partial(read_number, low=0, high=1, name="expect.top_mass_at_least"),
                 "effective_at_most": partial(read_number, low=1, high=None, name="expect.effective_at_most"),
                 "outside": partial(read_list, name="expect.outside")},
        "diagnose": {"top_rank": partial(read_count, minimum=1, name="expect.top_rank")},
        "order": {"recovery_at_least": partial(read_number, low=0, high=1, name="expect.recovery_at_least")},
        "wait": {"no_event": partial(read_list, name="expect.no_event")} if events else {},
    }
    return {name: dict(by_handler.get(HANDLER_OF_TOOL.get(name), {})) for name in table.tools}
