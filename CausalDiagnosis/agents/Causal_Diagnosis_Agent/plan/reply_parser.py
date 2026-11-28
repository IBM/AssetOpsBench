import json
import re
import sys
from . import plan_schema, readers


JOINED_NAMES = re.compile(r"\s*(?:[+,&/]|\band\b)\s*")  # the joiners a model writes between several targets of one repair step
# the reason for a reply whose lists and objects nest deeper than the JSON decoder follows
TOO_DEEP = "the reply nests its lists and objects deeper than the controller can read; return one JSON object"
UNREADABLE = "the reply could not be read"  # the refusal of the last guard of read_reply, a fault of the reader and not of the model
# the reasons for a reply without a whole object and for a step that is no object, each naming what to write instead
INCOMPLETE_OBJECT = "the JSON object of the plan is not complete ({detail}); return the whole object again, and nothing else"
NO_OBJECT = "no JSON object was found in the reply; return one JSON object, and nothing else"
STEP_NOT_OBJECT = "step {number} is not an object; write every step as an object"


def read_reply(parse, text, *args):
    """The one way in for a model's reply: what parse reads from the text (parse_usable_plan, parse_differential), or a
    plan_schema.Refusal that names why it reads nothing, and nothing else. parse refuses a reply with a PlanError that names its
    reason. Any other exception is a fault of the reader and never of the model: the last guard turns it into the refusal
    UNREADABLE with the class of the exception, which the controller keeps in the records of the episode (reader_faults), so the
    planning call cannot raise and the fault stays visible."""
    try:
        return parse(text, *args)
    except plan_schema.PlanError as exc:
        return plan_schema.Refusal(reason=str(exc))
    except Exception as exc:  # the last guard of the boundary, RecursionError included
        return plan_schema.Refusal(reason=UNREADABLE, fault=type(exc).__name__)


# ----- parsing -----
def _json_integer(text):
    """An integer of the reply's JSON as the decoder hands it over (its parse_int): the integer, or an infinity of its sign when it
    has more digits than int() converts (sys.get_int_max_str_digits), which every reader refuses by its range, where the decoder
    would refuse the whole reply as an object that does not decode."""
    limit = sys.get_int_max_str_digits()
    if limit and len(text.lstrip("-")) > limit:
        return float("-inf") if text.startswith("-") else float("inf")
    return int(text)


def _decoder():
    return json.JSONDecoder(parse_int=_json_integer)


def last_json_object(text):
    """The last complete top level JSON object of a text, or None. Objects are found by decoding at every opening brace that
    is not inside an earlier object, so prose before, between or after them does not matter. A text whose lists and objects nest
    deeper than the decoder follows is refused whole (TOO_DEEP), since decoding again at every brace inside such an object would
    take a time that grows with the square of its depth, and so is an object that holds a lone surrogate (_encodable)."""
    decoder = _decoder()
    found, position = None, 0
    while True:
        start = text.find("{", position)
        if start < 0:
            return _encodable(found)
        try:
            value, end = decoder.raw_decode(text, start)
        except RecursionError:
            raise plan_schema.PlanError(TOO_DEEP) from None
        except ValueError:
            position = start + 1
            continue
        if isinstance(value, dict):
            found = value
        position = start + max(end - start, 1)


def _encodable(value):
    """value, a decoded JSON value, when every key and every string that it holds is text that UTF-8 encodes. A lone surrogate, which
    a JSON escape or the client of the endpoint can put into a string and which no UTF-8 text holds (RFC 8259, section 8.2), refuses
    the reply whole, since the requests, the tool calls and the files of the episode encode every string that the controller keeps.
    Walked with a stack, since the value can nest as deep as the decoder follows."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            try:
                item.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise plan_schema.PlanError(f"a string of the reply holds U+{ord(item[exc.start]):04X}, half of a surrogate pair, which no text "
                                            "holds alone; write every character as itself") from None
        elif isinstance(item, dict):
            stack += [*item, *item.values()]
        elif isinstance(item, list):
            stack += item
    return value



def _facts_at(facts, path):
    """The value at a path of the facts, its keys separated by dots, or None where the facts do not hold it."""
    value = facts
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _typed(value, schema, name, least=None):
    """A written argument read by the type of its listed schema: (value, None) or (None, reason)."""
    kind = schema.get("type")
    if kind == "integer":
        return readers.read_count(value, 0 if least is None else least, name)
    if kind == "number":
        return readers.read_number(value, least, None, name)
    if kind == "string":
        return readers.read_text(value, name)
    if kind == "object":
        return readers.read_object(value, name)
    if kind == "array":
        return readers.read_list(value, name)
    if kind == "boolean":
        return (value, None) if isinstance(value, bool) else (None, f"{name} must be true or false, got {value!r}")
    return value, None


def _fixed(text, schema):
    """The value of fixed:<value>, typed by the listed schema of its argument."""
    value = text.split(":", 1)[1]
    return int(value) if schema.get("type") == "integer" else float(value) if schema.get("type") == "number" else value


def _omitted(row, args, facts, names):
    """The values that the key omitted of the row gives the arguments among names that the step or the candidate leaves out:
    a fixed value always, a path of the facts where the facts are given."""
    properties = (row.schema or {}).get("properties") or {}
    for argument, source in row.omitted.items():
        if argument in names and argument not in args:
            if source.startswith("fixed:"):
                args[argument] = _fixed(source, properties.get(argument, {}))
            elif facts is not None and _facts_at(facts, source) is not None:
                args[argument] = _facts_at(facts, source)
    return args


def _steppable(table):
    return [name for name, row in table.tools.items() if row.role != "advice" and not row.withheld]


def _recall(args, name, table):
    """The own step recall: the span of collapsed observations and, where a row states the key series, the series named."""
    span = args.get("observations")
    if not (isinstance(span, list) and len(span) == 2 and all(isinstance(n, int) and not isinstance(n, bool) and n >= 1 for n in span)
            and span[0] <= span[1]):
        raise plan_schema.PlanError(f"{name}: observations must be [first, last], two observation numbers with first not after last")
    clean = {"observations": list(span)}
    if args.get("series") not in (None, ""):
        series, reason = readers.read_text(args["series"], f"{name}: series")
        if reason:
            raise plan_schema.PlanError(reason)
        clean["series"] = series
    return clean


def _split(row, clean, facts):
    """The steps of a repair write that names several targets joined by a plus sign, a comma or "and", one per target, as a model
    writes two components in one order step; a target the facts list is never split, and without the facts no target is."""
    names = tuple(_facts_at(facts, row.values[row.target]) or ()) if facts is not None and row.target in row.values else ()
    written = clean.get(row.target)
    parts = [p for p in JOINED_NAMES.split(written) if p] if isinstance(written, str) else []
    if written in names or len(parts) < 2 or not all(p in names for p in parts):
        return [clean]
    return [{**clean, row.target: part} for part in parts]


def read_step(raw, index, table, forms, facts=None):
    """(steps, notes): the steps that one raw step of a reply stands for and the notes on the arguments that the controller writes, or
    a PlanError that names the reason. A step names a tool of the table that a step can name, or recall. A written argument is read by
    the type of its listed schema; one that a row fills is dropped with a note, and a key that no argument has is not read. A rank
    under candidate of a commit write with candidate arguments goes to Step.candidate, and such a step that writes neither a rank nor
    any of those arguments follows the candidate of rank 1. An argument of a key each left empty or left out stands for every legal
    value. The values of the key omitted are written before the check; then a required argument still missing is refused. A step
    carries evidence only where its row fills an argument from it. Every expectation of forms is read by its reader; a wait that
    states none expects that no alarm arrives during it."""
    if not isinstance(raw, dict):
        raise plan_schema.PlanError(STEP_NOT_OBJECT.format(number=index))
    tool, names = raw.get("tool"), _steppable(table) + list(plan_schema.OWN_STEPS)
    if not isinstance(tool, str) or not tool:
        raise plan_schema.PlanError(NO_TOOL.format(number=index, tools=", ".join(names)))
    if tool not in names:
        raise plan_schema.PlanError(UNKNOWN_TOOL.format(number=index, tool=tool, tools=", ".join(names)))
    name, args, expect = f"step {index} ({tool})", raw.get("args") or {}, raw.get("expect") or {}
    if not isinstance(args, dict) or not isinstance(expect, dict):
        raise plan_schema.PlanError(f"{name}: args and expect must be objects")
    if tool in plan_schema.OWN_STEPS:
        return [plan_schema.Step(tool, _recall(args, name, table))], []
    row = table.tools[tool]
    properties = (row.schema or {}).get("properties") or {}
    evidence = (raw.get("evidence") or []) if "evidence" in row.fills.values() else []
    if not isinstance(evidence, list) or not all(isinstance(e, str) for e in evidence):
        raise plan_schema.PlanError(f"{name}: evidence must be a list of identifier strings")
    clean, notes, rank = {}, [], None
    for argument, value in args.items():
        if argument in row.fills:
            notes.append(FILLED.format(argument=argument, tool=tool))
        elif argument == "candidate" and row.candidate:
            rank, reason = readers.read_count(value, 1, f"{name}: candidate")
            if reason:
                raise plan_schema.PlanError(reason)
        elif argument in properties:
            if argument == row.each and value in ("", None):
                continue
            if argument == row.waits and readers.read_count(value, 0, f"{name}: {argument}")[0] == 0:
                value = 1  # a wait of 0 asks for the next event, which the first unit brings, so it reads as 1, before the check of minimum
            clean[argument], reason = _typed(value, properties[argument], f"{name}: {argument}", row.minimum.get(argument))
            if reason:
                raise plan_schema.PlanError(reason)
    if row.candidate and rank is None and not any(argument in clean for argument in row.candidate):
        rank = 1
    if row.each and row.each not in clean:
        clean[row.each] = ""
    _omitted(row, clean, facts, [a for a in properties if not (rank is not None and a in row.candidate)])
    covered = {*row.fills, *row.omitted, *((row.each,) if row.each else ()), *(row.candidate if rank is not None else ())}
    missing = [a for a in (row.schema or {}).get("required") or () if a in properties and a not in covered and a not in clean]
    if missing:
        raise plan_schema.PlanError(f"{name}: {missing[0]} is a required argument of {tool}")
    clean_expect = {}
    for key, reader in (forms.get(tool) or {}).items():
        if key in expect:
            clean_expect[key], reason = reader(expect[key])
            if reason:
                raise plan_schema.PlanError(f"{name}: {reason}")
    if row.waits and "no_event" in (forms.get(tool) or {}) and "no_event" not in expect:
        clean_expect["no_event"] = [ALARM]
    cited = [e.strip() for e in evidence if e.strip()]
    pieces = _split(row, clean, facts) if row.target else [clean]
    return [plan_schema.Step(tool, piece, dict(clean_expect), list(cited), rank) for piece in pieces], notes


def _undecoded_object(text):
    """The decoder's message for the first opening brace of a text, outside the objects before it, whose object does not decode,
    or None when every such object decodes."""
    decoder = _decoder()
    start = text.find("{")
    while start >= 0:
        try:
            _value, end = decoder.raw_decode(text, start)
        except ValueError as exc:
            return str(exc)
        start = text.find("{", end)
    return None


FINISH_LAST = "finish must be the last step of the plan"
ALARM = "alarm"  # the event that a wait expects not to arrive where its step states no expectation
UNKNOWN_TOOL = "step {number}: {tool} is no tool of this episode, and the tools are {tools}"
NO_TOOL = "step {number} names no tool; name the tool of every step under \"tool\", one of {tools}"
FILLED = "The controller writes {argument} of {tool}, so the value your plan wrote for it was dropped."


def _plan_head(text, plan_length):
    """The plan object of the model's reply, its steps as written and its head, the followed rank and the why, or a PlanError that
    names what is wrong. When the last complete object holds no steps and an object of the reply does not decode, the plan object is
    the incomplete one, and the error is the decoder's for it."""
    data = last_json_object(text or "")
    steps = None if data is None else data.get("steps")
    if not isinstance(steps, list) or not steps:
        broken = _undecoded_object(text or "")
        if broken is not None:
            raise plan_schema.PlanError(INCOMPLETE_OBJECT.format(detail=broken))
    if data is None:
        raise plan_schema.PlanError(NO_OBJECT)
    if not isinstance(steps, list) or not steps:
        raise plan_schema.PlanError("the plan needs a non empty list under steps")
    if plan_length is not None and len(steps) > plan_length:
        raise plan_schema.PlanError(f"the plan has {len(steps)} steps, at most {plan_length} are allowed")
    follow = data.get("follow")
    if follow is not None:
        follow, reason = readers.read_count(follow, 1, "follow")
        if reason:
            raise plan_schema.PlanError(reason)
    why = data.get("why", "")
    if not isinstance(why, str):
        raise plan_schema.PlanError("why must be a string")
    return data, steps, follow, why.strip()


def _split_count(parsed, plan_length):
    """The count of steps once the joined targets of the repair steps are split, which bears on the plan as a whole."""
    if plan_length is not None and len(parsed) > plan_length:
        raise plan_schema.PlanError(f"the plan has {len(parsed)} steps once the joined components of its order steps are split into one order each, "
                                    f"at most {plan_length} are allowed")


def _written_tool(raw):
    """The tool of a step as the reply wrote it, for a step that does not run."""
    tool = raw.get("tool") if isinstance(raw, dict) else None
    return tool if isinstance(tool, str) and tool else "no tool"


def _usable(text, table, forms, plan_length, facts):
    data, steps, follow, why = _plan_head(text, plan_length)
    candidates = parse_candidates(data.get("candidates"), table, facts)
    parsed, notes, unusable = [], [], None
    for i, raw in enumerate(steps, 1):
        try:
            taken, noted = read_step(raw, i, table, forms, facts)
        except plan_schema.PlanError as exc:
            unusable = plan_schema.Unusable(step=len(parsed) + 1, reasons=(str(exc),), kinds=tuple(_written_tool(r) for r in steps[i - 1:]))
            break
        parsed += taken
        notes += noted
    _split_count(parsed, plan_length)
    ends = table.end_tool()
    early = next((k for k, s in enumerate(parsed, 1) if s.tool == ends and (k < len(parsed) or unusable is not None)), None)
    if early is not None:  # the write that ends the episode with steps after it, the parsed ones and those of a step that does not parse
        later = unusable or plan_schema.Unusable(step=len(parsed) + 1, reasons=(), kinds=())
        unusable = plan_schema.Unusable(step=early, reasons=(FINISH_LAST, *later.reasons), kinds=tuple(s.tool for s in parsed[early - 1:]) + later.kinds)
        parsed = parsed[:early - 1]
    plan = plan_schema.Plan(follow=follow, why=why, steps=parsed, candidates=candidates, raw=text, notes=list(dict.fromkeys(notes)))
    return plan_schema.Parsed(plan=plan, unusable=unusable, refusal=None)


def parse_usable_plan(text, table, forms, plan_length, facts=None):
    """The Parsed of a reply, the one way in for a plan: the plan up to its first step that the controller cannot use, with that step
    as Unusable (a step that does not read, or the write that ends the episode with steps after it), or the Refusal of a reply
    without a plan head, whose JSON object, head or candidates do not read, or with more steps than plan_length. forms is
    {tool: {expectation key: reader}} (readers.expectation_forms); facts the public facts once the facts tool is answered, else None,
    from which the omitted values that name a path of the facts and the split of joined targets are written. The last guard turns
    any other exception into the refusal UNREADABLE with the class name of the exception, a fault of the reader and never of the
    model, so the planning call cannot raise. The notes on dropped arguments ride on Plan.notes."""
    try:
        return _usable(text, table, forms, plan_length, facts)
    except plan_schema.PlanError as exc:
        return plan_schema.Parsed(plan=None, unusable=None, refusal=plan_schema.Refusal(reason=str(exc)))
    except Exception as exc:  # the last guard of the boundary, RecursionError included
        return plan_schema.Parsed(plan=None, unusable=None, refusal=plan_schema.Refusal(reason=UNREADABLE, fault=type(exc).__name__))


def parse_candidates(raw, table, facts=None):
    """The model's own candidates of a plan in its order, each {argument that states the answer: value, ..., "cites": [...]}: the
    candidate arguments of the first commit write that holds any, as written, and those it leaves out at the values that the key
    omitted names where the facts are given; the check holds the values against the facts. A key that is no candidate argument is
    not read."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise plan_schema.PlanError("candidates must be a list")
    row = next((table.tools[name] for name in table.commit_tools() if table.tools[name].candidate), None)
    arguments = row.candidate if row is not None else ()
    out = []
    for i, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            raise plan_schema.PlanError(f"candidate {i} must be an object of the arguments that state the answer")
        cites = item.get("cites") or []
        if not isinstance(cites, list) or not all(isinstance(x, str) for x in cites):
            raise plan_schema.PlanError(f"candidate {i}: cites must be a list of identifier strings")
        values = {argument: item[argument] for argument in arguments if argument in item}
        if row is not None:
            _omitted(row, values, facts, arguments)
        out.append({**{a: values[a] for a in arguments if a in values}, "cites": [x.strip() for x in cites if x.strip()]})
    return out


def parse_differential(text):
    """The differential of the orientation turn: a list of {component, expected_symptoms, failure_mode_ids}."""
    data = last_json_object(text or "")
    if data is None:
        raise plan_schema.PlanError(NO_OBJECT)
    items = data.get("differential")
    if not isinstance(items, list):
        raise plan_schema.PlanError("the reply needs a list under differential")
    out = []
    for i, item in enumerate(items, 1):
        if not isinstance(item, dict) or not isinstance(item.get("component"), str):
            raise plan_schema.PlanError(f"differential entry {i} needs a component")
        ids = item.get("failure_mode_ids") or []
        if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
            raise plan_schema.PlanError(f"differential entry {i}: failure_mode_ids must be a list of strings")
        out.append({"component": item["component"], "expected_symptoms": str(item.get("expected_symptoms", "")), "failure_mode_ids": ids})
    return out
