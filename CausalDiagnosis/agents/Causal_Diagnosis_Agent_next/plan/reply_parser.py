"""The reader of a reply of the model (CausalDiagnosis/docs/general-agent-plan.md, sections The plan and The check).
parse_usable_plan and parse_differential are the two boundary functions for a reply: each takes any text and returns, and one last
guard turns any exception into the refusal "the reply could not be read" with the class name of the exception."""

import json
import sys
from . import readers
from .plan_schema import OWN_STEPS, Parsed, Plan, PlanError, Refusal, Step, Unusable


TOO_DEEP = "the reply nests its lists and objects deeper than the controller can read; return one JSON object"


def _json_integer(text):
    """An integer of the reply's JSON as the decoder hands it over (its parse_int): the integer, or an infinity of its sign when it
    has more digits than int() converts (sys.get_int_max_str_digits), which every reader refuses by its range, where the decoder
    would refuse the whole reply as an object that does not decode."""
    limit = sys.get_int_max_str_digits()
    if limit and len(text.lstrip("-")) > limit:
        return float("-inf") if text.startswith("-") else float("inf")
    return int(text)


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
                raise PlanError(f"a string of the reply holds U+{ord(item[exc.start]):04X}, half of a surrogate pair, which no text "
                                "holds alone; write every character as itself") from None
        elif isinstance(item, dict):
            stack += [*item, *item.values()]
        elif isinstance(item, list):
            stack += item
    return value


def _written_tool(raw):
    tool = raw.get("tool") if isinstance(raw, dict) else None
    return tool if isinstance(tool, str) and tool else "no tool"


def last_json_object(text):
    """The last complete top level JSON object of a text, or None."""
    decoder = json.JSONDecoder(parse_int=_json_integer)
    found, position = None, 0
    while True:
        start = text.find("{", position)
        if start < 0:
            return _encodable(found)
        try:
            value, end = decoder.raw_decode(text, start)
        except RecursionError:
            raise PlanError(TOO_DEEP) from None
        except ValueError:
            position = start + 1
            continue
        found = value
        position = start + max(end - start, 1)


def _reply_object(text):
    """The object that a reply is read from: the last complete top level JSON object of the text, refused by name when the reply is
    no text, holds no object, or holds half of a surrogate pair anywhere, since the plan keeps the whole text as its raw reply."""
    if not isinstance(text, str):
        raise PlanError("the reply must be text")
    _encodable(text)
    data = last_json_object(text)
    if data is None:
        raise PlanError("no JSON object found in the reply")
    return data


def _need(read, name):
    value, reason = read
    if reason is not None:
        raise PlanError(reason if reason.startswith(f"{name}:") else f"{name}: {reason}")
    return value


def _texts(value, name):
    return [_need(readers.read_text(item, f"{name}[{index}]"), f"{name}[{index}]")
            for index, item in enumerate(_need(readers.read_list(value, name), name), 1)]


def _unknown(value, allowed, name):
    extra = set(value) - set(allowed)
    if extra:
        raise PlanError(f"{name}: unknown keys {', '.join(sorted(extra))}")


def read_value(value, schema, name):
    """Read supported shapes; the live checker judges unsupported schemas."""
    supported = {"type", "properties", "required", "additionalProperties", "const", "enum", "anyOf",
                 "items", "minItems", "maxItems", "minLength", "minimum", "maximum", "description", "title", "default"}
    if not isinstance(schema, dict) or set(schema) - supported:
        return readers.copy_json(value)
    if "anyOf" in schema:
        for form in schema["anyOf"]:
            try:
                return read_value(value, form, name)
            except PlanError:
                pass
        raise PlanError(f"{name}: no allowed argument form matches")
    kind = schema.get("type")
    if isinstance(kind, list):
        return read_value(value, {"anyOf": [{**schema, "type": part} for part in kind]}, name)
    if kind == "integer":
        value = _need(readers.read_count(value, schema.get("minimum", -readers.MAX_COUNT - 1), name), name)
        if "maximum" in schema and value > schema["maximum"]:
            raise PlanError(f"{name}: must be at most {schema['maximum']}")
    elif kind == "number":
        value = _need(readers.read_number(value, schema.get("minimum"), schema.get("maximum"), name), name)
    elif kind == "string":
        value = _need(readers.read_text(value, name), name)
        if len(value) < schema.get("minLength", 0):
            raise PlanError(f"{name}: text is shorter than its declared minimum")
    elif kind == "boolean":
        if not isinstance(value, bool):
            raise PlanError(f"{name}: must be a boolean")
    elif kind == "null":
        if value is not None:
            raise PlanError(f"{name}: must be null")
    elif kind == "array":
        value = _need(readers.read_list(value, name), name)
        if len(value) < schema.get("minItems", 0) or "maxItems" in schema and len(value) > schema["maxItems"]:
            raise PlanError(f"{name}: list length is outside its declared bounds")
        value = [read_value(item, schema.get("items", {}), f"{name}[{index}]") for index, item in enumerate(value, 1)]
    elif kind == "object":
        value = _need(readers.read_object(value, name), name)
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            _unknown(value, properties, name)
        for key in schema.get("required", ()):
            if key not in value:
                raise PlanError(f"{name}: {key} is required")
        value = {key: read_value(item, properties.get(key, {}), f"{name}.{key}") for key, item in value.items()}
    if "enum" in schema and not any(value == item and (isinstance(value, bool) == isinstance(item, bool)) for item in schema["enum"]):
        raise PlanError(f"{name}: must be one of its declared values")
    if "const" in schema and (value != schema["const"] or isinstance(value, bool) != isinstance(schema["const"], bool)):
        raise PlanError(f"{name}: differs from its declared constant")
    return value


def write_fixed(row, args):
    """Write the fixed omitted values of a row that args leave out."""
    for name, source in row.omitted.items():
        if name not in args and source.startswith("fixed:"):
            written = source[len("fixed:"):]
            try:
                args[name] = json.loads(written)
            except ValueError:
                args[name] = written


def _omitted(row, args, facts, names=None):
    """Write the omitted values of a row that its arguments leave out: the fixed ones, and once the facts are given the ones that
    name a path of the facts that the facts hold. A path that the facts lack stays unwritten, so the check names it."""
    # imported here: preparation reads the value readers of this module
    from .preparation import MISSING, fact_value

    write_fixed(row, args)
    if facts is None:
        return
    for name, path in row.omitted.items():
        if name in args or path.startswith("fixed:") or names is not None and name not in names:
            continue
        value = fact_value(facts, path)
        if value is not MISSING:
            args[name] = value


def parse_candidates(raw, table, facts=None):
    """The model's own candidates of a plan, best first, each a value for each argument that states the answer and its cites; an
    argument left out takes the value that the key omitted names, a path of the facts where facts is given."""
    raw = _need(readers.read_list(raw, "candidates"), "candidates")
    rows = [row for row in table.tools.values() if row.commits and row.candidate]
    result = []
    for index, item in enumerate(raw, 1):
        name = f"candidate {index}"
        item = _need(readers.read_object(item, name), name)
        cites = _texts(item.pop("cites", []), f"{name}.cites")
        matched, errors = None, []
        for row in rows:
            try:
                _unknown(item, row.candidate, name)
                args = dict(item)
                _omitted(row, args, facts, row.candidate)
                properties = row.schema.get("properties", {})
                for key in row.candidate:
                    if key not in args:
                        if key in row.schema.get("required", ()) and key not in row.omitted:
                            raise PlanError(f"{name}: {key} is required")
                    else:
                        args[key] = read_value(args[key], properties.get(key, {}), f"{name}.{key}")
                matched = {key: value for key, value in args.items() if key in row.candidate}
                break
            except PlanError as error:
                errors.append(str(error))
        if matched is None:
            raise PlanError(errors[0] if errors else f"{name}: no tool declares candidate arguments")
        result.append({**matched, "cites": cites})
    return result


def _recall(args):
    _unknown(args, ("observations", "series"), "recall.args")
    span = _need(readers.read_list(args.get("observations"), "recall.observations"), "recall.observations")
    if len(span) != 2:
        raise PlanError("recall.observations: must contain first and last")
    span = [_need(readers.read_count(value, 1, "recall.observations"), "recall.observations") for value in span]
    if span[0] > span[1]:
        raise PlanError("recall.observations: first must not follow last")
    result = {"observations": span}
    if "series" in args:
        result["series"] = _need(readers.read_text(args["series"], "recall.series"), "recall.series")
    return result


def _step(raw, table, forms, facts):
    raw = _need(readers.read_object(raw, "step"), "step")
    _unknown(raw, ("tool", "args", "expect", "evidence"), "step")
    tool = _need(readers.read_name(raw.get("tool"), (*[row.name for row in table.tools.values() if row.role != "advice"], *OWN_STEPS), "step.tool"), "step.tool")
    args = _need(readers.read_object(raw.get("args", {}), f"{tool}.args"), f"{tool}.args")
    expect = _need(readers.read_object(raw.get("expect", {}), f"{tool}.expect"), f"{tool}.expect")
    _unknown(expect, forms.get(tool, {}), f"{tool}.expect")
    expect = {key: _need(forms[tool][key](value), f"{tool}.expect.{key}") for key, value in expect.items()}
    if tool == "recall":
        return Step(tool, _recall(args), expect, [])
    row = table.tools[tool]
    properties = row.schema.get("properties", {})
    allowed = set(properties) | set(row.fills) | ({"candidate"} if row.candidate else set())
    _unknown(args, allowed, f"{tool}.args")
    explicit = set(args) & set(row.candidate)
    candidate = None
    if row.candidate:
        if "candidate" in args:
            candidate = _need(readers.read_count(args.pop("candidate"), 1, f"{tool}.candidate"), f"{tool}.candidate")
            if explicit:
                raise PlanError(f"{tool}: give candidate arguments or a rank, not both")
        elif not explicit:
            candidate = 1
    if row.each and args.get(row.each) in (None, ""):
        args.pop(row.each, None)
    _omitted(row, args, facts)
    if row.waits and row.waits in args:
        args[row.waits] = max(1, _need(readers.read_count(args[row.waits], 0, f"{tool}.{row.waits}"), f"{tool}.{row.waits}"))
    for key in row.schema.get("required", ()):
        if key not in args and key not in row.fills and key not in row.omitted and key != row.each and not (candidate and key in row.candidate):
            raise PlanError(f"{tool}: {key} is required")
    # The checker drops written fills with a board note and resolves facts paths.
    args = {key: value if key in row.fills else read_value(value, properties.get(key, {}), f"{tool}.{key}")
            for key, value in args.items()}
    for key, minimum in row.minimum.items():
        if key in args and key not in row.fills:
            args[key] = _need(readers.read_count(args[key], minimum, f"{tool}.{key}"), f"{tool}.{key}")
    evidence = _texts(raw.get("evidence", []), f"{tool}.evidence") if "evidence" in row.fills.values() else []
    return Step(tool, args, expect, evidence, candidate)


def parse_usable_plan(text, table, forms, plan_length, facts=None):
    """The Parsed of a reply: the plan up to its first step that cannot be used, with that step as Unusable, or the Refusal of a
    reply without a plan head. forms is {tool: {expectation key: reader}} (expectation_forms of the advice package); plan_length
    is the count of steps that a plan may hold, or None. An argument that a row fills is dropped with a note. A step carries
    evidence only where its row fills an argument from evidence; on a step of another tool the key is not read. A rank written as
    "candidate" under the args of a step of a commit write with candidate arguments is lifted into Step.candidate, and a step of
    such a write that writes none of those arguments and no rank follows the candidate of rank 1, which what the reply itself
    writes decides before any omitted value is written. Then an argument that a row states under omitted and that a step or a
    candidate leaves out takes its value, before the check; facts is the public facts once the facts tool is answered, else None,
    from which an omitted value that names a path of the facts is written, so that before the facts only fixed values are."""
    try:
        data = _reply_object(text)
        _unknown(data, ("follow", "why", "candidates", "steps"), "plan")
        steps = _need(readers.read_list(data.get("steps"), "steps"), "steps")
        if not steps:
            raise PlanError("steps must contain at least one entry")
        if plan_length is not None and len(steps) > plan_length:
            raise PlanError(f"the plan has {len(steps)} steps, at most {plan_length} are allowed")
        follow = None if data.get("follow") is None else _need(readers.read_count(data["follow"], 1, "follow"), "follow")
        why = _need(readers.read_text(data.get("why"), "why"), "why")
        candidates = parse_candidates(data.get("candidates", []), table, facts)
        parsed, unusable = [], None
        for index, entry in enumerate(steps, 1):
            try:
                parsed.append(_step(entry, table, forms, facts))
            except PlanError as error:
                unusable = Unusable(index, (str(error),), tuple(_written_tool(item) for item in steps[index - 1:]))
                break
        return Parsed(Plan(follow, why, parsed, candidates, text), unusable, None)
    except PlanError as error:
        return Parsed(None, None, Refusal(str(error)))
    except Exception as error:
        return Parsed(None, None, Refusal("the reply could not be read", type(error).__name__))


def parse_differential(text):
    """(entries, Refusal or None): the differential of the orientation turn, each entry {"component", "expected_symptoms", "failure_mode_ids"},
    the names of the present agent's differential, which both agents keep."""
    try:
        data = _reply_object(text)
        _unknown(data, ("differential",), "orientation")
        entries = _need(readers.read_list(data.get("differential"), "differential"), "differential")
        result = []
        for index, entry in enumerate(entries, 1):
            name = f"differential entry {index}"
            entry = _need(readers.read_object(entry, name), name)
            _unknown(entry, ("component", "expected_symptoms", "failure_mode_ids"), name)
            result.append({"component": _need(readers.read_text(entry.get("component"), f"{name}.component"), f"{name}.component"),
                           "expected_symptoms": _need(readers.read_text(entry.get("expected_symptoms"), f"{name}.expected_symptoms"),
                                                      f"{name}.expected_symptoms"),
                           "failure_mode_ids": _texts(entry.get("failure_mode_ids", []), f"{name}.failure_mode_ids")})
        return result, None
    except PlanError as error:
        return [], Refusal(str(error))
    except Exception as error:
        return [], Refusal("the reply could not be read", type(error).__name__)
