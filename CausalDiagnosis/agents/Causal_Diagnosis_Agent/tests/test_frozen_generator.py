"""The generator of the freeze in the present agent (plan/reply_schema.plan_schema_of(table, forms, options), CausalDiagnosis/docs/general-agent-plan.md,
section The plan, The schema of a reply), driven by the table alone: tested on the five fixture tables of the freeze, the rig on its own
action server, the two rows of AssetOpsBench's servers, the made-up port and the single tool, each with a control, and on the present
agent's table of every registered row on both surfaces, with and without the diagnostics server, from the listing of an episode."""
import functools
import inspect
import json
from types import SimpleNamespace

import pytest

from CausalDiagnosis.agents.Causal_Diagnosis_Agent.plan import readers, reply_schema
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tests.test_tool_table import LIVE_CASES, _live_table, live_id
from CausalDiagnosis.agents.utils.declaration import Table
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan import reply_schema as frozen
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.tests import fixture_declarations as fx

OPTIONS = SimpleNamespace(recall=True, plan_length=None)
RIG_TOOLS = ("get_asset_profile", "read_sensors", "get_current_time", "wait_for_notification", "summarize_changes_since", "get_failure_modes",
             "get_fix_history", "lookup_fix", "submit_diagnosis", "declare_insufficient_evidence", "create_work_order", "finish")


def _tables():
    return {"rig": fx.rig_declaration().table(fx.listing("rig")),
            **{f"aob_{row}": fx.aob_declaration(row).table(fx.listing(f"aob_{row}")) for row in fx.AOB_ROWS},
            "port": fx.port_declaration().table(fx.port_listing()), "single": fx.single_declaration().table(fx.single_listing())}


def _forms(table):
    """The forms of the answers of a table, as the page's expectation_forms builds them without a module."""
    out = {}
    for name, row in table.tools.items():
        forms = {}
        if row.answer == "records":
            forms["outside"] = functools.partial(readers.read_list, name="expect.outside")
        if row.answer == "text" and row.words:
            forms["word"] = functools.partial(readers.read_name, names=row.words, name="expect.word")
        if table.declaration.events:
            forms["no_event"] = functools.partial(readers.read_list, name="expect.no_event")
        out[name] = forms
    return out


def _schema(name, options=OPTIONS):
    table = _tables()[name]
    return reply_schema.plan_schema_of(table, _forms(table), options)


def _variants(schema):
    return {v["properties"]["tool"]["const"]: v for v in schema["properties"]["steps"]["items"]["anyOf"]}


def _keywords(node):
    """Every keyword of a schema, walked through the keywords that hold schemas."""
    if not isinstance(node, dict):
        return set()
    found = set(node)
    for key, value in node.items():
        if key == "properties":
            found |= set().union(*(_keywords(sub) for sub in value.values())) if value else set()
        elif key in ("items", "additionalProperties"):
            found |= _keywords(value)
        elif key == "anyOf":
            found |= set().union(*(_keywords(sub) for sub in value))
    return found


def _steppable(table):
    return [name for name, row in table.tools.items() if row.role != "advice" and not row.withheld]


def _objects(schema):
    """(place, object) of every object that the generator writes, the nested ones included, found by walking the keywords that hold
    schemas: the head, an entry of the candidates, each step under the name of its tool, and every object below them under the place
    that holds it and the name of its property, such as the args and the expect of a step and an argument that is an object itself."""
    yield from _walk("head", schema)


def _is_object(node):
    kind = node.get("type")
    return kind == "object" or (isinstance(kind, list) and "object" in kind) or "properties" in node


def _walk(place, node):
    """(place, object) of node and of every object under it, in the order of the schema; an entry of the items or of anyOf takes the
    place of the array or of the choice, and a step form the name of its tool."""
    if not isinstance(node, dict):
        return
    if _is_object(node):
        yield place, node
    for key, sub in (node.get("properties") or {}).items():
        yield from _walk(key if place == "head" else f"{place}.{key}", sub)
    if isinstance(node.get("additionalProperties"), dict):
        yield from _walk(f"{place}.*", node["additionalProperties"])
    if isinstance(node.get("items"), dict):
        yield from _walk(place, node["items"])
    for i, sub in enumerate(node.get("anyOf") or ()):
        tool = ((sub.get("properties") or {}).get("tool") or {}).get("const") if isinstance(sub, dict) else None
        yield from _walk(tool or f"{place}[{i}]", sub)


def _as_listed(stated, listed):
    """An argument stated as its listed schema without the annotations, with no keyword beside it but the lower bound of its reader; any
    value where its listed schema holds a keyword outside the allowed set."""
    kept = {key: value for key, value in listed.items() if key not in reply_schema.ANNOTATIONS}
    if not set(kept) <= set(reply_schema.KEYWORDS):
        return stated == {}
    return {key: value for key, value in stated.items() if key in kept or key not in ("minimum", "minLength")} == kept


def _rules_broken(schema, table):
    """The rules of the closed objects and of the candidates that a plan's schema breaks on a table, each as (rule, place), read against the
    rows and their listed schemas alone: every object that the generator writes takes no key that it does not state, and the head holds
    candidates exactly where a commit write holds candidate arguments, an entry with the candidate arguments of the first such write,
    each typed by its listed schema, and cites."""
    broken = [("closed", place) for place, node in _objects(schema) if node.get("additionalProperties") is not False]
    row = next((table.tools[name] for name in table.commit_tools() if table.tools[name].candidate), None)
    if ("candidates" in schema["properties"]) is (row is None):
        return [*broken, ("head", tuple(schema["properties"]))]
    if row is None:
        return broken
    stated = _entry(schema)["properties"]
    if set(stated) - {"cites"} != set(row.candidate):
        broken.append(("arguments", tuple(stated)))
    broken += [("type", name) for name in row.candidate if name in stated and not _as_listed(stated[name], row.schema["properties"][name])]
    if "cites" not in stated:
        broken.append(("cites", "candidates"))
    return broken


def _entry(schema):
    return schema["properties"]["candidates"]["items"]


def _first_argument(schema):
    return next(name for name in _entry(schema)["properties"] if name != "cites")


def _another_type(schema):
    stated = _entry(schema)["properties"]
    name = _first_argument(schema)
    stated[name] = {"type": "integer" if stated[name].get("type") == "string" else "string"}


# a fault of each rule of the candidates: the rule that it breaks, and the change of the schema
PLANTED = (("head", lambda schema: schema["properties"].pop("candidates")),
           ("arguments", lambda schema: _entry(schema)["properties"].pop(_first_argument(schema))),
           ("type", _another_type),
           ("cites", lambda schema: _entry(schema)["properties"].pop("cites")))


def _assert_closed_with_its_candidates(schema, table):
    """The schema breaks no rule of the closed objects and of the candidates; controls: each object opened in a copy, and each fault of
    PLANTED in a copy, breaks its own rule."""
    assert _rules_broken(schema, table) == []
    for i, (place, _node) in enumerate(_objects(schema)):
        opened = json.loads(json.dumps(schema))
        del list(_objects(opened))[i][1]["additionalProperties"]
        assert _rules_broken(opened, table) == [("closed", place)]
    for rule, change in PLANTED if "candidates" in schema["properties"] else ():
        faulty = json.loads(json.dumps(schema))
        change(faulty)
        assert [broken for broken, _place in _rules_broken(faulty, table)] == [rule], rule


def test_the_generator_takes_the_parameters_of_the_freeze_and_a_signature_of_kinds_modes_and_plan_length_does_not():
    assert tuple(inspect.signature(reply_schema.plan_schema_of).parameters) == tuple(inspect.signature(frozen.plan_schema_of).parameters)
    # control: a schema function of the signature (kinds, modes, plan_length), that of the kind form, fails the pin
    def of_the_kind_form(kinds, modes, plan_length=None):
        return {}

    assert tuple(inspect.signature(of_the_kind_form).parameters) != tuple(inspect.signature(frozen.plan_schema_of).parameters)


@pytest.mark.parametrize("name", ["rig", "aob_base", "aob_real_time", "port", "single"])
def test_every_fixture_table_gives_a_schema_of_the_allowed_keywords_with_one_form_per_tool_a_step_can_name(name):
    table, schema = _tables()[name], _schema(name)
    assert _keywords(schema) <= set(reply_schema.KEYWORDS)
    assert list(_variants(schema)) == _steppable(table) + ["recall"]
    assert schema["required"] == ["why", "steps"] and list(schema["properties"])[:2] == ["why", "follow"]
    assert schema == _schema(name) and reply_schema.digest(schema) == reply_schema.digest(_schema(name))  # one table, one schema
    _assert_closed_with_its_candidates(schema, table)


def test_the_head_holds_the_candidates_of_the_first_commit_write_that_holds_candidate_arguments_and_none_where_no_write_holds_any():
    table = _tables()["rig"]
    # the rows turned round, so that a commit write without candidate arguments comes first: the candidates are those of the other
    turned = Table(table.declaration, dict(reversed(table.tools.items())))
    assert not turned.tools[turned.commit_tools()[0]].candidate
    schema = reply_schema.plan_schema_of(turned, _forms(turned), OPTIONS)
    assert _rules_broken(schema, turned) == []
    # the rows without those that hold candidate arguments, a commit write among them: no candidates
    without = Table(table.declaration, {n: r for n, r in table.tools.items() if not r.candidate})
    assert without.commit_tools()
    schema = reply_schema.plan_schema_of(without, _forms(without), OPTIONS)
    assert _rules_broken(schema, without) == []
    # control: a head with the candidates of the whole table breaks the rule on the table without them
    head, whole = schema["properties"], _schema("rig")["properties"]
    schema["properties"] = {name: whole[name] if name == "candidates" else head[name] for name in whole}
    assert _rules_broken(schema, without) == [("head", tuple(whole))]


def _enums(node):
    """Every list of values under the keyword enum of a schema, each as a tuple, walked through every object and array."""
    if isinstance(node, dict):
        found = {tuple(node["enum"])} if isinstance(node.get("enum"), list) else set()
        return found.union(*(_enums(value) for value in node.values()))
    if isinstance(node, list):
        return set().union(*(_enums(value) for value in node))
    return set()


@pytest.mark.parametrize(("surface", "preset", "server"), LIVE_CASES, ids=[live_id(case) for case in LIVE_CASES])
def test_the_table_of_every_registered_row_gives_a_schema_of_the_allowed_keywords_that_follows_its_rows(surface, preset, server):
    """The generator on the present agent's table of every registered row, on both surfaces, with and without the diagnostics server, from the listing
    of an episode: only the allowed keywords, one form per tool that a step can name, no value of the facts (no path of the facts and
    no list of values that neither the listing nor a row states), and each form read against its row: the tool as a constant, the
    listed arguments without those a fill writes and with the rank where the row holds candidate arguments, the least counts, an
    argument required where the listing requires it and nothing covers it, the expectations of its forms and evidence only where a
    fill takes it, every object closed, and the candidates of the head read against the commit write that holds candidate arguments.
    Controls: a keyword planted in a step form is found by the walk, a list of values that nothing states by the test of the values,
    and an opened object and each fault planted in the candidates by their own rule."""
    _surface, listing, table = _live_table(surface, preset, server)
    forms = readers.expectation_forms(table, ())
    schema = reply_schema.plan_schema_of(table, forms, OPTIONS)
    steps = _variants(schema)
    print(f"{live_id((surface, preset, server))}: {len(steps)} step forms")
    assert _keywords(schema) <= set(reply_schema.KEYWORDS)
    assert list(steps) == _steppable(table) + ["recall"]
    assert schema["required"] == ["why", "steps"] and list(schema["properties"])[:2] == ["why", "follow"]
    assert schema == reply_schema.plan_schema_of(table, forms, OPTIONS)  # one table, one schema
    text = json.dumps(schema)
    assert "levels." not in text and "healthy." not in text
    stated = set().union(*(_enums(tool.inputSchema) for tools in listing.values() for tool in tools)) | {tuple(r.words) for r in table.tools.values() if r.words}
    assert _enums(schema) <= stated, _enums(schema) - stated
    for name in _steppable(table):
        row, form = table.tools[name], steps[name]["properties"]
        listed = (row.schema or {}).get("properties") or {}
        arguments = form["args"]["properties"]
        covered = {*row.fills, *row.omitted, *row.candidate, *((row.each,) if row.each else ())}
        assert form["tool"] == {"const": name} and form["args"]["additionalProperties"] is False, name
        assert set(arguments) == {n for n in listed if n not in row.fills} | ({"candidate"} if row.candidate else set()), name
        assert all(arguments[n].get("minimum") == least for n, least in row.minimum.items() if n in arguments), name
        required = {n for n in (row.schema or {}).get("required") or () if n in arguments and n not in covered}
        assert set(form["args"].get("required", ())) == required, name
        assert set(form.get("expect", {}).get("properties", {})) == set(forms.get(name) or {}), name
        assert ("evidence" in form) is ("evidence" in row.fills.values()), name
    _assert_closed_with_its_candidates(schema, table)
    # controls: a keyword planted in the arguments of the first step form is found by the walk, and a list of values planted beside
    # the free text by the test of the values
    planted = json.loads(text)
    planted["properties"]["why"]["enum"] = ["a value that neither the listing nor a row states"]
    assert not _enums(planted) <= stated
    schema["properties"]["steps"]["items"]["anyOf"][0]["properties"]["args"]["multipleOf"] = 2
    assert not _keywords(schema) <= set(reply_schema.KEYWORDS)


def test_a_keyword_outside_the_allowed_set_is_found_by_the_walk():
    # control of the keyword test: a planted keyword deep inside a step form is seen
    schema = _schema("rig")
    schema["properties"]["steps"]["items"]["anyOf"][1]["properties"]["args"]["properties"]["cycles"]["multipleOf"] = 2
    assert not _keywords(schema) <= set(reply_schema.KEYWORDS)


def test_an_argument_that_is_an_object_itself_is_found_by_the_walk_while_it_is_open():
    # control of the closed rule: an object planted as an argument of a step form, with an object inside it, is found at its place
    # while it takes keys that it does not state, the inner one too, and once both are closed each of them, opened in a copy, breaks
    # the closed rule alone
    table, schema = _tables()["rig"], _schema("rig")
    name, step = next((name, step) for name, step in _variants(schema).items() if step["properties"].get("args", {}).get("properties"))
    planted = {"type": "object", "properties": {"inner": {"type": "object", "properties": {"value": {"type": "string"}}}}}
    step["properties"]["args"]["properties"]["planted"] = planted
    assert _rules_broken(schema, table) == [("closed", f"{name}.args.planted"), ("closed", f"{name}.args.planted.inner")]
    planted["additionalProperties"] = False
    assert _rules_broken(schema, table) == [("closed", f"{name}.args.planted.inner")]
    planted["properties"]["inner"]["additionalProperties"] = False
    _assert_closed_with_its_candidates(schema, table)


def test_on_the_rig_each_form_follows_the_keys_of_its_row():
    steps = _variants(_schema("rig"))
    assert set(steps) == set(RIG_TOOLS) - {"get_current_time", "lookup_fix"} | {"recall"}  # withheld rows stay out, advice tools too
    read = steps["read_sensors"]["properties"]
    assert read["args"]["required"] == ["sensor_group"] and read["args"]["properties"]["cycles"] == {"type": "integer", "minimum": 1}
    assert set(read["expect"]["properties"]) == {"outside", "no_event"} and "evidence" not in read
    diagnosis = steps["submit_diagnosis"]["properties"]
    assert set(diagnosis["args"]["properties"]) == {"cooler", "valve", "pump", "accumulator", "candidate"}  # evidence_ids is filled
    assert "required" not in diagnosis["args"] and diagnosis["evidence"] == {"type": "array", "items": {"type": "string"}}
    order = steps["create_work_order"]["properties"]["args"]
    assert order == {"type": "object", "properties": {"component": {"type": "string", "minLength": 1}}, "required": ["component"], "additionalProperties": False}
    assert "required" not in steps["get_failure_modes"]["properties"]["args"]  # each covers component
    # a string takes the lower bound of read_text, but the argument of each, whose empty string stands for every legal value
    assert steps["get_failure_modes"]["properties"]["args"]["properties"]["component"] == {"type": "string"}
    assert steps["wait_for_notification"]["properties"]["args"]["properties"] == {"timeout": {"type": "integer", "minimum": 1}}
    assert steps["finish"]["properties"]["args"]["properties"] == {}  # the summary is filled
    assert steps["recall"]["properties"]["args"]["properties"]["series"] == {"type": "string", "minLength": 1}
    candidate = _schema("rig")["properties"]["candidates"]["items"]
    assert set(candidate["properties"]) == {"cooler", "valve", "pump", "accumulator", "cites"} and "required" not in candidate


def test_on_the_rows_of_assetopsbench_the_row_without_each_requires_its_component_and_the_carried_extent_takes_no_argument():
    steps = _variants(_schema("aob_base"))
    assert steps["get_failure_modes"]["properties"]["args"]["required"] == ["component"]
    assert steps["get_failure_modes"]["properties"]["args"]["properties"]["component"] == {"type": "string", "minLength": 1}  # no each
    assert steps["stream_extent"]["properties"]["args"]["properties"] == {}
    assert "get_current_time" not in steps and "get_current_time" in _variants(_schema("aob_real_time"))


def test_the_generator_writes_no_value_of_the_facts():
    # the rig's rows name the legal levels and the healthy levels as paths of the facts; the schema writes none of them
    text = json.dumps(_schema("rig"))
    assert '"enum"' not in text and "levels." not in text and "healthy." not in text


def test_the_port_gets_the_forms_of_its_own_tools_and_a_generator_that_reads_the_rig_s_tools_fails_it():
    table = _tables()["port"]
    assert list(_variants(_schema("port"))) == _steppable(table) + ["recall"]
    assert _variants(_schema("port"))["read_gauge"]["properties"]["args"]["properties"]["gauge"] == {"type": "string", "enum": ["flow", "level", "torque"]}

    # control: a generator that keeps only the tools that the present agent's handlers know (the rig's tools) loses every tool of the port
    def mapped(table, forms, options):
        kept = Table(table.declaration, {n: r for n, r in table.tools.items() if n in RIG_TOOLS})
        return reply_schema.plan_schema_of(kept, forms, options)

    assert list(_variants(mapped(table, _forms(table), OPTIONS))) != _steppable(table) + ["recall"]


def test_the_options_set_the_count_of_steps_and_offer_the_recall():
    assert "maxItems" not in _schema("rig")["properties"]["steps"]
    assert _schema("rig", SimpleNamespace(recall=True, plan_length=3))["properties"]["steps"]["maxItems"] == 3
    assert "recall" not in _variants(_schema("rig", SimpleNamespace(recall=False, plan_length=None)))


def test_the_readers_give_their_bounds_to_the_schema():
    assert reply_schema.reader_shape(functools.partial(readers.read_count, minimum=1, name="expect.top_rank")) == {"type": "integer", "minimum": 1}
    assert reply_schema.reader_shape(functools.partial(readers.read_number, low=0, high=1, name="m")) == {"type": "number", "minimum": 0, "maximum": 1}
    assert reply_schema.reader_shape(functools.partial(readers.read_number, low=1, high=None, name="e")) == {"type": "number", "minimum": 1}
    assert reply_schema.reader_shape(functools.partial(readers.read_text, name="p")) == {"type": "string", "minLength": 1}
    assert reply_schema.reader_shape(functools.partial(readers.read_name, names=("a", "b"), name="w")) == {"enum": ["a", "b"]}


def test_a_listed_argument_that_the_keywords_cannot_write_takes_any_value_and_annotations_are_dropped():
    assert reply_schema._argument({"type": "string", "title": "T", "default": "x", "description": "d"}) == {"type": "string", "minLength": 1}
    assert reply_schema._argument({"type": "string", "pattern": "^a"}) == {}
    assert reply_schema._argument({"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}) == {"anyOf": [{"type": "string"}, {"type": "null"}]}


def test_the_readers_take_the_parameters_of_the_freeze():
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan import readers as frozen_readers

    for name in ("read_name", "read_count", "read_number", "read_text", "read_list", "read_object"):
        assert tuple(inspect.signature(getattr(readers, name)).parameters) == tuple(inspect.signature(getattr(frozen_readers, name)).parameters)


def test_the_forms_of_our_agent_keep_the_expectations_of_each_handler_and_the_schema_writes_their_bounds():
    table = _tables()["rig"]
    forms = readers.expectation_forms(table, ())
    steps = _variants(reply_schema.plan_schema_of(table, forms, OPTIONS))
    assert steps["read_sensors"]["properties"]["expect"]["properties"] == {
        "top_rank": {"type": "integer", "minimum": 1}, "top_mass_at_least": {"type": "number", "minimum": 0, "maximum": 1},
        "effective_at_most": {"type": "number", "minimum": 1}, "outside": {"type": "array"}}
    assert steps["submit_diagnosis"]["properties"]["expect"]["properties"] == {"top_rank": {"type": "integer", "minimum": 1}}
    assert steps["create_work_order"]["properties"]["expect"]["properties"] == {"recovery_at_least": {"type": "number", "minimum": 0, "maximum": 1}}
    assert steps["wait_for_notification"]["properties"]["expect"]["properties"] == {"no_event": {"type": "array"}}
    assert "expect" not in steps["finish"]["properties"] and "expect" not in steps["get_asset_profile"]["properties"]


def test_the_forms_take_the_parameters_of_the_freeze_and_name_no_tool_outside_the_table():
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next import advice as frozen_advice

    assert tuple(inspect.signature(readers.expectation_forms).parameters) == tuple(inspect.signature(frozen_advice.expectation_forms).parameters)
    port = _tables()["port"]
    assert set(readers.expectation_forms(port, ())) == set(port.tools) and not any(readers.expectation_forms(port, ()).values())


def _fields(cls):
    from dataclasses import fields

    return tuple(f.name for f in fields(cls))


def _same(actual, expected):
    return _fields(actual) == _fields(expected)


def test_the_records_steps_plans_and_the_reader_take_the_forms_of_the_freeze():
    from dataclasses import dataclass, field

    from CausalDiagnosis.agents.Causal_Diagnosis_Agent import episode_result as CausalDiagnosis_records
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent.plan import plan_schema as CausalDiagnosis_plan, reply_parser as CausalDiagnosis_reader
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next import episode_result as frozen_records
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan import plan_schema as frozen_plan, reply_parser as frozen_reader

    assert _same(CausalDiagnosis_records.StepRecord, frozen_records.StepRecord)
    for name in ("Step", "Plan", "Unusable", "Refusal", "Parsed"):
        assert _fields(getattr(CausalDiagnosis_plan, name))[:len(_fields(getattr(frozen_plan, name)))] == _fields(getattr(frozen_plan, name)), name
    step = CausalDiagnosis_plan.Step("submit_diagnosis", {}, {}, ["obs/1/x"], candidate=2)
    assert step.to_json() == frozen_plan.Step("submit_diagnosis", {}, {}, ["obs/1/x"], candidate=2).to_json()
    plan = CausalDiagnosis_plan.Plan(follow=1, why="w", steps=[step], candidates=[{"cooler": 3, "cites": []}], raw="{}")
    assert plan.to_json() == frozen_plan.Plan(follow=1, why="w", steps=[step], candidates=[{"cooler": 3, "cites": []}], raw="{}").to_json()
    for name in ("parse_usable_plan", "parse_candidates", "last_json_object"):
        assert tuple(inspect.signature(getattr(CausalDiagnosis_reader, name)).parameters) == tuple(inspect.signature(getattr(frozen_reader, name)).parameters), name

    # control: a step record whose first field is kind fails the pin
    @dataclass
    class KindRecord:
        kind: str
        args: dict
        expect: dict
        status: str
        observed: dict = field(default_factory=dict)
        note: str = ""

    assert not _same(KindRecord, frozen_records.StepRecord)
