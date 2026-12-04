"""Array arguments written as comma text, read by the port's argument model (react_tool_adapter.mcp_tool) as their items. IBM's
servers type a list of names, as the history tool's sensors (Optional[List[str]]), and ReActXen hands the key=value form of an
Action Input to a tool as text, so sensors=a, b reached the port as one text, which its model refused with list_type before any
call. An array of text now reads a text that is not JSON as its comma items, each without the spaces around it and its outer
quotes as a text field peels them, a single name as a list of one, and the engine's forms for no value as no value. FastMCP's own
schema of one synthetic signature is the input, and every field of another type reads as the server reads it, as before."""
import contextlib
import inspect
import itertools
import json
from enum import Enum
from typing import Optional, Union

import pytest
from mcp.server.fastmcp.utilities.func_metadata import func_metadata
from pydantic import BaseModel, ValidationError

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import react_tool_adapter
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import REVIEW_OK, ScriptedEndpoint, finish, step
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.text_completion_route import CompletionRoute, activated
from CausalDiagnosis.frameworks.AssetOpsBench.agents.ReActXen.agents.react.agents import ReactReflectAgent
from CausalDiagnosis.frameworks.AssetOpsBench.agents.ReActXen.agents.react.prompts.systemprompts import REACT_REFLECT_INSTRUCTION
from CausalDiagnosis.frameworks.AssetOpsBench.agents.ReActXen.utils.tool_description import get_tool_description


def synthetic(names: list[str], more: Optional[list[str]] = None, counts: Optional[list[int]] = None, label: Optional[str] = None,
              limit: Optional[int] = None) -> str:
    """A tool with a required and an optional array of text, an optional array of integers, an optional text and an optional
    integer."""
    return "ok"


METADATA = func_metadata(synthetic)
SCHEMA = METADATA.arg_model.model_json_schema(by_alias=True)  # the input schema that FastMCP lists for the tool
REFUSED = "refused"
TAKEN = {"names": ["a"]}


def server_reading(arguments, metadata=METADATA):
    """The arguments the server's function receives, after the transport, pre_parse_json and the argument model, or REFUSED."""
    sent = json.loads(json.dumps(arguments))
    try:
        return metadata.arg_model.model_validate(metadata.pre_parse_json(sent)).model_dump_one_level()
    except ValidationError:
        return REFUSED


def port_sends(tool_input, schema=SCHEMA):
    """The arguments that the port's tool sends to the server for an Action Input the engine hands it, or REFUSED when its
    argument model refuses them before any call."""
    sent = []
    tool = react_tool_adapter.mcp_tool("synthetic", "", schema, lambda arguments: sent.append(arguments) or "ok")
    try:
        tool.run(tool_input)
    except ValueError:
        return REFUSED
    return sent[0]


@pytest.mark.parametrize("field", ["names", "more"])
@pytest.mark.parametrize("text, items", [
    ("a,b", ["a", "b"]), (" a , b ", ["a", "b"]), ('"a", "b"', ["a", "b"]), ("'a','b'", ["a", "b"]), ('"a, b"', ["a", "b"]),
    ("pump 1, Tank_Level", ["pump 1", "Tank_Level"]), ("a", ["a"]), ('"a"', ["a"]),
], ids=["comma text", "spaces", "quoted items", "single quotes", "quoted whole", "names with spaces", "single name", "quoted name"])
def test_a_comma_text_in_an_array_of_text_is_sent_as_its_items_and_the_server_takes_them(field, text, items):
    sent = port_sends({**TAKEN, field: text})
    assert sent != REFUSED and sent[field] == items
    assert server_reading(sent)[field] == items


@pytest.mark.parametrize("field", ["names", "more"])
def test_a_json_array_text_in_an_array_of_text_is_that_list(field):
    sent = port_sends({**TAKEN, field: '["a", "b, c"]'})
    assert sent != REFUSED and sent[field] == ["a", "b, c"] == server_reading({**TAKEN, field: '["a", "b, c"]'})[field]


@pytest.mark.parametrize("field", ["names", "more"])
def test_an_item_quoted_among_others_keeps_the_spaces_inside_its_quotes_as_a_json_list_does(field):
    sent = port_sends({**TAKEN, field: '" a ", "b"'})
    assert sent != REFUSED and sent[field] == [" a ", "b"] == server_reading({**TAKEN, field: '[" a ", "b"]'})[field]
    assert server_reading(sent)[field] == [" a ", "b"]


@pytest.mark.parametrize("field", ["names", "more"])
@pytest.mark.parametrize("text, items", [('" a "', ["a"]), ('" a , b "', ["a", "b"])])
def test_quotes_around_the_whole_text_go_with_the_spaces_inside_them(field, text, items):
    sent = port_sends({**TAKEN, field: text})
    assert sent != REFUSED and sent[field] == items and server_reading(sent)[field] == items


@pytest.mark.parametrize("text", [None, '""', "''", "", "   ", ",", "null"], ids=["None", "two quotes", "two single quotes", "empty",
                                                                             "spaces", "a lone comma", "JSON null"])
def test_the_forms_for_no_value_leave_an_optional_array_unset_and_are_refused_in_a_required_one(text):
    assert port_sends({**TAKEN, "more": text}) == {"names": ["a"], "more": None, "counts": None, "label": None, "limit": None}
    assert port_sends({"names": text}) == REFUSED


@pytest.mark.parametrize("text", ["[a, b]", "[a", "[", '"[a, b]"'])
def test_a_text_in_brackets_that_is_not_json_is_refused_as_before(text):
    """The bracket form breaks in IBM's reader of an Action Input before any call, and stays refused here."""
    assert port_sends({**TAKEN, "more": text}) == REFUSED and port_sends({"names": text}) == REFUSED


NAMES = ["a", "b2", "pump 1", "Tank_Level", "x-y", "a.b/c", "5", "1.5", "true", "Ünï"]  # no comma, quote, bracket or outer space


def joined_forms(names):
    """The ways a model writes a list of names as text: commas alone, a space after each comma, each name in quotes of either
    kind, and the whole in quotes."""
    yield ",".join(names)
    yield ", ".join(names)
    yield ", ".join(f'"{name}"' for name in names)
    yield ",".join(f"'{name}'" for name in names)
    yield '"' + ", ".join(names) + '"'


def test_any_list_of_names_written_as_comma_text_reads_back_as_that_list():
    lists = [list(names) for size in (1, 2, 3) for names in itertools.permutations(NAMES, size)]
    assert len(lists) > len(NAMES) ** 2
    for names, field in itertools.product(lists, ("names", "more")):
        for text in joined_forms(names):
            sent = port_sends({**TAKEN, field: text})
            assert sent != REFUSED and sent[field] == names == server_reading(sent)[field], (field, text)


@pytest.mark.parametrize("text", ["a,b", "a", " a , b "])
def test_a_plain_comma_text_input_to_a_first_array_of_text_is_sent_as_its_items(text):
    """A plain text Action Input goes to the first field, the way the paper's one argument tools took it."""
    sent = port_sends(text)
    assert sent == {"names": [item.strip() for item in text.split(",")]}


TEXTS = ["null", '["a", "b"]', "[1, 2]", "[]", '{"k": 1}', "{}", "5", "1.5", "true", '"x"', "a,b", "1,2", "a", "", "[", "None"]
VALUES = [None, ["a", "b"], [], [1], {"k": 1}, {}, 5, 1.5, True, "x"]


@pytest.mark.parametrize("field", ["counts", "limit"])
def test_every_field_of_another_type_reads_as_the_server_reads_it(field):
    """An array of integers and an integer: the port refuses nothing the server takes, and what it sends reads at the server as
    the raw input does, as for every field of a type other than text before this reader (test_json_text_arguments.py). A text
    field keeps its own reading (outer quotes off, a list joined by commas), which this reader does not touch."""
    for value in [*TEXTS, *VALUES]:
        arguments = {**TAKEN, field: value}
        sent, raw = port_sends(arguments), server_reading(arguments)
        assert (sent == REFUSED) <= (raw == REFUSED), arguments
        assert (REFUSED if sent == REFUSED else server_reading(sent)) == raw, arguments


def test_a_comma_text_in_an_array_of_integers_is_not_split():
    assert port_sends({**TAKEN, "counts": "1,2"}) == REFUSED == server_reading({**TAKEN, "counts": "1,2"})


class Color(str, Enum):
    RED = "red"
    BLUE = "blue"


class Reading(BaseModel):
    sensor: str


def typed_items(names: list[str], colors: Optional[list[Color]] = None, readings: Optional[list[Reading]] = None,
                pair: Optional[tuple[int, int]] = None, mixed: Optional[list[Union[int, str]]] = None) -> str:
    """Arrays whose item schema is neither text nor absent: a reference to an enumeration and to a model, a tuple's prefixItems
    and alternatives of two types."""
    return "ok"


TYPED = func_metadata(typed_items)
TYPED_SCHEMA = TYPED.arg_model.model_json_schema(by_alias=True)


@pytest.mark.parametrize("field", ["colors", "readings", "pair", "mixed"])
def test_an_array_with_any_other_item_schema_reads_as_the_server_reads_it(field):
    """Only an array whose items are listed as text or not listed reads a comma text as its items;
    any other item schema keeps the server's reading, as before this reader."""
    for value in [*TEXTS, *VALUES, "red,blue", "red", '["red"]', '[{"sensor": "a"}]']:
        arguments = {**TAKEN, field: value}
        sent, raw = port_sends(arguments, TYPED_SCHEMA), server_reading(arguments, TYPED)
        assert (sent == REFUSED) <= (raw == REFUSED), arguments
        assert (REFUSED if sent == REFUSED else server_reading(sent, TYPED)) == raw, arguments


def test_an_array_whose_item_schema_is_true_reads_a_comma_text_as_its_items():
    """JSON Schema's true admits any item, so the array is untyped and reads as an array with no item schema does."""
    schema = {"properties": {"names": {"type": "array", "items": True}}, "required": ["names"]}
    assert port_sends({"names": "a, b"}, schema) == {"names": ["a", "b"]}


def history(site_name: str, sensors: Optional[list[str]] = None) -> str:
    """IBM's history tool in the part this reader reaches: a site and an optional array of text (src/servers/iot/main.py)."""
    return "ok"


HISTORY_SCHEMA = func_metadata(history).arg_model.model_json_schema(by_alias=True)
ENGINE_PROMPT = inspect.signature(ReactReflectAgent.__init__).parameters["agent_prompt"].default


@contextlib.contextmanager
def unrendered_engine_prompt():
    """The engine renders the template of its default prompt on the first build of a process and keeps the result
    (agents/react/agents.py), so an engine build here starts from the unrendered template, and the template is left as it was
    found, whatever ran before or runs after in the process."""
    as_found = ENGINE_PROMPT.template
    ENGINE_PROMPT.template = REACT_REFLECT_INSTRUCTION
    try:
        yield
    finally:
        ENGINE_PROMPT.template = as_found


@pytest.fixture
def engine_prompt():
    with unrendered_engine_prompt():
        yield


def engine_sends(action_input):
    """The arguments that reach the server when ReActXen's own reader of an Action Input (agents/react/agents.py, the call of a
    tool: key=value pairs cut before each ", key=", or a JSON object) hands what a model wrote to the port's tool, as on the four
    IBM rows: one step, Finish and the reviewer's answer, with the keywords of the port's sub-agents (agent_builders)."""
    sent = []
    tools = [react_tool_adapter.mcp_tool("history", "Return the telemetry of a site.", HISTORY_SCHEMA,
                                         lambda arguments: sent.append(arguments) or '{"observations": []}')]
    script = [*step("I need the history.", "history", action_input), *finish("The history is read"), REVIEW_OK]
    with ScriptedEndpoint(script) as ep, activated(CompletionRoute(ep.base_url, "local", "granite-stand-in")):
        agent = ReactReflectAgent(question="read the history of MAIN", key="", cbm_tools=tools, tool_desc=get_tool_description(tools),
                                  max_steps=3, react_llm_model_id="granite-stand-in", reflect_llm_model_id="granite-stand-in",
                                  react_example="", num_reflect_iteration=1, handle_context_length_overflow=True,
                                  apply_loop_detection_check=True, log_structured_messages=True, early_stop=True, enable_agent_ask=True,
                                  debug=False)
        agent.run()
    assert ep.script == []
    return sent


@pytest.mark.usefixtures("engine_prompt")
@pytest.mark.parametrize("action_input", [
    "site_name=MAIN, sensors=a, b", "sensors=a,b, site_name=MAIN", 'sensors="a", "b", site_name=MAIN',
    "site_name=MAIN, sensors='a', 'b'", '{"site_name": "MAIN", "sensors": "a, b"}',
], ids=["key=value, comma and space", "key=value first, comma alone", "key=value, double quotes, not last",
        "key=value, single quotes, last", "JSON object with a comma text"])
def test_a_comma_text_that_a_model_writes_in_an_action_input_reaches_the_server_as_its_items(action_input):
    """ReActXen strips the double quotes at both ends of the whole Action Input (agents/react/utils.py), so a value in double
    quotes written last loses its closing quote before the port reads it; that case is outside this reader."""
    assert engine_sends(action_input) == [{"site_name": "MAIN", "sensors": ["a", "b"]}]


@pytest.mark.usefixtures("engine_prompt")
@pytest.mark.parametrize("action_input, sent", [
    ('{"site_name": "MAIN", "sensors": ["a", "b"]}', [{"site_name": "MAIN", "sensors": ["a", "b"]}]),
    ("site_name=MAIN, sensors=[a, b]", [{"site_name": "MAIN", "sensors": ["a", "b"]}]),
    ("sensors=[a, b], site_name=MAIN", [{"site_name": "MAIN", "sensors": ["a", "b"]}]),
], ids=["JSON object with a list", "bracket form", "bracket form first"])
def test_a_list_in_a_json_object_goes_as_before_and_the_bracket_form_reaches_the_server_as_its_items(action_input, sent):
    """IBM's reader builds a list from key=[...] and then stripped it (agents/react/agents.py, the call of a tool), which raised
    before any call; the list now goes as it is, so the bracket form reaches the port as the JSON object with a list does (the
    control, unchanged)."""
    assert engine_sends(action_input) == sent


def test_an_engine_build_here_starts_from_the_unrendered_template_and_leaves_it_as_found(monkeypatch):
    monkeypatch.setattr(ENGINE_PROMPT, "template", ENGINE_PROMPT.template + "\nas found")
    as_found = ENGINE_PROMPT.template
    with unrendered_engine_prompt():
        assert ENGINE_PROMPT.template == REACT_REFLECT_INSTRUCTION
        assert engine_sends("site_name=MAIN, sensors=a, b") == [{"site_name": "MAIN", "sensors": ["a", "b"]}]
        assert ENGINE_PROMPT.template != REACT_REFLECT_INSTRUCTION
    assert ENGINE_PROMPT.template == as_found
