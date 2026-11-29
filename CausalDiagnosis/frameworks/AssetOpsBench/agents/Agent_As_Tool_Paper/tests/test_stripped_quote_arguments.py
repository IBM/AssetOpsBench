"""A value in double quotes at an end of an Action Input, read by the port's argument model (react_tool_adapter.mcp_tool) as the
model wrote it. ReActXen strips the double quotes at both ends of the whole Action Input (agents/react/utils.py, its readers of
an action), so a value in double quotes written last reached the port without its closing quote, as site_name="MAIN" gave "MAIN,
and a plain input in double quotes without both of its ends. A text field or an array of text now loses that orphan quote: a
text that opens with a double quote and holds no other, the last comma item of the value written last that opens with its only
double quote, and the first comma item of a plain input that closes with its only one. The rule reads a text by its shape, in the
key=value pairs and a JSON object alike, so a lone leading quote that a model wrote goes too, while the items of a JSON array, a
field of any other type, a quote whose partner stands in the text and the supervisor's request to a sub-agent read as before.
FastMCP's own schema of two synthetic signatures is the input."""
import itertools
import json
from typing import Optional

import pytest
from mcp.server.fastmcp.utilities.func_metadata import func_metadata

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import agent_builders, in_context_examples, react_tool_adapter, sub_agent_registry
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests import engine_forms
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import REVIEW_OK, ScriptedEndpoint, finish, step
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.test_comma_list_arguments import unrendered_engine_prompt
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.text_completion_route import CompletionRoute, activated
from CausalDiagnosis.frameworks.AssetOpsBench.agents.ReActXen.agents.react.agents import ReactReflectAgent
from CausalDiagnosis.frameworks.AssetOpsBench.agents.ReActXen.agents.react.utils import extract_action_and_input
from CausalDiagnosis.frameworks.AssetOpsBench.agents.ReActXen.utils.tool_description import get_tool_description


def probe(site_name: str, asset_id: Optional[str] = None, evidence_ids: Optional[str] = None, sensors: Optional[list[str]] = None) -> str:
    """A tool with a required text first, an optional text, an optional text of comma items and an optional array of text."""
    return "ok"


def listing(sensors: list[str], site_name: Optional[str] = None) -> str:
    """A tool whose first field is a required array of text, the field that a plain input reaches."""
    return "ok"


SCHEMAS = {name: func_metadata(fn).arg_model.model_json_schema(by_alias=True) for name, fn in (("probe", probe), ("listing", listing))}
ACTION_STOP = ["\nObservation", "\nThought", "\nQuestion"]


@pytest.fixture
def engine_prompt():
    with unrendered_engine_prompt():
        yield


def run_as_the_engine_calls(tool, action_input):
    """Run a tool on what ReActXen hands it for an Action Input that a model wrote: its reader of an action strips the input, the
    engine's cut then gives the key=value pairs, a JSON object or the plain input (engine_forms)."""
    argument = extract_action_and_input(f"Action: probe\nAction Input: {action_input}", ACTION_STOP)["action_input"]
    return tool.run(engine_forms.engine_split(argument))


def port_sends(tool_name, action_input):
    """The arguments that the port's tool sends to the server for an Action Input that a model wrote, or the refusal of its
    argument model."""
    sent = []
    tool = react_tool_adapter.mcp_tool(tool_name, "", SCHEMAS[tool_name], lambda arguments: sent.append(arguments) or "ok")
    try:
        run_as_the_engine_calls(tool, action_input)
    except ValueError as refusal:
        return f"refused: {refusal}"
    return sent[0]


def engine_sends(tool_name, action_input):
    """The arguments that reach the server when the engine plays one step of a model that writes action_input: Finish and the
    reviewer's answer follow, with the keywords of the port's sub-agents (agent_builders)."""
    sent = []
    tools = [react_tool_adapter.mcp_tool(tool_name, "Return the telemetry of a site.", SCHEMAS[tool_name],
                                         lambda arguments: sent.append(arguments) or '{"observations": []}')]
    script = [*step("I need the telemetry.", tool_name, action_input), *finish("The telemetry is read"), REVIEW_OK]
    with ScriptedEndpoint(script) as ep, activated(CompletionRoute(ep.base_url, "local", "granite-stand-in")):
        ReactReflectAgent(question="read the telemetry of MAIN", key="", cbm_tools=tools, tool_desc=get_tool_description(tools),
                          max_steps=3, react_llm_model_id="granite-stand-in", reflect_llm_model_id="granite-stand-in",
                          react_example="", num_reflect_iteration=1, handle_context_length_overflow=True,
                          apply_loop_detection_check=True, log_structured_messages=True, early_stop=True, enable_agent_ask=True,
                          debug=False).run()
    assert ep.script == []
    return sent


@pytest.mark.usefixtures("engine_prompt")
@pytest.mark.parametrize("tool_name, action_input, field, meant", [
    ("probe", 'asset_id=x, site_name="MAIN"', "site_name", "MAIN"),
    ("probe", 'site_name="MAIN"', "site_name", "MAIN"),
    ("probe", 'site_name=MAIN, evidence_ids="obs/1/a", "obs/2/b"', "evidence_ids", "obs/1/a, obs/2/b"),
    ("probe", 'site_name=MAIN, sensors="a", "b"', "sensors", ["a", "b"]),
    ("listing", '"a", "b"', "sensors", ["a", "b"]),
], ids=["text last", "text the only key", "text comma items last", "array of text last", "plain input in quotes, array first"])
def test_a_value_in_double_quotes_at_an_end_of_the_action_input_reaches_the_server_as_meant(tool_name, action_input, field, meant):
    assert [arguments[field] for arguments in engine_sends(tool_name, action_input)] == [meant]


@pytest.mark.usefixtures("engine_prompt")
@pytest.mark.parametrize("action_input, field, sent", [
    (json.dumps({"site_name": "MAIN", "evidence_ids": 'a, "b'}), "evidence_ids", "a, b"),
    (json.dumps({"asset_id": "x", "site_name": '"MAIN'}), "site_name", "MAIN"),
    (json.dumps({"site_name": "MAIN", "sensors": ["a", '"b']}), "sensors", ["a", '"b']),
], ids=["a quote that opens the last item of the last value", "a quote that opens the whole last value",
        "a quote that opens an item of an array"])
def test_a_json_object_reads_a_lone_quote_of_a_text_by_its_shape_and_keeps_that_of_an_array_item(action_input, field, sent):
    """The engine strips nothing from a JSON object, whose text ends in a brace, and hands it on as a dict, as it hands the
    key=value pairs, so a text that a model wrote there with a lone leading quote reads as one whose partner the engine
    stripped, the limit of a rule that reads a text by its shape. The items of an array, which the strip never reaches, keep
    their quotes."""
    assert [arguments[field] for arguments in engine_sends("probe", action_input)] == [sent]


NAMES = ("MAIN", "obs/1/a", "the pump")
QUOTES = ("", '"', "'")


def ending_in_a_double_quoted_item():
    """Every comma text of one to three names, each bare or in either quote and the last in double quotes, with its names."""
    for count in (1, 2, 3):
        for names in itertools.product(NAMES, repeat=count):
            for quotes in itertools.product(QUOTES, repeat=count - 1):
                items = [f"{quote}{name}{quote}" for quote, name in zip((*quotes, '"'), names)]
                yield ", ".join(items), list(names)


# (tool, field, the other key and its value); the field of each tool listed first is the one a plain input reaches
FIELDS = [("probe", "site_name", "asset_id", "x"), ("probe", "evidence_ids", "site_name", "MAIN"), ("probe", "sensors", "site_name", "MAIN"),
          ("listing", "sensors", "site_name", "MAIN")]


def is_array(prop):
    return prop.get("type") == "array" or any(alternative.get("type") == "array" for alternative in prop.get("anyOf", []))


@pytest.mark.parametrize("tool_name, field, other, value", FIELDS, ids=[f"{t} {f}" for t, f, *_ in FIELDS])
def test_a_value_that_ends_in_a_double_quoted_item_reads_alike_written_last_before_another_key_in_json_or_plain(tool_name, field, other, value):
    """The relation of the forms: the value written last, which the engine strips, reaches the server as the same value written
    before another key and in a JSON object, which the engine hands on whole, and as its names, a text as the names one comma and
    one space apart and an array as their list. On the field that a plain input reaches, the plain input, which loses both ends,
    reads the same."""
    properties = SCHEMAS[tool_name]["properties"]
    first = next(iter(properties))
    checked = 0
    for text, names in ending_in_a_double_quoted_item():
        meant = names if is_array(properties[field]) else ", ".join(names)
        written_last = port_sends(tool_name, f"{other}={value}, {field}={text}")
        before_another = port_sends(tool_name, f"{field}={text}, {other}={value}")
        in_json = port_sends(tool_name, json.dumps({other: value, field: text}))
        assert written_last == before_another == in_json, text
        assert written_last[field] == meant, text
        if field == first:
            assert port_sends(tool_name, text)[field] == meant, text
        checked += 1
    assert checked == len(NAMES) + len(NAMES) ** 2 * len(QUOTES) + len(NAMES) ** 3 * len(QUOTES) ** 2


@pytest.mark.parametrize("action_input, field, sent", [
    ('{"site_name": "MAIN", "evidence_ids": "\\"a, \\""}', "evidence_ids", "a, "),
    ('evidence_ids="obs/1/a", "obs/2/b, site_name=MAIN', "evidence_ids", 'obs/1/a, "obs/2/b'),
    ('site_name=MAIN, evidence_ids=the 2" pipe, b', "evidence_ids", 'the 2" pipe, b'),
    ('site_name=MAIN, evidence_ids=the 2" pipe, "seal" worn', "evidence_ids", 'the 2" pipe, "seal" worn'),
    ('site_name=MAIN, evidence_ids="a, b", "c"', "evidence_ids", '"a, b", c'),
], ids=["a quote with its partner in the text", "an unmatched quote not at an end of the input", "a quote inside a text",
        "a quote that opens an item with another in it", "a quote that opens an earlier item of the value written last"])
def test_a_quote_that_the_engine_did_not_strip_from_its_partner_reads_as_before(action_input, field, sent):
    """The item rule acts only on the last item of the value written last, only on a value that does not end in a double quote
    and only on an item that holds no other, so a text in quotes that ends in a comma in a JSON object, a quote that a model left
    open before another key, a quote that stands inside a text, an item that holds a second quote and a quote that opens an
    earlier item of the value written last keep the reading of the port's other rules."""
    assert port_sends("probe", action_input)[field] == sent


def test_a_lone_quote_in_an_earlier_item_leaves_the_last_item_to_lose_the_quote_whose_partner_the_engine_stripped():
    """A double quote that stands alone in an earlier item, as an inch mark, is no partner of the quote that opens the last item,
    so the value reads alike written last and before another key."""
    written_last = port_sends("probe", 'site_name=MAIN, evidence_ids=the 2" pipe, "seal"')
    assert written_last == port_sends("probe", 'evidence_ids=the 2" pipe, "seal", site_name=MAIN')
    assert written_last["evidence_ids"] == 'the 2" pipe, seal'


def test_a_value_in_two_layers_of_double_quotes_written_last_keeps_its_two_opening_quotes():
    """Only a lone opening quote goes, so a value in two layers of double quotes written last, whose two closing quotes the engine
    strips, reaches the server with its two opening ones, as through IBM's release, while before another key it loses both
    layers."""
    assert port_sends("probe", 'asset_id=hyd_1, site_name=""MAIN""')["site_name"] == '""MAIN'
    assert port_sends("probe", 'site_name=""MAIN"", asset_id=hyd_1')["site_name"] == "MAIN"


def test_a_field_of_another_type_keeps_its_reading_of_a_quote():
    """Only a text and an array of text lose an orphan quote: a number in quotes is refused written last, as before another key."""
    schema = {"properties": {"site_name": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["site_name"]}
    tool = react_tool_adapter.mcp_tool("history", "", schema, lambda arguments: "ok")
    for written in ('site_name=MAIN, limit="3"', 'limit="3", site_name=MAIN'):
        with pytest.raises(ValueError, match="limit"):
            run_as_the_engine_calls(tool, written)


class RecordingRuntime:
    """The runtime of a supervisor whose sub-agents record the request they receive (agent_builders.supervisor_tools)."""

    def __init__(self):
        self.requests = []

    def tools_of(self, spec):
        return []

    def run_sub_agent(self, spec, request, parent_agent, parent_model_id):
        self.requests.append(request)
        return {"answer": "ok"}


# the request of IBM's example of the IoTAgent, which ends in a phrase in double quotes
IBM_REQUEST = next(line for line in in_context_examples.PAPER_SUPERVISOR["IoTAgent"].splitlines()
                   if line.startswith("Action Input 1: request="))[len("Action Input 1: "):]


@pytest.mark.parametrize("action_input, received", [
    ('request="list the assets"', '"list the assets'),
    (IBM_REQUEST, IBM_REQUEST[len("request="):].rstrip('"')),
], ids=["a request in double quotes", "IBM's example of a request that ends in a quoted phrase"])
def test_a_sub_agent_receives_the_request_written_last_as_through_ibms_release(action_input, received):
    """Only the tools of the MCP servers lose an orphan quote, so the supervisor's request to a sub-agent, written last, reaches
    it without the closing quote that the engine stripped, as through IBM's release."""
    runtime = RecordingRuntime()
    [tool] = agent_builders.supervisor_tools([sub_agent_registry.SubAgentSpec("IoTAgent", "", "")], runtime)
    run_as_the_engine_calls(tool, action_input)
    assert runtime.requests == [received]
