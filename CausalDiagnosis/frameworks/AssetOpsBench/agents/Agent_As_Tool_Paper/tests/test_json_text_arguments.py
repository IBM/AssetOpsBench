"""Arguments written as JSON text in a field whose listed type is not text, read by the port's argument model as IBM's servers
read them. FastMCP replaces such a text by the JSON value it holds, unless that value is a text or a number, before it checks the
argument (pre_parse_json of mcp's func_metadata), so null leaves an optional field unset and ["a", "b"] is a list, where the
model of the port (react_tool_adapter.mcp_tool) refused both before any call. FastMCP's own reading of one synthetic signature
is the reference: the port refuses nothing the server takes; where the server takes the raw input, what the port sends reads at the
server as the raw input does; and where the server refuses a text in an array of text, the port sends that text's comma items
(test_comma_list_arguments.py), a reading that IBM's released server does not have."""
import itertools
import json
from typing import Optional

import pytest
from mcp.server.fastmcp.utilities.func_metadata import func_metadata
from pydantic import ValidationError

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import react_tool_adapter


def synthetic(items: list[str], more: Optional[list[str]] = None, count: Optional[int] = None, options: Optional[dict] = None) -> str:
    """A tool with a required list, an optional list, an optional integer and an optional object."""
    return "ok"


METADATA = func_metadata(synthetic)
SCHEMA = METADATA.arg_model.model_json_schema(by_alias=True)  # the input schema that FastMCP lists for the tool
REFUSED = "refused"


def server_reading(arguments):
    """The arguments the server's function receives, after the transport, pre_parse_json and the argument model, or REFUSED."""
    sent = json.loads(json.dumps(arguments))
    try:
        return METADATA.arg_model.model_validate(METADATA.pre_parse_json(sent)).model_dump_one_level()
    except ValidationError:
        return REFUSED


ARRAYS_OF_TEXT = ("items", "more")


def _quoted(text):
    return len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'"


def comma_reading(arguments):
    """The input as the port reads a text in an array of text, written plainly for the texts of this module: a JSON text that the
    server replaces by its value stays (the server reads it), a text in brackets stays (refused as before), and any other text is
    its comma items without spaces and outer quotes, or no value when no item holds text. Every other value stays."""
    read = dict(arguments)
    for field in ARRAYS_OF_TEXT:
        text = arguments.get(field)
        if not isinstance(text, str):
            continue
        try:
            if not isinstance(json.loads(text), (str, int, float)):
                continue
        except json.JSONDecodeError:
            pass
        core = text.strip()
        core = core[1:-1] if _quoted(core) else core
        if core.startswith("["):
            continue
        items = [item.strip()[1:-1] if _quoted(item.strip()) else item.strip() for item in core.split(",")]
        read[field] = items if any(items) else None
    return read


def port_sends(tool_input):
    """The arguments that the port's tool sends to the server for an Action Input the engine hands it, or REFUSED when its
    argument model refuses them before any call."""
    sent = []
    tool = react_tool_adapter.mcp_tool("synthetic", "", SCHEMA, lambda arguments: sent.append(arguments) or "ok")
    try:
        tool.run(tool_input)
    except ValueError:
        return REFUSED
    return sent[0]


# the texts a model writes in an Action Input and the values of a JSON object input, for every field
TEXTS = ["null", '["a", "b"]', '[1, 2]', "[]", '{"k": 1}', "{}", "5", "1.5", "true", '"x"', "a,b", "a", "", "[", "None"]
VALUES = [None, ["a", "b"], [], [1], {"k": 1}, {}, 5, 1.5, True, "x"]
LEFT_OUT = object()
FIELDS = ("items", "more", "count", "options")


def written(values):
    return {field: value for field, value in zip(FIELDS, values) if value is not LEFT_OUT}


def generated():
    """Every value of every field with the other fields at a value both read (the fields are checked one by one), and every
    combination of the forms null, a JSON list text, left out and a value."""
    taken = (["a"], LEFT_OUT, LEFT_OUT, LEFT_OUT)
    for index, value in itertools.product(range(len(FIELDS)), [LEFT_OUT, *TEXTS, *VALUES]):
        yield written(taken[:index] + (value,) + taken[index + 1:])
    yield from (written(values) for values in itertools.product(["null", '["a", "b"]', LEFT_OUT, ["a"]], repeat=len(FIELDS)))


@pytest.mark.parametrize("arguments, field, read", [
    ({"items": '["a", "b"]'}, "items", ["a", "b"]),
    ({"items": ["a"], "more": '["a", "b"]'}, "more", ["a", "b"]),
    ({"items": ["a"], "more": "null"}, "more", None),
    ({"items": ["a"], "count": "null"}, "count", None),
    ({"items": ["a"], "options": "null"}, "options", None),
], ids=["a required list", "an optional list", "an optional list left unset", "an optional integer left unset", "an optional object left unset"])
def test_json_text_in_a_field_that_is_not_text_reaches_the_server_as_the_server_reads_it(arguments, field, read):
    sent = port_sends(arguments)
    assert sent != REFUSED and sent[field] == read == server_reading(arguments)[field]


def test_the_port_refuses_nothing_the_server_takes_and_what_it_sends_reads_at_the_server_as_the_raw_input_or_its_comma_items():
    """The port's own model is coarser than the server's (a list of any items), so what the server refuses may pass the port and
    the server refuses it then; the server's reading of what the port sends is its reading of the raw input with the texts of an
    array of text read as their comma items (comma_reading), which is the raw input itself whenever the server takes it."""
    cases = list(generated())
    assert len({json.dumps(case, sort_keys=True) for case in cases}) > len(FIELDS) * len(TEXTS)
    for arguments in cases:
        sent, raw = port_sends(arguments), server_reading(arguments)
        assert (sent == REFUSED) <= (raw == REFUSED), arguments
        assert (REFUSED if sent == REFUSED else server_reading(sent)) == server_reading(comma_reading(arguments)), arguments


@pytest.mark.parametrize("text", TEXTS)
def test_a_plain_text_input_goes_to_the_first_field_and_reads_at_the_server_as_that_field_written_as_it_or_its_comma_items(text):
    """A plain text Action Input goes to the first field, the way the paper's one argument tools took it."""
    sent, raw = port_sends(text), server_reading({"items": text})
    assert (sent == REFUSED) <= (raw == REFUSED)
    assert (REFUSED if sent == REFUSED else server_reading(sent)) == server_reading(comma_reading({"items": text}))
