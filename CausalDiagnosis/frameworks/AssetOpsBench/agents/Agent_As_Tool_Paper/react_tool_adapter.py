from __future__ import annotations
import json
import re
from typing import Annotated, Any, Callable, Optional
from langchain_core.tools import StructuredTool
from pydantic import BeforeValidator, ConfigDict, Field, ValidationError, create_model


# ----- the MCP tools of a sub-agent -----
TYPES = {"string": str, "integer": int, "number": float, "boolean": bool, "array": list, "object": dict}
# ReActXen reads an action named Finish, in any case, as the end of the agent's own task (agents.py step, the Finish branch),
# so the rig's task tool finish could never be called under its name, and the agent sees it under this one
RESERVED = {"finish": "end_episode"}
# the words the engine reads as its own inside an action, in any case (agents/react/utils.py, the readers of an action), so
# that a malformed action which holds one of them ends the agent's task or asks itself instead of calling the tool
ENGINE_WORDS = ("finish", "final answer", "self-ask", "agent-ask")


def agent_name(tool):
    """The name under which an agent sees an MCP tool. A name that would hold a word of ENGINE_WORDS is refused, so a tool
    that needs another name cannot be listed without its entry in RESERVED."""
    shown = RESERVED.get(tool.lower(), tool)
    held = [word for word in ENGINE_WORDS if word in shown.lower()]
    if held:
        raise ValueError(f"the tool {tool} would be shown to an agent as {shown}, which holds {held[0]!r}, a word that the engine "
                         "reads as its own inside an action: give the tool another shown name in RESERVED")
    return shown


# ----- the answers as the engine shows them -----
_SPACE = re.compile(r"\s*")


def one_line(text):
    """An answer as one line, the form in which every answer of a tool of the port reaches a ReActXen agent: each JSON value of
    the answer, the receipt line of the metering layer included, in JSON without indentation and one space apart, and any
    other answer with its line breaks replaced by spaces. The engine shortens a scratchpad that outgrows its limit only by the
    lines that open with Observation (agents/react/utils.py, truncate_scratchpad), so an answer over many lines cannot be
    shortened, and the truncation raises once it has cut every such line."""
    decoder, values, body = json.JSONDecoder(), [], text.strip()
    at = 0
    try:
        while at < len(body):
            value, end = decoder.raw_decode(body, at)
            values.append(value)
            at = _SPACE.match(body, end).end()
    except ValueError:
        return " ".join(text.splitlines())
    return " ".join(json.dumps(value, ensure_ascii=False) for value in values)


# ----- the engine's forms of an argument -----
def _as_the_server_reads(value):
    """An argument whose listed type is not text, read as IBM's servers read it before they check it: FastMCP replaces a text
    that is JSON by the value it holds, unless that value is a text or a number (pre_parse_json of mcp's func_metadata, for every
    argument whose type is not text), so that a list, an object or no value that the engine's key=value form passes as text, as
    in options={"k": 1} or limit=null, reaches the model as the server reads it. Any other value passes unchanged, and the
    model refuses it as the server would."""
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
        if not isinstance(parsed, (str, int, float)):
            return parsed
    return value


def _no_value(value):
    """Whether a value is one of the engine's forms for no value: None, a list with no item that holds text, or nothing but a
    pair of quotes."""
    if isinstance(value, list):
        return all(_no_value(item) or (isinstance(item, str) and not item.strip()) for item in value)
    return value is None or (isinstance(value, str) and value.strip() in ('""', "''"))


def _paired(text):
    return len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'"


def _peeled(text):
    """A text without its outer quotes, peeled layer by layer, its spaces kept. The layers are the pairs of the same quote, of
    either kind, that wrap the text one inside the other, and as many go as leave none of their quotes in what is left, so
    ""CM"" gives CM, while a pair whose quote also stands inside the text in another way stays, as in "pump" is "bad"."""
    core = text.strip()
    layers = [core]
    while _paired(layers[-1]):
        layers.append(layers[-1][1:-1])
    # the deepest layer first: in ""CM"" one layer off leaves the quote of the second, two leave none
    for depth in range(len(layers) - 1, 0, -1):
        if not any(layer[0] in layers[depth] for layer in layers[:depth]):
            return text.replace(core, layers[depth], 1)
    return text


def _unquoted(value):
    """A text without its outer quotes. A model writes a value in quotes in the engine's key=value form, as in work_type="CM",
    and the engine keeps them before another key (agents/react/agents.py, the call of a tool), so the server would read the
    quotes as part of the value. Written last, the value has lost the quotes that close it to the engine's strip of the two
    ends of the whole Action Input (agents/react/utils.py), and an opening quote that this leaves without its partner goes
    before this reading where the rule of _orphan_quotes_off takes it (_PortTool). The text is peeled layer by layer (_peeled),
    and then each comma item of what is left by the same rule, so that evidence_ids="obs/1/a", "obs/2/b", whose outer quotes
    belong to different items, gives obs/1/a, obs/2/b. A value that loses no quote passes unchanged."""
    if isinstance(value, str):
        text = value.strip()
        peeled = ",".join(_peeled(item) for item in _peeled(text).split(","))
        return peeled if peeled != text else value
    return value


def _joined(items):
    return ",".join(_unquoted(str(item).strip()) for item in items)


def _text_from_engine(value):
    """A required text argument: the engine's forms for no value are the empty text, a list is its items joined by commas,
    and the text and every item lose their outer quotes (_unquoted). Any other value passes unchanged."""
    if _no_value(value):
        return ""
    if isinstance(value, list):
        return _joined(value)
    return _unquoted(value)


def _optional_text_from_engine(value):
    """An optional text argument: the engine's forms for no value are no value, so that the server's default holds, a list
    is its items joined by commas, and the text and every item lose their outer quotes (_unquoted). Any other value passes
    unchanged."""
    if _no_value(value):
        return None
    if isinstance(value, list):
        return _joined(value)
    return _unquoted(value)


def _list_from_engine(value):
    """An array argument whose items are text or not listed: a JSON text that the server replaces by its value is that value
    (_as_the_server_reads), and any other text is its comma items. The quotes that wrap the whole text go first, and then each
    item loses the spaces around it and then its own outer quotes as _unquoted reads them, so that a, b and "a", "b" give the
    list of a and b, an item quoted among others keeps the spaces inside its quotes as a JSON list does (" a ", "b" gives
    ' a ' and b), quotes around the whole text go with the spaces inside them (" a " gives a), and a single name gives a list
    of one. The engine's forms for no value, a text of spaces alone among them, give no value, which the port refuses for a
    required field and the server takes for an optional field that admits null and refuses for any other. A text in brackets
    that is not JSON goes as written and is refused, as IBM's reader of an Action Input breaks the bracket form before any
    call. Any other value passes unchanged."""
    value = _as_the_server_reads(value)
    if not isinstance(value, str) or _peeled(value.strip()).startswith("["):
        return value
    items = [_peeled(item.strip()) for item in _peeled(value.strip()).split(",")]
    return None if _no_value(items) else items


def _opens_alone(text):
    core = text.strip()
    return core[:1] == '"' and '"' not in core[1:]


def _closes_alone(text):
    core = text.strip()
    return core[-1:] == '"' and '"' not in core[:-1]


def _quote_off(text, end):
    core = text.strip()
    return text.replace(core, core[1:] if end == "open" else core[:-1], 1)


def _orphan_quotes_off(text, last=False, plain=False):
    """A text without the double quote whose partner ReActXen stripped: the engine strips the double quotes at both ends of the
    whole Action Input (agents/react/utils.py, its readers of an action), so a value in double quotes written last reaches the
    port without its closing quote, as site_name="MAIN" gives "MAIN, and a plain input without both ends, as "a", "b" gives
    a", "b. A text that opens with a double quote and holds no other loses it, in any position. The value written last, and a
    plain input, also lose the quote that opens their last comma item and is its only one, unless that quote is the whole item
    and so ends the text, where it may close a quote that opens the text, as in "a, " of a JSON object, so a last item of spaces
    in double quotes, which the strip leaves as that quote alone, keeps it. A plain input loses the quote that closes its first
    comma item and is its only one. Every other quote stays, as one whose partner stands in its item."""
    items = text.split(",")
    if plain and _closes_alone(items[0]):
        items[0] = _quote_off(items[0], "close")
    text = ",".join(items)
    if _opens_alone(text):
        return _quote_off(text, "open")
    if (last or plain) and text.strip()[-1:] != '"' and _opens_alone(items[-1]):
        items[-1] = _quote_off(items[-1], "open")
    return ",".join(items)


def _listed(prop):
    """The listed schema of a field without its null alternative: the one other type of an anyOf, or the schema itself."""
    kinds = [p for p in prop.get("anyOf", []) if p.get("type") != "null"]
    return kinds[0] if len(kinds) == 1 else prop


def _kind(prop):
    if isinstance(prop.get("type"), str):
        return TYPES.get(prop["type"], Any)
    kinds = [p.get("type") for p in prop.get("anyOf", []) if p.get("type") != "null"]
    return TYPES.get(kinds[0], Any) if len(kinds) == 1 else Any


def _reads_comma_text(prop):
    """Whether a field is an array whose items are listed as text or not listed (no item schema, an empty one or true), the
    fields that _list_from_engine reads. Any other item schema (another type, a reference, alternatives, the prefixItems of a
    tuple) keeps the server's reading."""
    listed = _listed(prop)
    items = listed.get("items", {})
    return (_kind(prop) is list and "prefixItems" not in listed
            and (items is True or items == {} or isinstance(items, dict) and items.get("type") == "string"))


def _field(prop, required):
    kind = _kind(prop)
    description = prop.get("description", "")
    # the reading of the engine's forms follows the type of the listed schema, for any tool of any server: a text reads the
    # engine's forms of a text, an array of text reads a comma text as its items, and a field of any other one listed type
    # reads a JSON text as the server does (an open field, Any, refuses no value and goes as written)
    reader = _list_from_engine if _reads_comma_text(prop) else _as_the_server_reads
    if required:
        if kind is str:
            kind = Annotated[str, BeforeValidator(_text_from_engine)]
        elif kind is not Any:
            kind = Annotated[kind, BeforeValidator(reader)]
        return kind, Field(..., description=description)
    if kind is str:
        return Annotated[Optional[str], BeforeValidator(_optional_text_from_engine)], Field(default=prop.get("default"), description=description)
    if kind is not Any:
        return Annotated[Optional[kind], BeforeValidator(reader)], Field(default=prop.get("default"), description=description)
    return Optional[kind], Field(default=prop.get("default"), description=description)


def _failure_on_one_line(failure):
    """The exception of a failed call with its text on one line (one_line), since the engine writes that text into the
    scratchpad as the observation of the call (agents/react/agents.py, the call of a tool), as it writes an answer. The
    exception keeps its type, which the engine also reads, and one whose text is already one line is left as raised. A class
    that writes its text from fields of its own rather than from its arguments, pydantic's ValidationError for one, gives a
    ValueError, as a refusal of the argument model does (_PortTool)."""
    text = str(failure)
    line = one_line(text)
    if line == text:
        return failure
    raised, failure.args = failure.args, (line,)
    if str(failure) == line:
        return failure
    failure.args = raised
    return ValueError(line)


class OneLineRefusal:
    """A LangChain tool whose refusal of its arguments reaches the agent on one line, as its answers do, since the engine
    writes the text of the refusal into the scratchpad as the observation of the call. The port's MCP tools (_PortTool) and
    the supervisor's sub-agent tools (agent_builders.SubAgentTool) are such tools."""

    def _parse_input(self, tool_input, tool_call_id):
        try:
            return super()._parse_input(tool_input, tool_call_id)
        except ValidationError as refusal:
            raise ValueError(one_line(str(refusal))) from None


class _PortTool(OneLineRefusal, StructuredTool):
    """The LangChain tool over one MCP tool (mcp_tool). Its text fields and arrays of text, texts, lose the orphan quotes of what
    the engine hands them before the argument model reads it (_orphan_quotes_off): each such text of the key=value pairs or of a
    JSON object, which the engine hands alike as a dict, with the value of the last key read as the value written last, and a
    plain input that reaches such a first field. The rule reads a text by its shape, so a double quote that a model wrote alone
    at the start of a text goes as one whose partner the engine stripped, and the items of an array, which the engine's strip
    never reaches, keep their quotes."""

    texts: frozenset = frozenset()

    def _parse_input(self, tool_input, tool_call_id):
        if isinstance(tool_input, str):
            if next(iter(self.args_schema.model_fields), None) in self.texts:
                tool_input = _orphan_quotes_off(tool_input, plain=True)
        elif isinstance(tool_input, dict) and tool_input:
            last = next(reversed(tool_input))
            tool_input = {key: _orphan_quotes_off(value, last=key == last) if key in self.texts and isinstance(value, str) else value
                          for key, value in tool_input.items()}
        return super()._parse_input(tool_input, tool_call_id)


def mcp_tool(name, description, schema, call: Callable[[dict], str]):
    """A LangChain tool over one MCP tool: its name and description, and an argument model with the names and types of
    the tool's input schema, so that ReActXen lists it as name[arguments] and checks the arguments as it checked the paper's
    tools before the call. The answer, and the text of an exception that the call raises, reach the agent on one line
    (one_line, _failure_on_one_line)."""
    required = set(schema.get("required", []))
    properties = schema.get("properties") or {}
    fields = {key: _field(prop, key in required) for key, prop in properties.items()}
    model = create_model(f"{name}_inputs", __config__=ConfigDict(protected_namespaces=()), **fields)
    first = next(iter(fields), None)
    texts = frozenset(key for key, prop in properties.items() if _kind(prop) is str or _reads_comma_text(prop))

    def run(*text, **arguments):
        # a plain string input goes to the first field, the way the paper's one argument tools took it. LangChain validates it
        # there but hands on the raw text, so a text field reads it here as its argument model reads it, and so does an array of
        # text, for a text that the server's rule leaves as text (a JSON text that the rule replaces goes as written, and the
        # server reads it as the model does)
        try:
            if text:
                value = text[0]
                if first is not None and (_kind(properties[first]) is str
                                          or _reads_comma_text(properties[first]) and isinstance(_as_the_server_reads(value), str)):
                    value = getattr(model.model_validate({first: value}), first)
                arguments = {first: value} if fields else {}
            return one_line(call(arguments))
        except Exception as failure:
            raise _failure_on_one_line(failure)

    return _PortTool(name=agent_name(name), description=description or "", args_schema=model, func=run, texts=texts)
