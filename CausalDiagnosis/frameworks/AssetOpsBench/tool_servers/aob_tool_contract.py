"""The tool contract of the AssetOpsBench rows.

aob_tool_contract.json holds one table per server keyed by tool name, since a lookup by name alone would confuse fmsr's
get_failure_modes with the rig's tool of that name. Every tool of AssetOpsBench's iot, fmsr and wo servers is either
listed, with its class, the engine action it becomes, the row that adds it, its parameters, its price and duration rules
with the configuration rule that gives their values, and whether the verifier scores it, or hidden with its reason. The
task tools of the rig's action server take their entries from the rig's contract. All six rows of the environment table
run on these servers, and the layers block names, for each row, the tools that carry the reads and
writes its layer adds. The engine of the rows publishes the table of its row in the asset profile, and a test compares
the table with what AssetOpsBench's servers advertise, so the declaration and the code cannot drift apart.
"""
import json
from functools import lru_cache
from pathlib import Path

from CausalDiagnosis.datasets.dataset_loader.profile_registry import get_profile
from CausalDiagnosis.environment.Causal_Diagnosis_Environment import layers
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.layers.layer_4_repair_rules import HISTORY_PREFIX
from CausalDiagnosis.environment.Causal_Diagnosis_Environment import tool_contract as contract
from CausalDiagnosis.utils import frameworks

CONTRACT_PATH = Path(__file__).resolve().parent / "aob_tool_contract.json"
CONTRACT_FORMAT = 1
AOB_SERVERS = ("iot", "fmsr", "wo")
TASK_SERVER = "task"
ROWS = layers.LADDER  # one row of the environment table per big layer
# the two levels a task entry declares: served on every row whose layers list the tool, or only on a row that lists the
# diagnostics server of the CausalDiagnosis MCP, where the declaration of an agent kind may withhold task tools from its runs (withheld_tools)
EVERY_ROW, WITH_MCP = "every_row", "with_mcp"
LEVELS = (EVERY_ROW, WITH_MCP)
# the name under which these rows serve the actions of this project's action server, and the actions their own tools carry to the engine
# (the declaration of the framework holds both after the move)
ACTION_SERVER_NAME = TASK_SERVER
ENTRY_KEYS = ("row", "class", "action", "parameters", "duration", "price", "scored", "hidden", "added_parameters", "level")  # the keys of a tool entry
COVERS = {"read_sensors": ("iot.history", "iot.latest_reading"), "get_failure_modes": ("fmsr.get_failure_modes",),
          "create_work_order": ("wo.generate_work_order",), "get_fix_history": ("wo.list_workorders",)}


@lru_cache(maxsize=1)
def load_contract():
    """The contract with the entries of the task tools filled in from the rig's contract, whose rules they keep."""
    data = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    if data.get("format") != CONTRACT_FORMAT or tuple(data.get("rows", ())) != ROWS or tuple(data.get("layers", ())) != ROWS:
        raise ValueError(f"unknown tool contract format in {CONTRACT_PATH}")
    problems = row_problems(data)
    if problems:
        raise ValueError(f"the rows of {CONTRACT_PATH.name} do not fit: " + "; ".join(problems))
    rig = contract.tools_of(contract.ACTION_SERVER)
    for name, entry in data["tools"][TASK_SERVER].items():
        source = rig[name]
        # the layer adds the level of its own profile answer (mcp_servers/utils/profile_levels.py) to the rig's parameters
        entry.update({"class": source["class"], "action": name, "parameters": _with_added(source["parameters"], entry),
                      "duration": {"rule": source["duration"]["rule"], "value_of": name},
                      "price": {"rule": source["price"]["rule"], "value_of": name}, "scored": source["scored"]})
    return data


def _with_added(parameters, entry):
    """The parameters of a rig tool with the added parameters of the task entry that takes it over, which win on a shared name."""
    return {**parameters, **entry.get("added_parameters", {})}


def row_problems(data):
    """The reasons why the block roles or the row keys of a tool of the file do not fit, by name: a server of the block outside the
    servers of the rows, a role outside the roles of the rig's contract, every reason of contract.row_problems for an entry, whose
    role its server's role gives where the entry states none, a task entry that states no level or a level outside LEVELS, and an
    entry of another server that states a level."""
    roles = data.get("roles") or {}
    problems = [f"the block roles names {server}, which is no server of these rows" for server in roles if server not in (*AOB_SERVERS, TASK_SERVER)]
    problems += [f"the block roles gives {server} the role {role!r}, which is none of {', '.join(contract.ROLES)}"
                 for server, role in roles.items() if role not in contract.ROLES]
    for server, tools in data["tools"].items():
        for name, entry in tools.items():
            if "hidden" not in entry:
                problems += contract.row_problems(f"{server}.{name}", entry, ENTRY_KEYS, role_needed=False)
            if server == TASK_SERVER and entry.get("level") not in LEVELS:
                problems.append(f"{server}.{name} states the level {entry.get('level')!r}, which is none of {', '.join(LEVELS)}")
            if server != TASK_SERVER and "level" in entry:
                problems.append(f"{server}.{name} states a level, which only an entry of the task server states")
    return problems


def roles():
    """{server: role}, the block roles of the file: the role of every tool that a server of these rows lists."""
    return dict(load_contract().get("roles") or {})


def entries(server):
    """{tool name: entry} of the tools a server lists on some row, in the order of the file."""
    return {name: entry for name, entry in load_contract()["tools"][server].items() if "hidden" not in entry}


def hidden(server):
    """{tool name: reason} of the tools of an AssetOpsBench server that no row lists."""
    return {name: entry["hidden"] for name, entry in load_contract()["tools"][server].items() if "hidden" in entry}


def tools_of(server, row=ROWS[-1]):
    """The names a server lists on a row: the tools of that row and of the rows before it, in the order of the file."""
    last = ROWS.index(row)
    return tuple(name for name, entry in entries(server).items() if ROWS.index(entry["row"]) <= last)


def tools_for(server, config):
    """The names a server lists for a configuration: the tools of the base and those of every big layer whose tools
    CausalDiagnosis.environment.Causal_Diagnosis_Environment.layers.lists_tools lists, in the order of the file, which on every ladder preset are the tools of
    its row. On a configuration without the diagnostics server the task server lists, of those, the entries whose level is
    EVERY_ROW, and on a configuration with it every one of them but those that the declaration of the agent kind of the run
    withholds (withheld_tools of its entry, agent_design of the configuration), none for a configuration that names no agent kind."""
    listed = {name: entry for name, entry in entries(server).items() if layers.lists_tools(entry["row"], config)}
    if server == TASK_SERVER and not config.diagnostics_server:
        return tuple(name for name, entry in listed.items() if entry["level"] == EVERY_ROW)
    if server == TASK_SERVER:
        withheld = frameworks.agents().get(config.agent_design, {}).get("withheld_tools", ())
        return tuple(name for name in listed if name not in withheld)
    return tuple(listed)


def child_asset(asset_id, component):
    """The registry asset of a component, on which a work order names it, as the producer writes the registry:
    hyd_1_cooler for the cooler of hyd_1."""
    return f"{asset_id}_{component}"


ORDER_WORK_TYPE = "CM"  # the corrective work type that the briefing of the rows asks of a work order
WORK_TYPE_MODES = {ORDER_WORK_TYPE: "standard", "EM": "emergency"}  # wo's work types that are the engine's order modes
HISTORY_WONUM_PREFIX = "hist-"


def history_wonum(order_id):
    """The wonum of a past order of the fix history in the work order database, hist-1 for the engine's hist/1, since the
    wonum is part of the document id, where a slash would split the path of a CouchDB request."""
    return HISTORY_WONUM_PREFIX + order_id.removeprefix(HISTORY_PREFIX)


def history_order_id(wonum):
    """The engine's identifier of the past order with this wonum, or None for any other wonum."""
    number = wonum.removeprefix(HISTORY_WONUM_PREFIX)
    return HISTORY_PREFIX + number if wonum.startswith(HISTORY_WONUM_PREFIX) and number.isdigit() else None


def action_class(kind):
    """The class of an engine action the layer adds to the rig's actions."""
    return load_contract()["actions"][kind]["class"]


def row_of(config):
    """The row of the environment table a configuration plays on these servers, the rule of the big layers
    (CausalDiagnosis.environment.Causal_Diagnosis_Environment.layers.row_of)."""
    return layers.row_of(config)


def public_table(config):
    """The tool table of the asset profile on the configuration's row: the row of every tool an agent can call, with its
    price and declared duration under this configuration, zero where the tool is free or takes no time,
    and the rows of the diagnostics server when the configuration lists it, as the rig's profile has them."""
    rows = [_public_row(server, name, entries(server)[name], config) for server in (*AOB_SERVERS, TASK_SERVER)
            for name in tools_for(server, config)]
    if config.diagnostics_server:
        rows += [{**r, "price_value": config.tool_price(r["name"]), "duration_value": config.tool_duration(r["name"])}
                 for r in contract.public_table([contract.DIAGNOSTICS_SERVER])]
    return rows


def clock_durations(table):
    """The declared cycles per unit of every tool of the row's AssetOpsBench and task servers, as the clock block of the
    asset profile states them, from the public table of the configuration (public_table)."""
    return {r["name"]: r["duration_value"] for r in table if r["server"] != contract.DIAGNOSTICS_SERVER}


def _public_row(server, name, entry, config):
    """The row of one tool for a configuration: a task tool takes its parameters from the rig's contract of the configured
    asset, one condition level per component in submit_diagnosis, and every rule names the asset by its short noun."""
    parameters = (_with_added(contract.tools_of(contract.ACTION_SERVER, config.asset_id)[name]["parameters"], entry)
                  if server == TASK_SERVER else entry["parameters"])
    old, new = load_contract()["asset_words"]["short_noun"], get_profile(config.asset_id).text["short_noun"]
    return {"name": name, "server": server, "class": entry["class"], "parameters": dict(parameters),
            "duration": contract.reword(entry["duration"]["rule"], old, new), "price": contract.reword(entry["price"]["rule"], old, new),
            "scored": entry["scored"], "price_value": _value(config.tool_price, entry["price"]),
            "duration_value": _value(config.tool_duration, entry["duration"])}


def _value(rule, part):
    """The value of a price or duration under the configuration: the rule of the rig tool the entry names, else zero."""
    return rule(part["value_of"]) if "value_of" in part else 0
