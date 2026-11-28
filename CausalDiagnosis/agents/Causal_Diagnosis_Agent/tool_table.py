"""The table of an episode of the CausalDiagnosis agent (CausalDiagnosis/docs/general-agent-plan.md, sections The declaration and The
plan): the rows that the tool contracts state, joined with the listing of the episode by agents/utils/declaration.py Declaration.table.
The agent's package reads no contract itself: the driver hands the engine's contract of the run's asset to the surface
(agent_runs.causal_surface), the surface builds the declaration of its run from it (Surface.declaration), and the surface of the rows of
AssetOpsBench's servers states its rows beside its binding (AobSurface.declaration), so the package imports nothing of the environment
and of a framework. The schema of a plan reply is generated from this table alone (plan/reply_schema.plan_schema_of), and a step of a
plan names one of its tools.

A run whose sessions list no tool, as the in-process stand-ins of the tests, joins with a listing written from the contracts
(Surface.contract_listing): every tool of the run's servers, with the parameters of its entry as its input schema, which is what the
servers advertise, since a test of each server compares the two."""
from dataclasses import fields

from CausalDiagnosis.agents.utils.declaration import Declaration, ToolRow, Vocabulary

KIND = "recorded_levels"  # the evidence kind of the assets that this agent plays
TUPLE_KEYS = ("words", "candidate")  # the row keys that a ToolRow holds as tuples; after holds tuples of names as well
# the keys of a row that a contract states: every field of ToolRow but name, server, description and schema, which the contract and the
# listing give
ROW_KEYS = tuple(f.name for f in fields(ToolRow) if f.name not in ("name", "server", "description", "schema"))


def schema_of(parameters):
    """The input schema of a tool from the parameters of its contract entry, {name: JSON type}, every one required, as the servers
    advertise them."""
    return {"type": "object", "properties": {name: {"type": kind} for name, kind in parameters.items()}, "required": list(parameters)}


def row_of(name, server, entry, schema=None, **changes):
    """The ToolRow of a tool from the row keys of its contract entry, with the schema of its parameters unless one is given and the
    keys that changes replace."""
    keys = {key: entry[key] for key in ROW_KEYS if key in entry}
    keys.update(changes)
    for key in TUPLE_KEYS:
        if key in keys:
            keys[key] = tuple(keys[key])
    if "after" in keys:
        keys["after"] = tuple(tuple(item) if isinstance(item, list) else item for item in keys["after"])
    return ToolRow(name=name, server=server, schema=schema if schema is not None else schema_of(entry.get("parameters") or {}), **keys)


def engine_rows(contract):
    """name -> ToolRow of every tool of an engine contract, the contract of the run's asset that the driver reads."""
    return {name: row_of(name, entry["server"], entry) for name, entry in contract["tools"].items()}


def advice_records(rows):
    """tool -> the advice record of every row of the role advice, from the key advice of its row."""
    return {name: {"kind": row.advice, "fields": (), "warrant": (), "example": None} for name, row in rows.items() if row.role == "advice"}


def rig_declaration(asset_id, contract, noun="asset"):
    """The Declaration of a run on the rig's own action server: the rows of the engine's contract of the run's asset."""
    engine = engine_rows(contract)
    return Declaration(asset_id=asset_id, kind=KIND, surface=None, vocabulary=Vocabulary(noun=noun, short_noun=noun), rows=engine,
                       listed_rows={}, server_roles={}, cards=(), advice=advice_records(engine), events=tuple(contract["clock"]["notifying_events"]),
                       rules=None, binding=None)


def contract_listing(declaration, servers):
    """The listing that a run whose sessions list nothing joins with: every tool of each of its servers among the rows of the
    declaration, with the parameters of its row as its input schema."""
    listing = {}
    for server in servers:
        tools = [(name, {k: s["type"] for k, s in row.schema.get("properties", {}).items()})
                 for name, row in declaration.rows.items() if row.server == server]
        listing[server] = [{"name": name, "description": "", "inputSchema": schema_of(parameters)} for name, parameters in tools]
    return listing


def table_of_episode(declaration, listing, servers, written=contract_listing):
    """The Table of an episode: the declaration joined with the listing of its sessions, or with the listing that written gives of its
    servers from the contracts where the sessions list nothing."""
    return declaration.table(listing if listing is not None else written(declaration, servers))
