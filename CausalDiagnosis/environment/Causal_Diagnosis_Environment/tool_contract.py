"""The tool contract of the two hydraulic rig servers (CausalDiagnosis/docs/environment-actions-mcp.md, section Tools).

tool_contract.json declares every tool of the action server and of the diagnostics server with its class (read or
write), its duration and price rules, whether the verifier scores it, its parameters and the names the proof of concept
used for it, and the clock: its modes, seconds_per_cycle, think_seconds_per_cycle, the order of the processes inside one cycle
and the events that notify. The class travels with each MCP tool as its readOnlyHint annotation, the environment logs it on every call,
and each server has a test that compares what it advertises with this file, so that the declaration and the code cannot
drift apart.

The file is the contract of hyd_1. An asset of the recorded levels kind has the same tools, and load_contract(asset_id) gives
it the file's contract with the parameters of submit_diagnosis taken from its components, one condition level each. The
file names the word it uses for its asset under asset_words, and for an asset whose short noun differs every text of the
clock block and every duration, price and card clause of a tool reads the short noun of that asset in place of the
file's word. The card_clauses of a tool name the parameters and the clauses of its duration and price rules that hold
only while a rule card is on, and the public table of an episode with that card off leaves them out, so the agent is not
offered what the episode refuses.

Each tool also states the keys of its row in the declaration of the agents (CausalDiagnosis/docs/general-agent-plan.md, section The
declaration): its role, its write class where it writes, and the row keys of the page's table of the rig. row_problems refuses, by
name, a key that is neither an entry key nor a row key, a role or a write class outside its list and a row key on a tool that it does
not fit, and the file is checked so when it is read. For an asset other than the file's, the candidate arguments of submit_diagnosis,
their legal values and their values when left out follow its components, as its parameters do.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

from CausalDiagnosis.datasets.dataset_loader.profile_registry import get_profile

CONTRACT_PATH = Path(__file__).resolve().parent / "tool_contract.json"
CONTRACT_FORMAT = 2
ACTION_SERVER = "hydraulic_rig"
DIAGNOSTICS_SERVER = "causal_diagnosis"
DIAGNOSIS_TOOL = "submit_diagnosis"
REWORDED = ("duration", "price", "card_clauses")  # the parts of a tool entry that the public table copies into its rules
ENTRY_KEYS = ("server", "class", "parameters", "duration", "price", "scored", "aliases", "card_clauses")  # the keys of a tool entry
# the keys of a row that a contract states, one per field of agents/utils/declaration.py ToolRow but name, server, description and
# schema, which the contract and the listing give
ROW_KEYS = ("role", "write", "commits", "ends", "sets", "target", "words", "facts", "orients", "each", "withheld", "minimum", "after",
            "values", "fills", "candidate", "omitted", "waits", "answer", "series", "requires_observation", "advice", "call")
ROLES = ("observe", "knowledge", "act", "task", "advice")
WRITES = ("repair", "probe", "state", "answer")
ANSWERS = ("object", "records", "text")
# the tools that each row key fits, the column Fits of the page's table of row keys
FITS = {"commits": "an answer write", "candidate": "a write with commits", "facts": "a task read", "orients": "a knowledge read",
        "each": "a read", "waits": "a task read", "answer": "an observe, knowledge or act tool", "series": "an observe, knowledge or act tool",
        "requires_observation": "an answer write", "call": "an advice tool", "advice": "an advice tool", "sets": "a state write",
        "target": "a repair write", "ends": "an answer write"}


@lru_cache(maxsize=1)
def _file_contract():
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    if contract.get("format") != CONTRACT_FORMAT:
        raise ValueError(f"unknown tool contract format in {CONTRACT_PATH}")
    problems = [problem for name, entry in contract["tools"].items() for problem in row_problems(name, entry)]
    if problems:
        raise ValueError(f"the rows of {CONTRACT_PATH.name} do not fit: " + "; ".join(problems))
    return contract


def row_problems(name, entry, entry_keys=ENTRY_KEYS, role_needed=True):
    """The reasons why the row of one tool does not fit, each naming the tool and the key: a key that is neither an entry key nor a
    row key, a role or a write class outside its list (a tool without a role only where role_needed is off, as a tool of a contract
    whose servers have roles), a write class that its class read or write contradicts, a row key on a tool that it does not fit, a
    form of an answer outside its list, and an argument under more than one of fills, each and omitted."""
    problems = [f"{name} states {key}, which is neither a key of a tool entry nor a row key" for key in entry
                if key not in entry_keys and key not in ROW_KEYS]
    role, write = entry.get("role"), entry.get("write")
    if role not in ROLES and (role_needed or role is not None):
        problems.append(f"{name} states the role {role!r}, which is none of {', '.join(ROLES)}")
    if write is not None and write not in WRITES:
        problems.append(f"{name} states the write class {write!r}, which is none of {', '.join(WRITES)}")
    if "class" in entry and (entry["class"] == "write") != (write is not None):
        problems.append(f"{name} is a {entry['class']} and states {'no write class' if write is None else 'the write class ' + write}")
    observes = role in ("observe", "knowledge", "act")
    fits = {"commits": write == "answer", "candidate": bool(entry.get("commits")), "facts": role == "task" and write is None,
            "orients": role == "knowledge" and write is None, "each": write is None, "waits": role == "task" and write is None,
            "answer": observes, "series": observes, "requires_observation": write == "answer", "call": role == "advice",
            "advice": role == "advice", "sets": write == "state", "target": write == "repair", "ends": write == "answer"}
    problems += [f"{name} states {key}, which fits {FITS[key]} alone" for key, fit in fits.items() if key in entry and not fit]
    if "answer" in entry and entry["answer"] not in ANSWERS:
        problems.append(f"{name} states the answer {entry['answer']!r}, which is none of {', '.join(ANSWERS)}")
    covered = [*(entry.get("fills") or {}), *(entry.get("omitted") or {}), *([entry["each"]] if entry.get("each") else [])]
    problems += [f"{name} states {argument} under more than one of fills, each and omitted" for argument in sorted(set(covered))
                 if covered.count(argument) > 1]
    return problems


def answer_keys(components):
    """The keys of the row of submit_diagnosis that follow the components of an asset: one candidate argument per component, its
    legal levels and its healthy level when a step or a candidate leaves it out, as paths of the facts."""
    return {"candidate": list(components), "values": {c: f"levels.{c}" for c in components}, "omitted": {c: f"healthy.{c}" for c in components}}


def reword(text, old, new):
    """Every string of a text, a list or a mapping with each whole word old replaced by new."""
    if isinstance(text, str):
        return re.sub(rf"\b{re.escape(old)}\b", new, text)
    if isinstance(text, list):
        return [reword(item, old, new) for item in text]
    if isinstance(text, dict):
        return {key: reword(value, old, new) for key, value in text.items()}
    return text


def load_contract(asset_id=None):
    """The contract of an asset, the file itself for asset_id None: the file's tools with one condition level per component
    of the asset as the parameters of submit_diagnosis, ahead of its evidence identifiers, and for an asset whose short noun
    differs from the word of the file the texts of the clock block and the duration, price and card clauses of every tool
    in that noun, so that a card clause still stands once in its rule. The profile is read at every call, since a test or a
    draft may register another profile under the same asset id."""
    contract = _file_contract()
    if asset_id is None:
        return contract
    profile = get_profile(asset_id)
    levels = {component: "integer" for component in profile.components}
    diagnosis = {**contract["tools"][DIAGNOSIS_TOOL], "parameters": {**levels, "evidence_ids": "string"}, **answer_keys(profile.components)}
    tools = {**contract["tools"], DIAGNOSIS_TOOL: diagnosis}
    old, new = contract["asset_words"]["short_noun"], profile.text["short_noun"]
    if old == new:
        return {**contract, "tools": tools}
    tools = {name: {**entry, **{part: reword(entry[part], old, new) for part in REWORDED if part in entry}} for name, entry in tools.items()}
    return {**contract, "clock": reword(contract["clock"], old, new), "token_clock": reword(contract["token_clock"], old, new), "tools": tools}


def outside_servers_of(config):
    """The servers of the contract outside the environment that a configuration lists, beyond the action server: the diagnostics
    server where the configuration lists it (diagnostics_server), the one field through which the driver adds a server to a run
    (CausalDiagnosis.experiments.episode_runners.servers_of_a_run.registered_servers), whose calls the clock of the generation_time
    mode leaves out."""
    return (DIAGNOSTICS_SERVER,) if config.diagnostics_server else ()


def server_noun(server, asset_id=None):
    """The noun by which the contract names a server, the words of its entry before the colon."""
    return load_contract(asset_id)["servers"][server].split(":")[0]


def tools_of(server, asset_id=None):
    """{tool name: contract entry} of one server in the contract of an asset, in the order of the file."""
    return {name: entry for name, entry in load_contract(asset_id)["tools"].items() if entry["server"] == server}


def tool_class(name):
    return load_contract()["tools"][name]["class"]


def clock(asset_id=None):
    """The clock block of the contract of an asset, which the asset profile publishes beside the tool table."""
    return load_contract(asset_id)["clock"]


def token_clock(asset_id=None):
    """The texts of the generated_tokens mode in the contract of an asset, which the clock block of an episode adds in that mode
    alone, so that the clock block of every other mode keeps its bytes."""
    return load_contract(asset_id)["token_clock"]


def read_only_hint(name):
    """The readOnlyHint a server registers for the tool: true for a read, false for a write."""
    return tool_class(name) == "read"


def check_advertised(server, hints, parameters=None, asset_id=None):
    """The differences between what a server advertises and the contract of an asset, the file's for asset_id None, as a
    list of problems, empty when they match.

    hints maps every advertised tool name to its readOnlyHint. parameters, when given, maps every advertised tool name
    to {parameter name: JSON type}, as the input schema shows it."""
    expected = tools_of(server, asset_id)
    problems = [f"{name} is in the contract but not advertised" for name in expected if name not in hints]
    problems += [f"{name} is advertised but not in the contract" for name in hints if name not in expected]
    for name in expected:
        if name in hints and hints[name] != (expected[name]["class"] == "read"):
            problems.append(f"{name} advertises readOnlyHint {hints[name]} but is a {expected[name]['class']} in the contract")
        if parameters is not None and name in parameters and parameters[name] != expected[name]["parameters"]:
            problems.append(f"{name} advertises parameters {parameters[name]} but the contract has {expected[name]['parameters']}")
    return problems


def public_table(servers=None, asset_id=None, cards_off=()):
    """The rows an agent reads in the asset profile: name, server, class, parameters, the duration and price rules and
    whether the tool is scored, restricted to `servers` when given. The parameters and rule clauses of a card in cards_off
    are left out."""
    rows = []
    for name, entry in load_contract(asset_id)["tools"].items():
        if servers is None or entry["server"] in servers:
            parameters, duration, price = dict(entry["parameters"]), entry["duration"]["rule"], entry["price"]["rule"]
            for card in cards_off:
                clauses = entry.get("card_clauses", {}).get(card, {})
                parameters = {k: v for k, v in parameters.items() if k not in clauses.get("parameters", ())}
                duration, price = _without(name, duration, clauses.get("duration", ())), _without(name, price, clauses.get("price", ()))
            rows.append({"name": name, "server": entry["server"], "class": entry["class"], "parameters": parameters,
                         "duration": duration, "price": price, "scored": entry["scored"]})
    return rows


def _without(name, rule, clauses):
    """A rule text without the clauses of a card that is off. Each clause occurs exactly once, else the contract and its
    card_clauses have drifted apart."""
    for clause in clauses:
        if rule.count(clause) != 1:
            raise ValueError(f"the card clause {clause!r} of {name} occurs {rule.count(clause)} times in its rule")
        rule = rule.replace(clause, "")
    return rule
