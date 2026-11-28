"""The rows of the engine's tool contract (tool_contract.json, CausalDiagnosis/docs/general-agent-plan.md, section The declaration):
every tool states its role and the row keys of the page's table of the rig, the file is checked when it is read, and a key that is
no row key or that does not fit its tool is refused by name, one case per rule of the column Fits."""
import copy
from types import SimpleNamespace

import pytest

from CausalDiagnosis.environment.Causal_Diagnosis_Environment import tool_contract


def test_every_tool_of_the_file_states_a_role_and_its_row_keys_fit():
    tools = tool_contract.load_contract()["tools"]
    assert all(entry["role"] in tool_contract.ROLES for entry in tools.values())
    assert [p for name, entry in tools.items() for p in tool_contract.row_problems(name, entry)] == []
    assert tools["get_asset_profile"]["facts"] and tools["submit_diagnosis"]["commits"] and tools["finish"]["ends"]
    assert {n for n, e in tools.items() if e.get("write")} == {"submit_diagnosis", "declare_insufficient_evidence", "create_work_order", "finish"}
    assert {n for n, e in tools.items() if e.get("withheld")} == {"get_current_time", "lookup_fix"}


PLANTED = [  # (tool, key, value, words of the reason): one case per rule of the column Fits, and the keys and lists of a row
    ("get_fix_history", "bogus", 1, "neither a key of a tool entry nor a row key"),
    ("get_fix_history", "role", "reader", "the role 'reader'"),
    ("finish", "write", "verdict", "the write class 'verdict'"),
    ("get_fix_history", "write", "answer", "is a read and states the write class answer"),
    ("read_sensors", "commits", True, "commits, which fits an answer write alone"),
    ("declare_insufficient_evidence", "candidate", ["sensor_group"], None),
    ("get_failure_modes", "facts", True, "facts, which fits a task read alone"),
    ("get_fix_history", "orients", None, None),
    ("create_work_order", "each", "component", "each, which fits a read alone"),
    ("finish", "waits", "summary", "waits, which fits a task read alone"),
    ("get_asset_profile", "answer", "records", "answer, which fits an observe, knowledge or act tool alone"),
    ("get_asset_profile", "series", "x", "series, which fits an observe, knowledge or act tool alone"),
    ("read_sensors", "requires_observation", True, "requires_observation, which fits an answer write alone"),
    ("read_sensors", "call", {"top": "cycles"}, "call, which fits an advice tool alone"),
    ("read_sensors", "advice", "ranking", "advice, which fits an advice tool alone"),
    ("create_work_order", "sets", "state", "sets, which fits a state write alone"),
    ("submit_diagnosis", "target", "cooler", "target, which fits a repair write alone"),
    ("create_work_order", "ends", True, "ends, which fits an answer write alone"),
    ("read_sensors", "answer", "table", "the answer 'table'"),
    ("read_sensors", "fills", {"cycles": "fixed:2"}, "cycles under more than one of fills, each and omitted"),
]


@pytest.mark.parametrize("tool, key, value, words", PLANTED, ids=[f"{t}.{k}" for t, k, _v, _w in PLANTED])
def test_a_row_key_that_does_not_fit_is_refused_by_name(tool, key, value, words):
    entry = copy.deepcopy(tool_contract.load_contract()["tools"][tool])
    if key == "candidate":  # a candidate on a write that does not commit: the declaration commits, so take its commits away
        entry.pop("commits")
        problems = tool_contract.row_problems(tool, {**entry, key: value})
        assert any(f"{tool} states candidate, which fits a write with commits alone" in p for p in problems)
        assert any(f"{tool} states requires_observation" in p for p in problems) is False
        return
    if key == "orients":  # orients on a knowledge read fits; on the profile, a task read, it does not
        assert not tool_contract.row_problems(tool, {**entry, key: True})
        problems = tool_contract.row_problems("get_asset_profile", {**tool_contract.load_contract()["tools"]["get_asset_profile"], key: True})
        assert any("orients, which fits a knowledge read alone" in p for p in problems)
        return
    problems = tool_contract.row_problems(tool, {**entry, key: value})
    assert any(tool in p and words in p for p in problems), problems
    assert not tool_contract.row_problems(tool, entry)  # control: the entry as the file states it fits


def test_a_file_whose_rows_do_not_fit_is_refused_when_it_is_read(tmp_path, monkeypatch):
    text = tool_contract.CONTRACT_PATH.read_text(encoding="utf-8").replace('"facts": true', '"facts": true, "sets": "x"', 1)
    planted = tmp_path / "tool_contract.json"
    planted.write_text(text, encoding="utf-8")
    monkeypatch.setattr(tool_contract, "CONTRACT_PATH", planted)
    tool_contract._file_contract.cache_clear()
    try:
        with pytest.raises(ValueError, match="get_asset_profile states sets, which fits a state write alone"):
            tool_contract._file_contract()
    finally:
        tool_contract._file_contract.cache_clear()


def test_the_answer_keys_of_the_diagnosis_follow_the_components_of_the_asset(monkeypatch):
    file_row = tool_contract.load_contract()["tools"]["submit_diagnosis"]
    components = [p for p in file_row["parameters"] if p != "evidence_ids"]
    assert {k: file_row[k] for k in ("candidate", "values", "omitted")} == tool_contract.answer_keys(components)
    monkeypatch.setattr(tool_contract, "get_profile", lambda asset_id: SimpleNamespace(components=("nozzle", "pump"), text={"short_noun": "rig"}))
    row = tool_contract.load_contract("made_up")["tools"]["submit_diagnosis"]
    assert row["candidate"] == ["nozzle", "pump"] and row["values"] == {"nozzle": "levels.nozzle", "pump": "levels.pump"}
    assert row["omitted"] == {"nozzle": "healthy.nozzle", "pump": "healthy.pump"} and list(row["parameters"]) == ["nozzle", "pump", "evidence_ids"]


def test_the_row_keys_are_the_fields_of_a_row_of_the_declaration_that_a_contract_states():
    from dataclasses import fields

    from CausalDiagnosis.agents.utils.declaration import ToolRow

    assert set(tool_contract.ROW_KEYS) == {f.name for f in fields(ToolRow)} - {"name", "server", "description", "schema"}
