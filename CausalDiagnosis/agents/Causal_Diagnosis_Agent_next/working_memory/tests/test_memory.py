"""Retained calls, note lifetimes and lossless compaction over public fixtures."""

import copy
import itertools
import json
import random

import pytest

from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.agent_options import Options
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.prompt.assembler import identifier_forms
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.tests.fixture_declarations import declarations
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.plan_schema import Step
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.tests.fakes import Ledger
from CausalDiagnosis.agents.utils import answer_forms
from ..board import Board


def board(name="rig"):
    declaration, listing = declarations()[name]
    table = declaration.table(listing)
    return Board(table, Ledger(), "Keep the exact task.", Options())


def record(memory, tool, args=None, result=None, observations=None, refused=None):
    args = args or {}
    item = Step(tool, args, {}, [])
    answer = {"refused": refused} if refused else {"result": result if result is not None else {}}
    memory.record_call(item, ("server", tool, args), answer, observations)


def test_facts_knowledge_repeated_calls_and_refusals_have_distinct_status():
    memory = board()
    assert memory.reply_schema is None
    record(memory, "get_asset_profile", result={"facts": "public"})
    record(memory, "get_fix_history", {"component": "a"})
    record(memory, "get_fix_history", {"component": "a"})
    record(memory, "get_fix_history", {"component": "b"})
    record(memory, "get_failure_modes", {"component": "a"}, refused="not carried out")
    assert memory.facts == {"facts": "public"}
    assert memory.holds_answer("get_fix_history", {"component": "a"})
    assert not memory.holds_answer("get_failure_modes", {"component": "a"})
    assert memory.repeated() == [("get_fix_history", {"component": "a"}, 2)]
    status = memory.to_json(())["status"]
    assert len(status["retained_answers"]) == 3
    assert [(item["tool"], item["args"], item["count"]) for item in status["repeated_answers"]] == memory.repeated()
    assert memory.to_json(())["sections"] == list(memory._parts(()))
    assert memory.render(()).endswith(json.dumps(status, ensure_ascii=False))


def test_repeated_plans_and_clock_ticks_are_not_progress_but_new_observations_are():
    memory = board()
    for turn in range(1, 4):
        memory.plan = {"why": "Restate the plan.", "turn": turn}
        memory.ledger.state["steps_left"] = 20 - turn
        memory.ledger.state["time"] = turn
        memory.mark_turn(turn)
    assert memory.to_json(())["status"]["turns_without_progress"] == 2
    for turn in range(4, 8):
        record(memory, "read_sensors", {"sensor_group": "all"}, observations=[
            {"id": f"obs/{turn}/pressure", "n": turn, "field": "pressure", "value": 2}])
        memory.mark_turn(turn)
        assert "turns_without_progress" not in memory.to_json(())["status"]


@pytest.mark.parametrize("tie", ["facts", "candidates", "differential", ("advice", "ranking")])
def test_a_note_retires_only_when_its_own_state_passes(tie):
    memory = board()
    memory.add_note("A state has not arrived.", tie=tie)
    assert memory.retire_notes("another state") == 0 and len(memory.notes) == 1
    assert memory.retire_notes(tie) == 1 and not memory.notes


def test_equal_plan_notes_move_once_with_their_counts_and_retirement_keeps_chronology():
    memory = board()
    memory.mark_turn(1)
    memory.add_note("plan 1: the value is required", tie="facts", turn=1)
    memory.notifications.append({"event": "first"})
    memory.mark_turn(2)
    memory.add_note("plan 2: the value is required", tie="facts", turn=2)
    assert len(memory.notes) == 1 and memory.notes[0]["count"] == 2
    assert "earlier turns with the same reasons: 1" in memory.render(())
    memory.add_note("Keep a later note.")
    memory.retire_notes("facts")
    entries = memory.replaceable()
    assert [(entry["kind"], entry["turn"]) for entry in entries] == [("notifications", 1), ("notes", 2)]


def test_compaction_retains_evidence_refutations_and_scoped_one_turn_recall():
    memory = board()
    rows = [{"id": f"obs/{n}/pressure", "n": n, "series": "all", "field": "pressure", "value": n,
             "inside_band": n <= 3} for n in range(1, 5)]
    record(memory, "read_sensors", {"sensor_group": "all"}, observations=rows)
    memory.refuted = [{"answer": "earlier", "cites": [rows[0]["id"]]}]
    memory.mark_absorbed(4)
    before = copy.deepcopy(memory.ledger.__dict__)
    assert memory.compact(fits=lambda current: len(current.observations) <= 1)
    assert memory.ledger.__dict__ == before
    assert memory.known_ids() == {row["id"] for row in rows}
    assert memory.refuted == [{"answer": "earlier", "cites": [rows[0]["id"]]}]
    assert memory.recall("all", 1, 2) == 2
    assert not dict(memory._parts(()))["Recalled observations"]
    memory.mark_turn(1)
    assert len(dict(memory._parts(()))["Recalled observations"]) == 2
    memory.mark_turn(2)
    assert not dict(memory._parts(()))["Recalled observations"]


def test_a_summary_cited_identifier_pins_its_entry_and_without_is_a_copy():
    memory = board()
    memory._ids.add("obs/1/pressure")
    memory.add_note("The reading obs/1/pressure is outside.", tie="facts")
    memory.add_note("An expendable note.")
    entries = memory.replaceable()
    empty = memory.without(entries)
    assert not empty.notes and len(memory.notes) == 2
    memory.apply_summary("Keep obs/1/pressure.", entries, 0)
    assert len(memory.notes) == 1 and memory.retire_notes("facts") == 0
    memory.apply_summary("A later summary.", memory.replaceable(), 0)
    assert len(memory.notes) == 1 and memory.known_ids() == {"obs/1/pressure"}


def test_answer_forms_keep_records_ranges_and_whole_words_and_refuse_partial_records():
    rows, note = answer_forms.observations("records", {"served": [
        {"n": 1, "t": 2, "values": {"pressure": 4}}]}, {"pressure": (1, 3)})
    assert note is None and rows[0]["id"] == "obs/1/pressure" and rows[0]["inside_band"] is False
    assert answer_forms.observations("records", [{"n": True, "t": 1, "values": {}}], {})[1]
    memory = board("port")
    record(memory, "read_gauge", result="normal, not abnormally high")
    assert memory.observations[0]["words"] == ["normal", "high"]
    other = board("port")
    record(other, "read_gauge", result="abnormally higher")
    assert not other.observations[0]["words"]


def test_successful_state_updates_retire_their_notes_and_refused_calls_are_counted():
    memory = board()
    memory.add_note("Await facts.", tie="facts")
    record(memory, "get_asset_profile", refused="not carried out")
    assert memory.notes
    record(memory, "get_asset_profile")
    assert not memory.notes and memory.repeated()[0][2] == 2
    memory.add_note("Await candidates.", tie="candidates")
    memory.model_candidates = [{"answer": "ready"}]
    assert not memory.notes
    memory.add_note("Await differential.", tie="differential")
    memory.differential = [{"component": "supply", "expected_symptoms": "low"}]
    assert not memory.notes


def test_module_identifiers_join_retained_evidence_without_changing_its_ownership():
    class Module:
        def known_ids(self):
            return {"advice/read"}

    memory = board()
    memory._ids.add("obs/1/pressure")
    memory.set_modules((Module(),))
    assert memory.known_ids() == {"obs/1/pressure", "advice/read"}
    memory.set_modules(())
    assert memory.known_ids() == {"obs/1/pressure"}


@pytest.mark.parametrize("name", [name for name, (declaration, listing) in sorted(declarations().items())
                                  if any(row.role == "knowledge" for row in declaration.table(listing).tools.values())])
def test_the_identifiers_that_a_knowledge_answer_on_the_board_carries_are_identifier_forms(name):
    """identifier_forms joins the identifiers that the knowledge answers on the board carry, each named by the tool that answered,
    and every one of them is an identifier that a step may cite."""
    memory = board(name)
    tool = next(row.name for row in memory.table.tools.values() if row.role == "knowledge")
    before = identifier_forms(memory.table, memory, ())
    record(memory, tool, result={"modes": [{"id": "mode-b"}, {"id": "mode-a", "cites": ["source-1"]}]})
    added = [form for form in identifier_forms(memory.table, memory, ()) if form not in before]
    assert [identifier for identifier, _named in added] == ["mode-a", "mode-b", "source-1"]
    assert all(tool in named for _identifier, named in added)
    assert {identifier for identifier, _named in added} <= memory.known_ids()


def test_generated_observation_metadata_is_refused_before_it_changes_memory(capsys):
    sample = board("port")
    valid = {"id": "obs/reading", "n": 1, "t": 2, "text": "normal", "field": "pressure",
             "value": 2, "words": ["normal"], "inside_band": True}
    invalid = {
        "id": [None, True, 1, [], {}, "", " "],
        "n": [None, True, [], {}, "1", float("inf")],
        "t": [None, True, [], {}, "1", float("nan")],
        "text": [None, True, 1, [], {}],
        "field": [None, True, 1, [], {}, ""],
        "value": [None, True, [], {}, "1", float("inf")],
        "words": [None, "normal", [1], [""], [{}]],
        "inside_band": [None, 1, "yes", [], {}],
    }
    mutations = [{key: value} for key, values in invalid.items() for value in values]
    mutations.extend({first: left, second: right}
                     for first, second in itertools.combinations(invalid, 2)
                     for left, right in zip(invalid[first], invalid[second]))
    for change in mutations:
        memory = Board(sample.table, Ledger(), "Inspect the public answer.", Options())
        rows = [{**valid, **change}]
        original = copy.deepcopy(rows)
        record(memory, "read_gauge", result="normal", observations=rows)
        assert not memory.holds_answer("read_gauge", {}) and not memory.observations, change
        assert memory.observation_count == 0 and not memory.known_ids(), change
        assert memory.calls[-1]["answer"]["refused"].startswith("read_gauge:"), change
        assert memory.notes[-1]["text"].startswith("read_gauge:"), change
        memory.mark_absorbed(1)
        memory.compact(fits=lambda current: not current.observations)
        memory.mark_turn(1)
        memory.render(())
        assert rows == original
    with capsys.disabled():
        print(f"Generated observation metadata checked: {len(mutations)}")
    record(sample, "read_gauge", result="normal", observations=[valid])
    assert sample.holds_answer("read_gauge", {}) and sample.observations[0]["id"] == valid["id"]
    large = {**valid, "id": "obs/large", "n": 10 ** 1000, "t": 10 ** 1000, "value": 10 ** 1000}
    memory = Board(sample.table, Ledger(), "Inspect the public answer.", Options())
    record(memory, "read_gauge", result="normal", observations=[large])
    assert [(row["n"], row["t"], row["value"]) for row in memory.observations] == [(10 ** 1000, 10 ** 1000, 10 ** 1000)]


def test_missing_text_metadata_is_assigned_and_partial_numeric_rows_are_refused():
    memory = board("port")
    record(memory, "read_gauge", result="normal", observations=[{"text": "normal"}])
    assert memory.observations == [{"text": "normal", "n": 1, "id": "obs/1", "words": ["normal"]}]
    for rows in ([{}], [{"id": "obs/a", "n": 1, "field": "pressure"}],
                 [{"n": 1, "field": "pressure", "value": 2}], {"text": "normal"}):
        other = board("port")
        record(other, "read_gauge", result="normal", observations=rows)
        assert not other.holds_answer("read_gauge", {}) and not other.observations


@pytest.mark.parametrize("name", sorted(declarations()))
def test_holds_answer_with_args_none_is_true_exactly_when_an_answered_call_of_the_tool_stands(name):
    """holds_answer(tool, None) is true exactly when the board recorded an answered call of that tool, whatever its arguments,
    on every fixture declaration, over a seeded sequence of answered and refused calls of every tool of the table; with
    arguments it asks for an answered call with exactly those arguments. The controls of the card hold first: a refused call of
    the tool, or an answered call of another tool alone, gives false."""
    tools = list(board(name).table.tools)
    for tool in tools:
        refused = board(name)
        record(refused, tool, {"a": 1}, refused="not carried out")
        assert not refused.holds_answer(tool, None)
        others = [other for other in tools if other != tool]
        if others:
            other = board(name)
            record(other, others[0], {"a": 1}, observations=[])
            assert not other.holds_answer(tool, None) and other.holds_answer(others[0], None)
    rng = random.Random(f"holds_answer {name}")
    memory, answered = board(name), set()
    for _ in range(60):
        tool, args = rng.choice(tools), rng.choice([{}, {"a": 1}, {"a": 2}])
        if rng.random() < 0.5:
            record(memory, tool, args, refused="not carried out")
        else:
            record(memory, tool, args, observations=[])
            answered.add((tool, json.dumps(args, sort_keys=True)))
        for each in tools:
            assert memory.holds_answer(each, None) == any(done == each for done, _args in answered), each
            for written in ({}, {"a": 1}, {"a": 2}):
                assert memory.holds_answer(each, written) == ((each, json.dumps(written, sort_keys=True)) in answered)


def test_a_result_read_by_its_text_form_gets_its_identifier_its_words_and_a_note_that_names_the_tool():
    """observations gets neither the tool nor its declared words, so the board gives a text row its obs/<n> identifier and the
    declared words that it holds as whole words, and puts the tool ahead of the note on a result without the form: what the
    docstring of observations names, in composition with Board.record_call."""
    memory = board("port")
    row = next(row for row in memory.table.tools.values() if row.answer == "text" and len(row.words) >= 3)
    first, second, third = row.words[:3]
    record(memory, row.name, result=f"{second} {first} {third}s")
    assert memory.observations == [{"text": f"{second} {first} {third}s", "n": 1, "id": "obs/1", "words": [first, second]}]
    record(memory, row.name, {"again": 1}, result={"text": third})
    assert memory.observations[-1]["id"] == "obs/2" and memory.observations[-1]["words"] == [third]
    record(memory, row.name, {"again": 2}, result=7)
    assert len(memory.observations) == 2 and memory.notes[-1]["text"].startswith(f"{row.name}: text form ")
