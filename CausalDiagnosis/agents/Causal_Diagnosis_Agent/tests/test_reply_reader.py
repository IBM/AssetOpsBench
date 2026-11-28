"""The reader of a reply in the tool form of the frozen interfaces (plan/reply_parser.parse_usable_plan, CausalDiagnosis/docs/general-agent-plan.md,
section The plan): a step names a tool of the table, a written fill is dropped with a note, evidence is read only on a row that fills an
argument from it, a rank goes to Step.candidate and a commit step that writes neither follows rank 1, omitted values are written before
the check, a target written twice is split, the write that ends the episode is the last step, and a reply that names its steps under
kind runs nothing. Each rule with its control."""
import json

from CausalDiagnosis.agents.Causal_Diagnosis_Agent.plan import readers, reply_parser
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.tests import fixture_declarations as fx

FACTS = {"components": ["cooler", "valve", "pump", "accumulator"], "sensor_groups": {"tier1": [], "tier2": []},
         "levels": {"cooler": [3, 20, 100]}, "healthy": {"cooler": 100, "valve": 100, "pump": 0, "accumulator": 130}}


def _table():
    return fx.rig_declaration().table(fx.listing("rig"))


def _read(steps, facts=FACTS, **head):
    table = _table()
    return reply_parser.parse_usable_plan(json.dumps({"why": "w", **head, "steps": steps}), table, readers.expectation_forms(table, ()), None, facts)


def test_a_written_fill_is_dropped_with_a_note_and_an_argument_of_the_listing_is_kept():
    parsed = _read([{"tool": "create_work_order", "args": {"component": "pump", "prediction_id": "p1", "mode": "emergency"}}])
    step, = parsed.plan.steps
    assert step.args == {"component": "pump"} and len(parsed.plan.notes) == 2 and "prediction_id of create_work_order" in parsed.plan.notes[0]
    # control: an argument the listing holds and no fill writes is kept
    assert _read([{"tool": "read_sensors", "args": {"sensor_group": "tier1", "cycles": 2}}]).plan.steps[0].args == {"sensor_group": "tier1", "cycles": 2}


def test_evidence_is_read_only_on_a_row_that_fills_an_argument_from_it():
    assert _read([{"tool": "read_sensors", "args": {"sensor_group": "tier1"}, "evidence": 7}]).plan.steps[0].evidence == []
    assert _read([{"tool": "submit_diagnosis", "args": {"candidate": 1}, "evidence": ["obs/1/PS1"]}]).plan.steps[0].evidence == ["obs/1/PS1"]
    # control: on a row that fills evidence a value of another type cuts the plan at its step
    assert _read([{"tool": "submit_diagnosis", "args": {"candidate": 1}, "evidence": 7}]).unusable.step == 1


def test_a_rank_goes_to_the_step_and_a_commit_step_that_writes_neither_follows_rank_one():
    assert _read([{"tool": "submit_diagnosis", "args": {"candidate": 2}}]).plan.steps[0].candidate == 2
    assert _read([{"tool": "submit_diagnosis", "args": {}}]).plan.steps[0].candidate == 1
    # control: a step that writes a level follows no candidate, and the levels it leaves out take their healthy level
    written = _read([{"tool": "submit_diagnosis", "args": {"cooler": 3}}]).plan.steps[0]
    assert written.candidate is None and written.args == {"cooler": 3, "valve": 100, "pump": 0, "accumulator": 130}


def test_omitted_values_are_written_before_the_check_and_a_required_argument_left_out_is_refused():
    assert _read([{"tool": "read_sensors", "args": {"sensor_group": "tier1"}}]).plan.steps[0].args["cycles"] == 1
    assert _read([{"tool": "wait_for_notification", "args": {"timeout": 0}}]).plan.steps[0].args == {"timeout": 1}
    refused = _read([{"tool": "read_sensors", "args": {"cycles": 1}}])
    assert refused.unusable.step == 1 and "sensor_group is a required argument of read_sensors" in refused.unusable.reasons[0]


def test_a_wait_reads_as_the_count_that_its_reader_gives_and_zero_in_any_form_as_one():
    """The wait argument is read by the count reader of its schema, and a wait that the reader reads as 0 asks for the next event,
    which the first unit brings, so it reads as 1; a value that the count reader refuses, a boolean among them, is refused. So a wait
    reads as max(1, n) cycles for every count n of at least 0 that the reader gives."""
    for value in (0, 0.0, "0", "00", " 0", 1, "1", 2.0, "3", False, True, -1, 0.5, "x"):
        number, reason = readers.read_count(value, 0, "timeout")
        parsed = _read([{"tool": "wait_for_notification", "args": {"timeout": value}}])
        if reason:
            assert parsed.unusable is not None and parsed.unusable.step == 1, value
        else:
            assert parsed.unusable is None and parsed.plan.steps[0].args == {"timeout": max(1, number)}, value
    # control: the two forms that a test of equality with 0 and "0" reads otherwise
    assert _read([{"tool": "wait_for_notification", "args": {"timeout": "00"}}]).plan.steps[0].args == {"timeout": 1}
    assert _read([{"tool": "wait_for_notification", "args": {"timeout": False}}]).unusable.step == 1


def test_a_component_that_the_facts_list_is_kept_and_two_joined_ones_are_split():
    assert [s.args["component"] for s in _read([{"tool": "create_work_order", "args": {"component": "pump+valve"}}]).plan.steps] == ["pump", "valve"]
    # control: without the facts no target is split
    assert [s.args["component"] for s in _read([{"tool": "create_work_order", "args": {"component": "pump+valve"}}], facts=None).plan.steps] == ["pump+valve"]


def test_the_write_that_ends_the_episode_is_the_last_step_and_a_reply_of_the_kind_form_runs_nothing():
    cut = _read([{"tool": "finish"}, {"tool": "get_fix_history"}])
    assert cut.plan.steps == [] and cut.unusable.reasons[0] == reply_parser.FINISH_LAST and cut.unusable.kinds == ("finish", "get_fix_history")
    kind_form = _read([{"kind": "read", "args": {"sensor_group": "tier1", "cycles": 1}}], mode="test_first")
    assert kind_form.plan.steps == [] and kind_form.unusable.step == 1 and 'under "tool"' in kind_form.unusable.reasons[0]
    # control: the same step under tool reads
    assert _read([{"tool": "read_sensors", "args": {"sensor_group": "tier1", "cycles": 1}}]).unusable is None


def test_no_text_raises_and_a_fault_of_the_reader_is_a_refusal_with_its_class(monkeypatch):
    table = _table()
    assert reply_parser.parse_usable_plan("not json", table, {}, None).refusal.reason == reply_parser.NO_OBJECT
    monkeypatch.setattr(reply_parser, "read_step", lambda *a, **k: 1 / 0)
    parsed = reply_parser.parse_usable_plan(json.dumps({"steps": [{"tool": "finish"}]}), table, {}, None)
    assert parsed.refusal.reason == reply_parser.UNREADABLE and parsed.refusal.fault == "ZeroDivisionError"
