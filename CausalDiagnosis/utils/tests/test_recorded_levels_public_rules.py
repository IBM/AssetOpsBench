"""Controls for public accounting and its agreement with the existing readers."""

import copy

import pytest

from CausalDiagnosis.agents.utils.answer import answer
from CausalDiagnosis.agents.utils.declaration import ToolRow, Vocabulary
from CausalDiagnosis.utils.public_rules.plan_rules import Walk
from CausalDiagnosis.utils.public_rules.recorded_levels import RecordedLevels, THINKING_CLOCKS


READ = ToolRow("measure", "actions", "observe", series="sensor_group", answer="records")
ORDER = ToolRow("replace", "actions", "act", write="repair", target="component")
WAIT = ToolRow("wait", "actions", "task", waits="timeout")
COMMIT = ToolRow("answer", "actions", "task", write="answer", commits=True)
END = ToolRow("finish", "actions", "task", write="answer", ends=True)
KNOWLEDGE = ToolRow("manual", "actions", "knowledge")


def facts():
    return {"components": ["fan", "belt"], "healthy": {"fan": 0, "belt": 0},
            "sensor_groups": {"small": ["A"], "wide": ["A", "B"]},
            "normal_ranges": {"A": {"low": 0, "high": 2}, "B": {"low": 3, "high": 5}},
            "prices": {"read": {"small": 2, "wide": 5}, "parts": {"fan": 10, "belt": 20},
                       "repair_charge": 3, "visit": 7},
            "durations": {"read_per_cycle": 1, "advance_per_cycle": 1,
                          "lead_time": {"fan": 2, "belt": 3}, "repair_downtime": {"fan": 1, "belt": 2}},
            "processes": {"priority": {"fan": 2, "belt": 1}},
            "budget": 100, "horizon": 30, "max_steps": 40, "clock_mode": "declared"}


def ledger(flags=None, cards=(), profile=None):
    return RecordedLevels().ledger(facts() if profile is None else profile, flags or {}, cards, "Inspect the asset.")


def serve(book, group="small", units=(1,), **status):
    book.record(READ, {"sensor_group": group}, answer(result={"served": [
        {"n": n, "t": unit, "values": {"A": 1}} for n, unit in enumerate(units, 1)]}, status=status))


def order(book, component="fan", identifier="o1", **status):
    book.record(ORDER, {"component": component}, answer(result={"work_order": {
        "id": identifier, "component": component, "created_t": book.time, "status": "open"}}, status=status))


def test_public_rules_preserve_unknown_limits_and_accept_facts_later():
    book = RecordedLevels().ledger(None, {}, (), "Inspect.")
    assert book.limits() == () and book.status()["time"] is None
    assert book.walk().step(READ, {"sensor_group": "small"}).needs_facts
    book.record(ToolRow("facts", "actions", "task", facts=True), {}, answer(result=facts(), status={"time": 4}))
    assert book.status() == {"time": 4, "time_limit": 30, "budget_left": 100, "steps_left": 40, "over": None}
    assert book.limits() == ("time_limit", "budget_left", "steps_left")


def test_public_rules_take_limits_from_receipts_even_on_refusal():
    book = ledger()
    order(book)
    book.record(KNOWLEDGE, {}, answer(refused="unavailable", status={"time": 2, "steps_left": 5, "budget_left": 7}))
    assert book.status()["steps_left"] == 5 and book.time == 2
    assert book.run is None
    assert book.open_targets() == {"fan": 3}


def test_public_rules_without_prices_or_limits_are_free_and_unbounded():
    profile = facts()
    for key in ("prices", "budget", "horizon", "max_steps", "durations"):
        del profile[key]
    book = ledger({"clock_runs": False, "reads_take_time": False}, profile=profile)
    assert book.limits() == ()
    walk = book.walk()
    assert walk.step(READ, {"sensor_group": "wide", "cycles": 2}).price == 0
    assert walk.step(ORDER, {"component": "fan"}).price == 0
    assert walk.totals() == (0, 0, 2)


def test_a_clockless_surface_has_no_public_time_but_retains_recording_position():
    book = ledger({"clock_runs": False})
    book.record(KNOWLEDGE, {}, answer(result={}, status={"time": 7, "time_limit": 20}))
    assert book.time == 7
    assert book.status()["time"] is None and book.status()["time_limit"] is None
    assert "time_limit" not in book.limits()
    book.flags["clock_runs"] = True
    assert book.status()["time"] == 7 and book.status()["time_limit"] == 20


def test_walk_targets_follow_projected_closes_without_changing_live_orders():
    book = ledger()
    order(book)
    walk = book.walk()
    assert walk.open_targets() == {"fan": 3}
    walk.step(WAIT, {"timeout": 2})
    assert walk.open_targets() == {"fan": 3}
    walk.step(WAIT, {"timeout": 1})
    assert walk.open_targets() == {}
    assert book.open_targets() == {"fan": 3} and book.time == 0
    walk.opened["belt"] = None
    assert walk.open_targets() == {"belt": None}
    assert Walk().open_targets() == {}


@pytest.mark.parametrize("takes_time,expected", [(True, 3), (False, 0)])
def test_public_rules_read_duration_follows_the_surface(takes_time, expected):
    book = ledger({"reads_take_time": takes_time})
    cost = book.walk().step(READ, {"sensor_group": "small", "cycles": 3})
    assert (cost.price, cost.time, cost.calls) == (6, expected, 1)


@pytest.mark.parametrize("clock,mode,expected_calls,expected_price", [
    (False, "declared", 0, 0), (True, "declared", 1, 0),
    (True, "generation_time", 1, 2), (True, "generated_tokens", 1, 2),
])
def test_public_rules_paid_static_record_stands_only_when_time_cannot_pass(clock, mode, expected_calls, expected_price):
    profile = facts()
    profile["clock_mode"] = mode
    book = ledger({"clock_runs": clock, "reads_take_time": False}, profile=profile)
    serve(book, recorded_from=1, recorded_until=1)
    walk = book.walk()
    cost = walk.step(READ, {"sensor_group": "small", "cycles": 1})
    assert (cost.price, cost.time, cost.calls) == (expected_price, 0, expected_calls)
    assert cost.stands == ("nothing_new" if not clock else None)
    assert walk.totals() == (expected_price, 0, expected_calls)


def test_public_rules_one_unpaid_cycle_prevents_a_standing_read():
    book = ledger({"clock_runs": False, "reads_take_time": False})
    serve(book, units=(1,), recorded_from=1, recorded_until=2)
    cost = book.walk().step(READ, {"sensor_group": "small", "cycles": 5})
    assert (cost.price, cost.calls, cost.stands) == (2, 1, None)


def test_public_rules_covering_reads_pay_each_cycle_once_in_a_walk():
    book = ledger({"clock_runs": False, "reads_take_time": False})
    book.record(KNOWLEDGE, {}, answer(result={}, status={"recorded_from": 1, "recorded_until": 1}))
    walk = book.walk()
    walk.step(READ, {"sensor_group": "wide", "cycles": 1})
    assert walk.step(READ, {"sensor_group": "small", "cycles": 1}).stands == "nothing_new"
    assert walk.totals() == (5, 0, 1)
    other = book.walk()
    other.step(READ, {"sensor_group": "small", "cycles": 1})
    assert other.step(READ, {"sensor_group": "wide", "cycles": 1}).price == 5
    assert book.paid("small") == ()


def test_public_rules_unrecorded_units_are_not_charged_as_available_records():
    book = ledger({"clock_runs": False, "reads_take_time": False})
    book.record(KNOWLEDGE, {}, answer(result={}, status={"recorded_from": 1, "recorded_until": 2,
                                                       "unrecorded": {"small": [2]}}))
    cost = book.walk().step(READ, {"sensor_group": "small", "cycles": 2})
    assert cost.price == 2


def test_public_rules_records_survive_caller_mutation_and_cover_smaller_groups():
    profile = facts()
    book = ledger(profile=profile)
    serve(book, "wide", (1, 2))
    profile["normal_ranges"]["A"]["high"] = -1
    ranges = book.ranges()
    ranges["A"] = (0, -1)
    assert book.paid("small") == (1, 2)
    assert book.ranges()["A"] == (0, 2)
    assert book.targets({"fan": 1, "belt": 0}) == ("fan",)


def test_public_rules_cards_change_visit_charge_and_priority_without_mutating_input():
    cards = ({"kind": "visits", "parameters": {"charge": 0}},
             {"kind": "dependencies", "parameters": {"dependencies": {}, "priority": {"fan": 0, "belt": 1}}})
    book = ledger(cards=cards)
    walk = book.walk()
    assert walk.step(ORDER, {"component": "fan"}).price == 13
    walk.step(ORDER, {"component": "belt"})
    assert walk.opened == {"fan": 4, "belt": 6}
    control = ledger().walk()
    assert control.step(ORDER, {"component": "fan"}).price == 20
    control.step(ORDER, {"component": "belt"})
    assert control.opened == {"belt": 5, "fan": 6}
    assert cards[1]["parameters"]["priority"] == {"fan": 0, "belt": 1}


def test_public_rules_consecutive_orders_share_a_visit_but_other_calls_split_it():
    walk = ledger().walk()
    assert walk.step(ORDER, {"component": "fan"}).price == 20
    assert walk.step(ORDER, {"component": "belt"}).price == 23
    control = ledger().walk()
    control.step(ORDER, {"component": "fan"})
    control.step(KNOWLEDGE, {})
    assert control.step(ORDER, {"component": "belt"}).price == 30


def test_public_rules_thinking_and_advice_keep_the_order_run_but_a_refused_call_ends_it():
    book = ledger()
    order(book)
    first = book.run
    advice = ToolRow("rank", "diagnostics", "advice", advice="ranking")
    book.record(advice, {}, answer(result={}, status={"time": 1}))
    book.record(ToolRow("no_call", "actions", "task"), {}, answer(result={}))
    order(book, "belt", "o2")
    assert book.orders["o2"]["visit"] == first
    book.record(KNOWLEDGE, {}, answer(refused="unavailable"))
    assert book.run is None


def test_public_rules_an_order_stays_open_until_a_receipt_or_notification_closes_it():
    book = ledger()
    order(book)
    book.record(KNOWLEDGE, {}, answer(result={}, status={"time": 10}))
    assert book.open_targets() == {"fan": 3}
    book.record(KNOWLEDGE, {}, answer(result={}, notifications=[{"event": "work_order_closed", "id": "o1", "t_end": 3}]))
    assert book.open_targets() == {}
    assert book.pending() == [{"key": "o1", "targets": ("fan",), "closed_at": 3}]


def test_public_rules_receipt_close_updates_preserve_the_known_schedule():
    book = ledger()
    order(book, open_work_orders=[{"id": "o1", "expected_close_t": 7}])
    assert book.open_targets() == {"fan": 7}
    book.record(KNOWLEDGE, {}, answer(result={}, status={"time": 8, "open_work_orders": []}))
    assert book.pending()[0]["closed_at"] == 7


def test_public_rules_a_stale_empty_order_list_does_not_close_a_new_order():
    book = ledger()
    book.record(KNOWLEDGE, {}, answer(result={}, status={"open_work_orders": []}))
    order(book)
    assert book.open_targets() == {"fan": 3}
    book.record(KNOWLEDGE, {}, answer(result={}, status={"open_work_orders": []}))
    assert book.open_targets() == {}


def test_public_rules_a_second_order_is_refused_only_until_its_close():
    book = ledger()
    order(book)
    assert book.walk().step(ORDER, {"component": "fan"}).reasons
    book.record(KNOWLEDGE, {}, answer(result={}, status={"time": 3}))
    assert not book.walk().step(ORDER, {"component": "fan"}).reasons


def test_public_rules_manual_indications_choose_the_cheapest_valid_verifying_group():
    book = ledger()
    assert book.verifying_call(("fan",)) == ("wide", 1)
    book.record(KNOWLEDGE, {}, answer(result={"failure_modes": [{"component": "fan", "channels": ["A"]}]}))
    assert book.verifying_call(("fan",)) == ("small", 1)
    book.record(KNOWLEDGE, {}, answer(result={"component": "belt", "indicating_channels": ["B"]}))
    assert not book.verifies(READ, {"sensor_group": "small"}, ("fan", "belt"))
    assert book.verifies(READ, {"sensor_group": "wide"}, ("fan", "belt"))


@pytest.mark.parametrize("value,consistent", [(0, True), (2, True), (3, False)])
def test_public_rules_verdict_uses_public_bands_and_ignores_unbanded_summaries(value, consistent):
    book = ledger()
    order(book)
    book.record(KNOWLEDGE, {}, answer(result={}, notifications=[{"event": "work_order_closed", "id": "o1", "t": 3}]))
    pending = book.pending()[0]
    rows = [{"series": "wide", "t": 3, "n": 1, "field": "A", "value": value},
            {"series": "wide", "t": 3, "n": 1, "field": "A_std", "value": 999}]
    verdict = book.verdict(pending, rows)
    assert verdict["consistent"] is consistent
    assert book.pending() == []


def test_public_rules_no_verdict_precedes_the_close_or_an_indicating_read():
    book = ledger()
    order(book)
    rows = [{"series": "wide", "t": 3, "n": 1, "field": "A", "value": 1}]
    pending = {"key": "o1", "targets": ("fan",), "closed_at": 3}
    assert book.verdict(pending, rows) is None
    book.record(KNOWLEDGE, {}, answer(result={}, notifications=[{"event": "work_order_closed", "id": "o1", "t": 3}]))
    assert book.verdict(pending, [{**rows[0], "t": 2}]) is None
    assert book.verdict(pending, [{**rows[0], "series": "small"}]) is None
    assert book.verdict(pending, [{**rows[0], "field": "A_std"}]) is None
    assert book.verdict(pending, rows)["consistent"]


def test_public_rules_record_sections_show_extent_and_paid_count():
    book = ledger({"clock_runs": False})
    serve(book, "wide", (1, 2), recorded_from=1, recorded_until=3)
    sections = book.sections(Vocabulary("machine", "machine"))
    assert sections[0][2] == [("small", 1, 3, 2), ("wide", 1, 3, 2)]
    assert sections[1][2] == ["The record stays as it is."]


def test_public_rules_finish_waits_for_a_feasible_close_and_a_verifying_read():
    book = ledger()
    book.record(COMMIT, {}, answer(result={}))
    walk = book.walk()
    walk.step(ORDER, {"component": "fan"})
    assert "close" in walk.end()[0]
    walk.step(WAIT, {"timeout": 3})
    assert "read" in walk.end()[0]
    walk.step(READ, {"sensor_group": "wide", "cycles": 1})
    assert walk.end() == []
    assert book.orders == {} and book.time == 0


def test_public_rules_finish_can_precede_an_unaffordable_verification():
    book = ledger()
    book.record(COMMIT, {}, answer(result={}, status={"budget_left": 20}))
    walk = book.walk()
    walk.step(ORDER, {"component": "fan"})
    assert walk.end() == []
    control = ledger()
    control.record(COMMIT, {}, answer(result={}))
    walk = control.walk()
    walk.step(ORDER, {"component": "fan"})
    assert walk.end()


def test_public_rules_a_read_verifies_forward_when_the_surface_serves_no_wait():
    book = ledger({"wait_served": False, "reads_take_time": False})
    serve(book, "wide", (0,), time=1, recorded_from=0, recorded_until=0)
    book.record(COMMIT, {}, answer(result={}))
    walk = book.walk()
    walk.step(ORDER, {"component": "fan"})
    assert walk.end()
    needs = walk.needs(())
    assert needs.time == 4
    cost = walk.step(READ, {"sensor_group": "wide", "cycles": 4})
    assert cost.time == 4 and cost.price == 20
    assert walk.end() == []


@pytest.mark.parametrize("recorded,wait_served,clock", [(False, True, True), (True, True, True),
                                                        (True, False, True), (True, False, False)])
def test_public_rules_completion_agrees_with_the_existing_board(recorded, wait_served, clock):
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent.situation_board import Board

    profile = facts()
    flags = {"clock_runs": clock, "reads_take_time": not recorded, "wait_served": wait_served}
    book = ledger(flags, profile=profile)
    board = Board(profile=copy.deepcopy(profile), clock_runs=clock, reads_take_time=not recorded,
                  unserved=frozenset() if wait_served else frozenset(("wait",)))
    if recorded:
        book.record(KNOWLEDGE, {}, answer(result={}, status={"time": 1, "recorded_from": 0, "recorded_until": 0}))
        board.status = {"time": 1, "recorded_from": 0, "recorded_until": 0}
    actual = book.walk().needs(("fan", "belt"))
    expected = board.completion(("fan", "belt"))
    assert (actual.price, actual.time, actual.calls) == (expected.price, expected.cycles, expected.calls)


def test_public_rules_a_wait_costs_what_the_existing_board_counts_for_it():
    """A wait step of the walk takes the cycles and the calls that the plan check of the present agent counts for the same wait
    over the same open visits (Board.wait_cycles, Board.wait_calls), for every timeout up to past the last close: one call per
    public event of a visit strictly inside the wait and the call that reaches its end."""
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent.situation_board import Board

    profile = facts()
    book = ledger(profile=profile)
    order(book)
    order(book, "belt", "o2")
    board = Board(profile=copy.deepcopy(profile))
    counts = set()
    for timeout in range(1, max(book.open_targets().values()) + 2):
        cost = book.walk().step(WAIT, {"timeout": timeout})
        end = board.wait_cycles(timeout)
        assert (cost.time, cost.calls) == (end, board.wait_calls(0, end, book._visits())), timeout
        counts.add(cost.calls)
    assert len(counts) > 1


def test_public_rules_thinking_modes_match_the_environment():
    from CausalDiagnosis.environment.Causal_Diagnosis_Environment.layers.layer_2_real_time import THINKING_MODES

    assert THINKING_CLOCKS == THINKING_MODES


def test_public_rules_an_unreachable_close_has_a_note_instead_of_a_false_wait_guard():
    book = ledger({"wait_served": False, "reads_take_time": True})
    order(book)
    walk = book.walk()
    assert walk.end() == []
    assert "cannot reach" in walk.completion_note()
    assert book.sections(Vocabulary("asset", "asset"))[-1][0] == "Repair completion"
    control = ledger()
    order(control)
    assert control.walk().completion_note() is None
    assert control.walk().end()


@pytest.mark.parametrize("left", [1, 2])
def test_public_rules_finish_guard_respects_the_remaining_step_cap(left):
    book = ledger()
    book.record(COMMIT, {}, answer(result={}, status={"time": 3, "steps_left": left}))
    book.orders["o1"] = {"id": "o1", "component": "fan", "created_t": 0, "status": "closed",
                         "closed_t": 3, "expected_close_t": 3, "visit": 1}
    assert bool(book.walk().end()) is (left == 2)


def test_public_rules_recorded_verification_starts_after_the_close_enters_the_record():
    book = ledger({"reads_take_time": False})
    book.record(COMMIT, {}, answer(result={}, status={"time": 3, "recorded_from": 0, "recorded_until": 2}))
    book.orders["o1"] = {"id": "o1", "component": "fan", "created_t": 0, "status": "closed",
                         "closed_t": 3, "expected_close_t": 3, "visit": 1}
    walk = book.walk()
    walk.step(READ, {"sensor_group": "wide", "cycles": 1})
    assert walk.end()
    walk.step(WAIT, {"timeout": 1})
    walk.step(READ, {"sensor_group": "wide", "cycles": 1})
    assert walk.end() == []


@pytest.mark.parametrize("reverse", [False, True])
def test_public_rules_close_estimates_match_the_engine_for_every_registered_recorded_asset(reverse):
    from CausalDiagnosis.datasets.dataset_loader import dataset_packages
    from CausalDiagnosis.datasets.dataset_loader.profile_registry import get_profile
    from CausalDiagnosis.environment.Causal_Diagnosis_Environment.layers.layer_4_repair_rules import schedule_orders

    checked = []
    for asset in dataset_packages.asset_ids():
        profile = get_profile(asset)
        if profile.evidence_kind != "recorded_levels":
            continue
        config = profile.default_config()
        components = list(config.components)[::(-1 if reverse else 1)]
        public = {"components": list(config.components), "durations": copy.deepcopy(config.durations),
                  "processes": {"priority": dict(config.priority)}}
        book = ledger(profile=public)
        for index, component in enumerate(components):
            order(book, component, f"order{index}")
        expected = {components[index]: close for index, _start, close in schedule_orders(
            config, [(component, "standard", 0) for component in components])}
        assert book.open_targets() == expected, asset
        checked.append(asset)
    assert checked


def test_public_rules_the_served_bands_judge_healthy_and_faulty_recordings_for_every_recorded_asset():
    from CausalDiagnosis.datasets.dataset_loader import dataset_packages, evidence_source
    from CausalDiagnosis.datasets.dataset_loader.profile_registry import get_profile
    from CausalDiagnosis.environment.Causal_Diagnosis_Environment.environment_factory import load_world, default_facts_path
    from CausalDiagnosis.utils.public_rules.recorded_levels import channels_outside

    checked = []
    for asset in dataset_packages.asset_ids():
        profile = get_profile(asset)
        if profile.evidence_kind != "recorded_levels":
            continue
        config = profile.default_config()
        records, blocks = load_world(asset, str(default_facts_path(config)))
        source = evidence_source.RecordingSource(profile, records, blocks)
        book = ledger(profile={"normal_ranges": source.normal_ranges})
        for spec in profile.observation_kinds.values():
            for combination, block in source.blocks.items():
                observed = {not channels_outside(book.ranges(), source.served_values(index, tuple(spec["channels"])))
                            for index in block[:evidence_source.BLOCK_CAP]}
                assert observed == {combination == profile.healthy_state()}, (asset, combination)
        checked.append(asset)
    assert checked
