"""The precision of the confirmation of a repair (CausalDiagnosis/docs/metrics.md, the card on it): the share of the plans whose replayed
answer of verify_outcome is confirmed whose predicted combination is the truth at the verifying reading. The made-up plans are measured
by prediction_measures from answers whose keys are set here, so that the cell, the false alarm rate and the miss rate read one answer."""
from CausalDiagnosis.evaluation.metrics import mcp_metrics
from CausalDiagnosis.evaluation.metrics.tests.test_mcp_metrics import START, VERIFIED, _episode, _priced_episode, combo, needs_servers, played  # noqa: F401  played is a fixture
from CausalDiagnosis.evaluation.result_tables import tables_from_runs as aggregate
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.tool_result_schemas import OutcomeVerification

# the replayed answers of five plans acted on, every one consistent and every one but the third predicting the healthy combination
# that the asset holds at the verifying reading, so the plan with START predicted is wrong
ANSWERS = {
    "right_confirmed": {**VERIFIED, "confirmed": True},
    "wrong_confirmed": {**VERIFIED, "confirmed": True, "predicted_combination": combo(START)},
    "right_unconfirmed": {**VERIFIED, "confirmed": False},
    "right_without_the_key": VERIFIED,  # the answer carries no key confirmed
    "right_no_confirmation": {**VERIFIED, "confirmed": None},  # the key stands and is empty, as for a plan that repairs no component
}


def _plans(answers):
    """The plans that one visit acting on a plan per answer gets from prediction_measures, by the name of the answer."""
    log, released, predictions, visit = _priced_episode()
    records = [{**predictions[0], "id": f"pred/{name}"} for name in answers]
    visit = visit._replace(predictions=tuple(record["id"] for record in records))
    measured = mcp_metrics.prediction_measures([visit], log, released, records, {f"pred/{name}": answer for name, answer in answers.items()},
                                               {"diagnosis_all_correct": True, "cost_oracle": 50}, mcp_metrics.asset_truth(log))
    return {plan["id"].removeprefix("pred/"): plan for plan in measured}


def test_a_plan_records_the_confirmation_of_the_answer_that_its_verdict_comes_from_and_none_for_an_answer_without_the_key():
    plans = _plans(ANSWERS)
    assert {name: plan["predicted_right"] for name, plan in plans.items()} == {name: name != "wrong_confirmed" for name in ANSWERS}
    for name, answer in ANSWERS.items():
        assert plans[name]["verdict_consistent"] is bool(answer["consistent"])
        assert plans[name].get("verdict_confirmed") == answer.get("confirmed")
    assert "verdict_confirmed" not in plans["right_without_the_key"] and plans["right_no_confirmation"]["verdict_confirmed"] is None


def test_the_precision_is_the_share_of_the_confirmed_plans_that_are_right_and_the_error_rates_read_the_same_answers():
    """Of two confirmed plans one is right, a precision of one half over the count two. The plans that are not confirmed, an answer
    without the key and an answer with no confirmation enter no part of it. The false alarm rate counts the right plans whose verdict
    is inconsistent, none of the four, and the miss rate the wrong plans whose verdict is consistent, the one plan."""
    plans = list(_plans(ANSWERS).values())
    cells = mcp_metrics.row_cells([{"block": "[0]", "pass": True, "mcp": {"plans": plans}}], resamples=20, seed=0)
    assert (cells["confirmation_precision"], cells["confirmation_precision_n"]) == (0.5, 2)
    assert (cells["false_alarm"], cells["false_alarm_n"], cells["miss"], cells["miss_n"]) == (0.0, 4, 1.0, 1)
    refuted = [{**plan, "verdict_consistent": False} if plan["id"] == "pred/right_unconfirmed" else plan for plan in plans]
    again = mcp_metrics.row_cells([{"block": "[0]", "pass": True, "mcp": {"plans": refuted}}], resamples=20, seed=0)
    assert (again["false_alarm"], again["confirmation_precision"]) == (0.25, 0.5)


def test_the_cell_is_empty_without_a_confirmed_plan_and_the_table_mcp_prints_it_with_its_interval():
    unconfirmed = list(_plans({"right_without_the_key": VERIFIED, "right_unconfirmed": ANSWERS["right_unconfirmed"]}).values())
    cells = mcp_metrics.row_cells([{"block": "[0]", "pass": True, "mcp": {"plans": unconfirmed}}], resamples=20, seed=0)
    assert (cells["confirmation_precision"], cells["confirmation_precision_n"]) == ("", 0)
    episodes = [_episode("causal_m", True, seed, 1.0, {"plans": list(_plans(ANSWERS).values())}) for seed in range(3)]
    [row] = aggregate.table_mcp(episodes, {"resamples": 50, "seed": 0})
    assert (row["confirmation_precision"], row["confirmation_precision_n"]) == (0.5, 6)
    assert row["confirmation_precision_low"] <= 0.5 <= row["confirmation_precision_high"]
    assert all(f"confirmation_precision{part}" in aggregate.with_standard_errors(aggregate.MCP_COLUMNS) for part in ("", "_low", "_high", "_se", "_n"))


def test_the_key_that_the_cell_reads_is_a_field_of_the_answer_of_the_server():
    """The cell reads the key confirmed of the replayed answer, which the schema of the answer names, so a rename there would leave the
    cell empty without a failure of its own."""
    assert "confirmed" in OutcomeVerification.model_fields and "confirmation_precision" in mcp_metrics.CELLS
    assert mcp_metrics.CELLS.index("confirmation_precision") == mcp_metrics.CELLS.index("miss") + 1


@needs_servers
def test_the_replay_of_the_check_over_a_played_episode_returns_answers_that_carry_the_key_the_cell_reads(played):
    """verdicts() replays verify_outcome of the server over the released evidence of an episode played through the real servers, with
    the fits that leave out its start, and each answer it returns holds the key confirmed beside consistent, whatever its status, so
    the confirmation reaches a plan row from the answers of the server and not from made-up ones alone."""
    ep, _log, ranking, planned, start = played["priced"]
    cited = [ranking["branches"][planned]["repair_plan"]["plan_prediction_id"]]
    answers, digest = mcp_metrics.verdicts(ep, start, "joint", cited)
    assert digest and list(answers) == cited
    assert all({"confirmed", "consistent", "status"} <= set(answer) for answer in answers.values())
