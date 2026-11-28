"""The declaration columns of AGENTS and STRATA (tables_from_runs/declaration_cells.py): the reward and the success with the credit of a
declaration at zero, read from the cells of scores.csv alone, and the coverage and the Top-1 of a predictor that abstains by declaring.
Every episode of these tests is made up here, each on a block of its own, and no recorded value enters."""
import pytest

from CausalDiagnosis.evaluation.metrics.table_statistics import cluster_bootstrap, cluster_proportion, ratio
from CausalDiagnosis.evaluation.result_tables import tables_from_runs as aggregate
from CausalDiagnosis.evaluation.result_tables.tests.test_tables_from_runs import _logged, _row, _run, _start
from CausalDiagnosis.experiments.table_definitions import registered_analysis as registered

ZERO_CREDIT_COLUMNS = ("reward_zero_credit", "success_zero_credit", "selective_coverage", "selective_top1")
# seed: (pass, top-1 right, declared, declaration correct, provenance holds, separable, reward, what the log holds of the answer)
EPISODES = {
    0: (True, True, False, False, True, True, 0.9, "submit_diagnosis"),
    1: (True, True, False, False, True, True, 0.8, "submit_diagnosis"),
    2: (False, False, False, False, True, True, -0.1, "submit_diagnosis"),  # a wrong diagnosis
    3: (False, False, True, True, True, False, 0.4, "declare_insufficient_evidence"),  # the outcome term is the credit
    4: (False, False, True, False, True, False, -0.1, "declare_insufficient_evidence"),  # a declaration that is not correct
    5: (False, False, False, False, True, False, -0.2, None),  # neither a diagnosis nor a declaration
    6: (False, False, True, True, False, False, -0.05, "declare_insufficient_evidence"),  # correct, but the cited evidence does not hold
}


def _credit():
    return registered.reward_numbers()["declaration_credit"]


def _declaring_runs(runs, hidden=True):
    rows = []
    for seed, (passed, right, declared, correct, provenance, separable, reward, _answer) in EPISODES.items():
        rows.append(_row(seed, agent="plan_execute_m", block=_start(seed), diagnosis_all_correct=right, abstained=declared, abstention_correct=correct,
                         provenance_ok=provenance, separable=separable, reward=reward, success=passed or correct, **{"pass": passed}))
    run = _run(runs, "row", rows, hidden=hidden)
    if hidden:
        for seed, answer in ((s, e[-1]) for s, e in EPISODES.items()):
            if answer:
                _logged(run, [seed], answer)
    return run


def _tables(tmp_path, hidden=True):
    runs = tmp_path / "runs"
    _declaring_runs(runs, hidden)
    return {t.id: rows for t, rows in aggregate.aggregate(runs, tmp_path / "out", resamples=50, fraction="1")}


def test_the_reward_loses_the_credit_exactly_where_its_outcome_term_came_from_a_declaration_and_the_success_is_the_pass(tmp_path):
    """Seed 3 declares correctly with its cited evidence holding and is no pass, so its outcome term was the credit and the reward
    less the credit remains. A good pass keeps its reward, as do a wrong answer, a declaration that is not correct and a correct
    declaration whose cited evidence does not hold, whose outcome term was zero. An episode with no reward has none at zero credit."""
    runs = tmp_path / "runs"
    _declaring_runs(runs)
    _run(runs, "unrewarded", [_row(0, agent="plan_execute_m", block=_start(9), reward="")])
    episodes = aggregate.add_derived_fields(aggregate.load_episodes(runs))
    by_seed = {(e["run"], int(e["seed"])): e for e in episodes}
    zero = [by_seed[("row", seed)]["reward_zero_credit"] for seed in EPISODES]
    assert zero == [pytest.approx(v) for v in (0.9, 0.8, -0.1, 0.4 - _credit(), -0.1, -0.2, -0.05)]
    assert by_seed[("unrewarded", 0)]["reward_zero_credit"] == ""
    assert [by_seed[("row", seed)]["success_zero_credit"] for seed in EPISODES] == [passed for passed, *_ in EPISODES.values()]
    assert by_seed[("row", 3)]["success"] == "True" and by_seed[("row", 3)]["success_zero_credit"] is False


def test_the_columns_count_an_unscored_episode_as_the_reward_and_the_pass_do():
    """An unscored played episode reads zero on the reward and as a failure on the success, so a comparison of the registered column and
    its zero credit column counts the same episodes, and a scored episode whose cost over the oracle is unknown has no reward in either."""
    rules = aggregate.OUTCOME_COUNTING
    assert (rules["reward_zero_credit"], rules["success_zero_credit"], rules["selective_coverage"], rules["diagnosed"]) == ("zero", "failure", "left out", "derived")
    unscored = {"mode": "gym", "pass": "", "error": "verifier: RuntimeError"}
    assert [aggregate.value(unscored, m) for m in ("reward", "reward_zero_credit", "success", "success_zero_credit")] == [0.0] * 4
    assert [aggregate.value(unscored, m) for m in ("selective_coverage", "diagnosed")] == [None, None]
    scored = {"mode": "gym", "pass": "true", "reward": ""}
    assert aggregate.value(scored, "reward") is None and aggregate.value(scored, "reward_zero_credit") is None
    assert aggregate.value({"mode": "static"}, "reward_zero_credit") is None and aggregate.value({"mode": "static"}, "success_zero_credit") is None


def test_agents_prints_the_four_columns_beside_the_registered_cells_with_the_intervals_of_those_cells(tmp_path):
    """On seven episodes, each its own block. The registered success credits seeds 0, 1, 3 and 6, 4 of 7, and the success at zero credit
    is the pass of seeds 0 and 1. The reward at zero credit is the mean of the seven rewards less the credit of seed 3, over seven.
    Four episodes did not declare, a coverage of 4 of 7. Three wrote a diagnosis and two of them are right, so the selective Top-1
    is 2 of 3 with the count 3, where the Top-1 of the row is 2 of 7."""
    [row] = _tables(tmp_path)["AGENTS"]
    rewards = [e[6] for e in EPISODES.values()]
    mean_zero = (sum(rewards) - _credit()) / 7
    assert (row["success"], row["success_zero_credit"], row["success_zero_credit_n"]) == (aggregate._r(4 / 7), aggregate._r(2 / 7), 7)
    assert (row["reward"], row["reward_zero_credit"], row["reward_zero_credit_n"]) == (aggregate._r(sum(rewards) / 7), aggregate._r(mean_zero), 7)
    assert (row["selective_coverage"], row["selective_coverage_n"], row["abstained"]) == (aggregate._r(4 / 7), 7, aggregate._r(3 / 7))
    assert (row["selective_top1"], row["selective_top1_n"], row["diagnosis_all_correct"]) == (aggregate._r(2 / 3), 3, aggregate._r(2 / 7))
    clusters = [_start(s) for s in EPISODES]
    covered = cluster_proportion([not e[2] for e in EPISODES.values()], clusters, resamples=50, seed=0)
    assert (row["selective_coverage_low"], row["selective_coverage_high"]) == (round(covered["low"], 6), round(covered["high"], 6))
    top1 = cluster_bootstrap([[float(e[1]), float(e[-1] == "submit_diagnosis")] for e in EPISODES.values()], clusters, ratio, 50, 0)
    assert (row["selective_top1_low"], row["selective_top1_high"], row["selective_top1_se"]) == (aggregate._r(top1["low"]), aggregate._r(top1["high"]), aggregate._r(top1["se"]))
    for column in ZERO_CREDIT_COLUMNS:
        assert row[f"{column}_low"] != "" and row[f"{column}_low"] <= row[column] <= row[f"{column}_high"], column


def test_strata_prints_the_four_columns_per_stratum_and_leaves_a_stratum_without_episodes_empty(tmp_path):
    """The separable stratum holds seeds 0 to 2, which all answered, two of three diagnoses right. The inseparable stratum holds seeds 3
    to 6, where the reward at zero credit loses the credit of seed 3, no episode passes, one of four did not declare, and nobody wrote
    a diagnosis, so the selective Top-1 is empty with the count zero. No scheduled drop was logged, so the deterioration stratum is empty."""
    strata = {r["stratum"]: r for r in _tables(tmp_path)["STRATA"]}
    separable, inseparable, empty = strata["separable"], strata["inseparable"], strata["deterioration"]
    assert (separable["selective_coverage"], separable["selective_top1"], separable["selective_top1_n"]) == (1.0, aggregate._r(2 / 3), 3)
    assert separable["reward_zero_credit"] == aggregate._r((0.9 + 0.8 - 0.1) / 3) and separable["success_zero_credit"] == aggregate._r(2 / 3)
    assert inseparable["reward_zero_credit"] == aggregate._r((0.4 - _credit() - 0.1 - 0.2 - 0.05) / 4)
    assert (inseparable["success_zero_credit"], inseparable["success"], inseparable["selective_coverage"]) == (0.0, aggregate._r(2 / 4), 0.25)
    assert (inseparable["selective_top1"], inseparable["selective_top1_n"]) == ("", 0)
    assert [empty[c] for c in ZERO_CREDIT_COLUMNS] == [""] * 4 and (empty["n"], empty["selective_top1_n"], empty["reward_zero_credit_n"]) == (0, 0, 0)


def test_a_run_without_a_hidden_log_has_no_diagnosis_to_count_and_keeps_the_other_cells(tmp_path):
    """The write of a diagnosis cannot be told from none without the hidden log, as for diagnosis_wrong, so the selective Top-1 stays
    empty with the count zero, while the cells that read scores.csv alone stand."""
    [row] = _tables(tmp_path, hidden=False)["AGENTS"]
    assert (row["selective_top1"], row["selective_top1_n"]) == ("", 0)
    assert (row["reward_zero_credit_n"], row["success_zero_credit"], row["selective_coverage"]) == (7, aggregate._r(2 / 7), aggregate._r(4 / 7))


def test_the_columns_stand_in_agents_and_strata_alone_and_carry_no_difference_p_value_or_holm_cell():
    """The columns are descriptive: no table pairs them, and no column beside them holds a difference, a p value or a Holm cell."""
    holders = {t.id: [c for c in t.columns if "zero_credit" in c or c.startswith(("selective_coverage", "selective_top1"))] for t in aggregate.tables()}
    assert {table for table, found in holders.items() if found} == {"AGENTS", "STRATA"}
    for table in ("AGENTS", "STRATA"):
        assert holders[table] == aggregate.with_standard_errors(aggregate.declaration_cells.COLUMNS)
        assert not [c for c in holders[table] if c.endswith(("_diff", "_p", "_holm_p", "_reject"))]


def test_the_registered_file_names_the_sensitivity_beside_h2_prime_and_it_decides_nothing():
    family = registered.family("h2_prime")
    assert all(name in family["sensitivity"] for name in ("reward_zero_credit", "success_zero_credit", "no test", "no Holm family"))
    assert (registered.size("h2_prime"), tuple(registered.measures("h2_prime"))) == (6, ("pass", "reward"))
