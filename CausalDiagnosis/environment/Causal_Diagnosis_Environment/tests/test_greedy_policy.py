"""The per-tier classifiers of the greedy policy (CausalDiagnosis/environment/reference_policies/tier_classifiers.py): the linear algebra, the stratified
folds, the cross-fit, the observation model, the information gain, the lookup keyed by served values, and the features,
which are the served statistics alone, and the threshold at which the policy commits."""
import dataclasses
import random
from pathlib import Path

import pytest

from CausalDiagnosis.environment.reference_policies.tier_classifiers import (COMBOS, N_FOLDS, PROFILE, SERVED_SUFFIXES, TIERS, TierClassifiers,
                                    cross_fitted_predictions, lda_fit, lda_predict, scatter, solve_spd, stratified_folds)
from CausalDiagnosis.datasets.dataset_loader.recordings import public_name
from CausalDiagnosis.datasets.tests.conftest import tiny, tiny_data  # noqa: F401
from CausalDiagnosis.datasets.hyd_1.hyd_1_tables import COMPONENTS, LEVELS, TIER_SENSORS, build_blocks, default_facts_path, group_features, load_cycles
from CausalDiagnosis.environment.reference_policies.greedy_policy import ServedClassifiers, expected_information_gain
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.env import served_values

if not Path(default_facts_path()).exists():
    pytest.skip("no data file in this clone, as ASSETS_WITHOUT_DATA=1 states", allow_module_level=True)

CYCLES = load_cycles(default_facts_path())
BLOCKS = build_blocks(CYCLES)
BY_INDEX = {c.index: c for c in CYCLES}
CLF = TierClassifiers(CYCLES, BLOCKS)
FOLD_SEEDS = tuple(range(10))  # the seeds under which the stratified folds are checked


def served_features(cycle, tier):
    return group_features(cycle, TIER_SENSORS[tier], SERVED_SUFFIXES)


def test_linear_algebra_and_lda_on_hand_computed_cases():
    assert all(abs(a - b) < 1e-12 for a, b in zip(solve_spd([[4.0, 2.0], [2.0, 3.0]], [[2.0, 1.0]])[0], [0.5, 0.0]))
    rows = [[-1.0], [-1.2], [-0.8], [1.0], [1.2], [0.8]]
    model = lda_fit(scatter(rows), [[-3.0], [3.0]], [3, 3])
    assert [lda_predict(model, [v]) for v in (-0.3, 0.3, -5.0, 5.0)] == [0, 1, 0, 1]


def test_stratified_folds_put_every_level_in_every_training_set():
    for n_folds in (2, 4, N_FOLDS):
        size = len(COMBOS) // n_folds
        for seed in FOLD_SEEDS:
            fold = stratified_folds(n_folds, seed)
            assert set(fold) == set(COMBOS)
            assert [sum(1 for c in COMBOS if fold[c] == f) for f in range(n_folds)] == [size] * n_folds
            for f in range(n_folds):
                for j, comp in enumerate(COMPONENTS):
                    assert {c[j] for c in COMBOS if fold[c] != f} == set(LEVELS[comp]), (n_folds, seed, f, comp)
                    for level in LEVELS[comp]:  # stratified: every level within 2 of its share of a fold
                        assert abs(sum(1 for c in COMBOS if fold[c] == f and c[j] == level) - size / len(LEVELS[comp])) <= 2
    assert CLF.fold == stratified_folds(N_FOLDS, 0) != stratified_folds(N_FOLDS, 1)


def test_cross_fitting_refuses_a_split_whose_training_set_lacks_a_level():
    by_sorted_index = {combo: h % 4 for h, combo in enumerate(COMBOS)}  # one accumulator level per fold
    with pytest.raises(ValueError, match="accumulator"):
        cross_fitted_predictions(CLF.features[1], CLF.cycle_combo, by_sorted_index)


def test_held_out_predictions_come_from_classifiers_fitted_without_the_fold():
    for tier, fold in ((1, 0), (3, 5)):
        train = [BY_INDEX[i] for combo in COMBOS if CLF.fold[combo] != fold for i in BLOCKS[combo]]
        test = [BY_INDEX[i] for combo in COMBOS if CLF.fold[combo] == fold for i in BLOCKS[combo]]
        names = sorted(served_features(train[0], tier))
        rows = [[served_features(c, tier)[n] for n in names] for c in train]
        for j, comp in enumerate(COMPONENTS):
            k = len(LEVELS[comp])
            sums, counts = [[0.0] * len(names) for _ in range(k)], [0] * k
            for c, r in zip(train, rows):
                level = LEVELS[comp].index(c.combo[j])
                counts[level] += 1
                sums[level] = [a + b for a, b in zip(sums[level], r)]
            model = lda_fit(scatter(rows), sums, counts)
            for c in test:
                features = served_features(c, tier)
                assert lda_predict(model, [features[n] for n in names]) == CLF.predicted[tier][c.index][j]


def test_observation_model_excludes_the_hypothesis_own_block():
    tier, j = 3, COMPONENTS.index("valve")
    for h in (5, 70, 140):
        level = COMBOS[h][j]
        counts = [0] * len(LEVELS["valve"])
        for combo, idx in BLOCKS.items():
            if combo[j] == level and combo != COMBOS[h]:
                for i in idx:
                    counts[CLF.predicted[tier][i][j]] += 1
        expected = [(c + 1) / (sum(counts) + len(counts)) for c in counts]
        assert all(abs(a - b) < 1e-12 for a, b in zip(CLF.base[tier][j][h], expected))
    for t in TIERS:
        for j in range(len(COMPONENTS)):
            assert all(abs(sum(row) - 1.0) < 1e-12 for row in CLF.base[t][j]) and CLF.alpha[t][j] > 0


def test_expected_information_gain_is_bounded_by_the_belief_entropy():
    belief = [0.25] * 4
    certain = [[[1.0 if o == h else 0.0 for o in range(4)]] for h in range(4)]
    assert abs(expected_information_gain(belief, certain) - 2.0) < 1e-12
    assert abs(expected_information_gain(belief, [[[1 / 3] * 3] for _ in range(4)])) < 1e-12
    rng = random.Random(0)
    noisy = []
    for _ in range(4):
        w = [rng.random() for _ in range(5)]
        noisy.append([[x / sum(w) for x in w]])
    assert 0.0 <= expected_information_gain(belief, noisy) <= 2.0


def test_served_values_key_every_held_out_prediction_without_collisions():
    served = ServedClassifiers(CLF, CYCLES)
    for tier in TIERS:
        assert len(served.lookup[tier]) == len(CLF.predicted[tier])
        cycle = BY_INDEX[next(iter(CLF.predicted[tier]))]
        assert served.predict(tier, served_values(cycle, TIER_SENSORS[tier])) == CLF.predicted[tier][cycle.index]
    with pytest.raises(KeyError):
        served.predict(1, {"not": "served"})


def test_the_classifiers_read_only_the_statistics_that_a_reading_serves():
    """The features of a tier are the fields of a reading of its channels, the channels times the served statistics, so the
    policy never decides on a recorded statistic that no agent sees: shuffling every other recorded statistic across the
    cycles leaves every held-out prediction as it was."""
    for tier, count in zip(TIERS, (12, 18, 34)):
        names = CLF.feature_names[tier]
        assert {public_name(n, PROFILE) for n in names} == set(served_values(CYCLES[0], TIER_SENSORS[tier]))
        assert len(names) == len(TIER_SENSORS[tier]) * len(PROFILE.statistics["served"]) == count
        assert all(len(row) == count for row in CLF.features[tier].values())
    withheld = sorted(set(CYCLES[0].features) - {n for t in TIERS for n in CLF.feature_names[t]})
    assert withheld
    rng = random.Random(0)
    shuffled = {n: rng.sample([c.features[n] for c in CYCLES], len(CYCLES)) for n in withheld}
    cycles = [dataclasses.replace(c, features={**c.features, **{n: shuffled[n][k] for n in withheld}}) for k, c in enumerate(CYCLES)]
    assert TierClassifiers(cycles, BLOCKS).predicted == CLF.predicted


def test_commit_threshold_is_the_function_of_e11_on_the_prices_of_the_episode(monkeypatch, tiny):
    """On a row priced in money the greedy reference submits at E11 on the prices of its episode, 1 - C_t / (C_u + C_d), with C_t
    the cheapest affordable read, C_u the cheapest work order (part and repair charge) and C_d the misdiagnosis price, read here
    from the prices of the default row, the price table full_tier_high and the tiny asset, for every set of affordable groups.
    In episodes of the two priced rows of the rig every read is bought below the threshold of its step, computed on the prices of
    the episode, and a submission below it comes where no affordable group gains. On the free base row, whose cost unit is calls,
    the rule is not evaluated."""
    from itertools import combinations

    from CausalDiagnosis.environment.Causal_Diagnosis_Environment.env import HydraulicRigEnv
    from CausalDiagnosis.environment.Causal_Diagnosis_Environment.episode_config import EpisodeConfig
    from CausalDiagnosis.environment.reference_policies import greedy_policy
    from CausalDiagnosis.environment.reference_policies.policies import run_episode
    from CausalDiagnosis.experiments.episode_runners.run_configuration import apply_price_table, load_config, load_price_table
    from CausalDiagnosis.utils.public_rules.decision_threshold import one_component_threshold

    priced = {"default": EpisodeConfig(), "full_tier_high": apply_price_table(EpisodeConfig(), load_price_table("full_tier_high"))}
    for prices in [config.prices for config in priced.values()] + [tiny.default_config().prices]:
        cheapest_order = min(prices["parts"].values()) + prices["repair_charge"]
        for k in range(1, len(prices["read"]) + 1):
            for affordable in combinations(sorted(prices["read"]), k):
                c_t = min(prices["read"][g] for g in affordable)
                assert greedy_policy.commit_threshold(prices, list(affordable)) == one_component_threshold(c_t, cheapest_order, prices["misdiagnosis"])
    real, served, asked = greedy_policy.commit_threshold, ServedClassifiers(CLF, CYCLES), []

    def spy(prices, affordable):
        asked.append((prices, list(affordable), real(prices, affordable)))
        return asked[-1][2]

    class Watched(greedy_policy.GreedyPolicy):
        def _investigate(self, obs):
            before = len(asked)
            action = super()._investigate(obs)
            calls = asked[before:]
            gains = [greedy_policy.expected_information_gain(self.belief, self._next_rows(self.tier_of_group[g])) for g in calls[0][1]] if calls else []
            steps.append((max(self.belief), calls, action["type"], gains))
            return action

    monkeypatch.setattr(greedy_policy, "commit_threshold", spy)
    for name, config in priced.items():
        env = HydraulicRigEnv(CYCLES, BLOCKS, config)
        for seed in range(4):
            steps = []
            run_episode(env, Watched(served), seed)
            assert steps[-1][2] == "submit_diagnosis" and all(kind == "read_sensors" for _top, _calls, kind, _gains in steps[:-1]), (name, seed)
            for top, calls, kind, gains in steps:
                assert all(prices == config.prices for prices, _affordable, _threshold in calls), (name, seed)
                if kind == "read_sensors":
                    assert len(calls) == 1 and top < calls[0][2], (name, seed, top, calls)
                elif calls:
                    assert top >= calls[0][2] or max(gains) <= 0, (name, seed, top, calls, gains)
    monkeypatch.setattr(greedy_policy, "commit_threshold", lambda *args: pytest.fail("the threshold was evaluated on a row priced in calls"))
    _name, base = load_config("base")
    assert base.cost_unit() == "calls"
    env = HydraulicRigEnv(CYCLES, BLOCKS, base)
    for seed in range(4):
        log = run_episode(env, greedy_policy.GreedyPolicy(served), seed)
        assert any(e["event"] == "read" for e in log) and any(e["event"] == "submit_diagnosis" for e in log)
