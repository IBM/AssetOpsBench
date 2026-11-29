"""The grouping of the covariances (offline/covariance_grouping.py, episode_fit.group_tables): every hypothesis's grouped
covariances leave its own block out, or the second block, and reproduce the centred sample covariances of fresh fits; the
candidates are the pooled form and one per component and weight of the grid on two assets, and the weight moves the score; the
pooled form and the weight one give the fits of no grouping, the weight zero the grouped tables and every weight the mix, and E3
reads the grouped within covariance of the healthy combination; the start's block moves no grouped part while another block
moves them; the guard multiple is the one-sided quantile of the declared level; a planted structure is recovered over seeds; a
start whose covariances under the chosen grouping are singular takes the pooled form; the score of a record is the filter's
belief. No test states a value computed from the rig data."""
import math
from statistics import NormalDist

import numpy as np
import pytest

from CausalDiagnosis.datasets.dataset_loader.evidence_source import block_cap
from CausalDiagnosis.datasets.tests.conftest import tiny, tiny_data  # noqa: F401
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP import effect_model as em
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.asset_view import asset_view
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.advice.conformal_intervals import DEFAULT_ALPHA, one_sided_quantile
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.offline import covariance_grouping as cg
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.tests.test_belief_at_one_cycle import SPACE
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.tests.test_clean_fits import PAIRS, START, moved, needs_facts
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.tests.test_effect_model import synthetic_blocks
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.tests.test_model_form import SMALL

COMPONENT = 0


def blocks_of(seed):
    return synthetic_blocks(np.random.default_rng(seed), uneven=True, pairs=PAIRS)[1]


def test_the_grouped_covariances_leave_the_hypothesis_s_own_block_out_and_equal_those_of_fresh_fits():
    blocks = blocks_of(0)
    recorded = em.RecordedBlocks(SPACE, blocks)
    within, block = em.group_tables(recorded, PAIRS, START, COMPONENT)
    pool = [h for h in SPACE.combinations if h in blocks and h != START]
    design = em.design_matrix(SPACE, pool, PAIRS)
    means = np.array([np.asarray(blocks[h]).mean(axis=0) for h in pool])
    counts = np.array([len(blocks[h]) for h in pool], dtype=float)
    h = pool[7]
    members = [p for p, g in enumerate(pool) if g[COMPONENT] == h[COMPONENT] and g != h]
    deviations = np.concatenate([np.asarray(blocks[pool[p]]) - means[p] for p in members])
    assert np.allclose(within[SPACE.combo_index[h]], deviations.T @ deviations / (len(deviations) - len(members)))
    misfits = []
    for p in members:
        keep = [q for q in range(len(pool)) if q not in (p, pool.index(h))]
        beta = em.weighted_fit(design[keep], means[keep], counts[keep])
        misfits.append(means[p] - design[p] @ beta)
    assert np.allclose(block[SPACE.combo_index[h]], np.cov(np.array(misfits).T))
    with_own = [p for p, g in enumerate(pool) if g[COMPONENT] == h[COMPONENT]]
    deviations_own = np.concatenate([np.asarray(blocks[pool[p]]) - means[p] for p in with_own])
    assert not np.allclose(within[SPACE.combo_index[h]], deviations_own.T @ deviations_own / (len(deviations_own) - len(with_own)))


def test_candidates_are_the_pooled_form_and_one_per_component_and_weight(tiny):
    """The grid holds the thirteen weights of the per-start weight choice as models.json format 9 recorded them in
    form.grouping.weights, so that a change of the grid, which moves the selections of models.json, changes this test. On the
    rig and on the tiny asset the candidates are the pooled form first, so that it wins a tie, then every component at every
    weight of the grid, and a score row holds one score per candidate, in which the scores of one component differ across the
    weights."""
    assert cg.GRID == (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    tiny_space = em.EffectSpace.from_view(asset_view(tiny.asset_id))
    assert len(tiny_space.components) != len(SPACE.components)
    for space in (SPACE, tiny_space):
        assert cg.candidates(space) == [None, *((k, w) for k in range(len(space.components)) for w in cg.GRID)]
        assert len(cg.candidates(space)) == 1 + len(space.components) * len(cg.GRID)
    blocks = planted_blocks(tiny_space, 0)
    start = tiny_space.combinations[0]
    row = cg.start_scores(em.RecordedBlocks(tiny_space, blocks), [], em.DEFAULT_COVARIANCE, start, [blocks[start][:6]])
    assert len(row) == len(cg.candidates(tiny_space)) and all(math.isfinite(s) for s in row)
    weights = len(cg.GRID)
    assert all(len(set(row[1 + k * weights:1 + (k + 1) * weights])) > 1 for k in range(len(tiny_space.components)))


def test_the_pooled_form_and_the_weight_one_give_the_former_fits_the_weight_zero_the_grouped_tables_and_e3_reads_the_grouped_healthy_covariance():
    """The pooled form and the weight one leave the fits of no grouping, the weight zero replaces both covariances of every
    hypothesis by the grouped tables, and every weight of the grid gives the mix (1 - w) * grouped + w * pooled exactly."""
    recorded = em.RecordedBlocks(SPACE, blocks_of(1))
    former = em.fit_episode(recorded, PAIRS, START, 0, 0).effect
    for grouping in (None, (COMPONENT, 1.0)):
        effect = em.fit_episode(recorded, PAIRS, START, 0, 0, grouping=grouping).effect
        assert np.array_equal(effect.sigma_within, former.sigma_within) and np.array_equal(effect.sigma_block, former.sigma_block)
    within, block = em.group_tables(recorded, PAIRS, START, COMPONENT)
    zero = em.fit_episode(recorded, PAIRS, START, 0, 0, grouping=(COMPONENT, 0.0)).effect
    assert np.array_equal(zero.sigma_within, within) and np.array_equal(zero.sigma_block, block)
    for weight in cg.GRID:
        mixed = em.fit_episode(recorded, PAIRS, START, 0, 0, grouping=(COMPONENT, weight)).effect
        assert np.array_equal(mixed.sigma_within, (1 - weight) * within + weight * former.sigma_within), weight
        assert np.array_equal(mixed.sigma_block, (1 - weight) * block + weight * former.sigma_block), weight
    grouped = em.fit_episode(recorded, PAIRS, START, 0, 0, grouping=(COMPONENT, 0.1)).effect
    healthy = SPACE.combo_index[SPACE.healthy_combination]
    assert not np.array_equal(grouped.sigma_within, former.sigma_within)
    assert np.array_equal(grouped.healthy_scale, np.sqrt(np.diag(grouped.sigma_within[healthy])))


def test_the_start_s_block_moves_no_grouped_part_and_another_block_moves_them():
    blocks = blocks_of(2)

    def tables(changed):
        return em.group_tables(em.RecordedBlocks(SPACE, changed), PAIRS, START, COMPONENT)
    stored = tables(blocks)
    assert all(np.array_equal(a, b) for a, b in zip(stored, tables(moved(blocks, START))))
    assert not all(np.array_equal(a, b) for a, b in zip(stored, tables(moved(blocks, SPACE.combinations[40]))))


@needs_facts
def test_the_score_of_a_record_is_the_belief_of_the_filter():
    from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.tools.fitted_models import load_models
    from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.asset_view import asset_view, served_segments, start_sets
    from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.belief.belief_filter import Episode, Filter, Reading
    from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.offline.offline_table import released

    models, view = load_models(), asset_view()
    space, index = models.space, models.space.field_index
    development, _test = start_sets(view, models.blocks)
    for start in [tuple(s) for s in development][:2]:
        effect, block = models.without(start).effect, models.blocks[start]
        for positions in served_segments(block_cap(models.blocks))[:2]:
            readings = [Reading(n + 1, n - len(positions), "history", released(index, block[p], view.summary_fields), recorded=True) for n, p in enumerate(positions)]
            post = Filter(view, effect, Episode(0, readings, [], None), resampled=False, block=True).posterior()
            record = np.array([[released(index, block[p], view.summary_fields)[f] for f in space.fields] for p in positions])
            ll = cg.record_log_likelihoods(effect, record)
            assert np.allclose(post.probabilities, np.exp(ll - ll.max()) / np.exp(ll - ll.max()).sum(), rtol=0, atol=1e-10)


def _table(pooled, differences, worse=1.0):
    """Scores of the pooled form, a grouped candidate that differs from it by the differences, and a second grouped candidate
    worse than the pooled form by worse on every row."""
    return {r: [pooled[r], pooled[r] + d, pooled[r] - worse] for r, d in enumerate(differences)}


def _differences(rng, n, ratio):
    """n paired differences whose total is ratio standard errors of the paired total, the error as choose computes it."""
    noise = rng.normal(size=n)
    noise = (noise - noise.mean()) / noise.std(ddof=1)
    return noise + ratio / math.sqrt(n)


def test_the_guard_multiple_is_the_one_sided_quantile_of_the_declared_level():
    """The multiple is the quantile of 1 - alpha of the standard normal distribution: it round-trips through the normal
    distribution function on a grid of levels, grows as the level falls, and a level of one half or more, or outside 0 to 1, is
    refused by name. choose, with the multiple computed here from the level, takes the grouped candidate only when its gain
    exceeds that many standard errors of the paired total, at two levels, and the pooled form on a tie, on a gain within the
    multiple, with fewer than two rows, and against a candidate that cannot score some row; adding a constant to every score of
    a row changes nothing, and a smaller level never turns a pooled choice into a grouped one."""
    levels = [0.001, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.49]
    multiples = [one_sided_quantile(a) for a in levels]
    assert all(math.isclose(NormalDist().cdf(z), 1 - a, rel_tol=0, abs_tol=1e-12) for a, z in zip(levels, multiples))
    assert all(earlier > later > 0 for earlier, later in zip(multiples, multiples[1:]))
    for bad in (0.5, 0.7, 0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match="error level"):
            one_sided_quantile(bad)
    rng = np.random.default_rng(0)
    n = 30
    pooled = rng.normal(size=n)
    rows = list(range(n))
    for level in (DEFAULT_ALPHA, 2 * DEFAULT_ALPHA):
        z = one_sided_quantile(level)
        for ratio, expected in ((0.999 * z, 0), (1.001 * z, 1), (0.5 * z, 0), (3 * z, 1)):
            scores = _table(pooled, _differences(rng, n, ratio))
            index, gain, se = cg.choose(scores, rows, z)
            assert math.isclose(gain, ratio * se, rel_tol=1e-9) and index == expected, (level, ratio)
            shifted = {r: [s + 7.0 * r for s in row] for r, row in scores.items()}
            assert cg.choose(shifted, rows, z)[0] == index
    between = (one_sided_quantile(2 * DEFAULT_ALPHA) + one_sided_quantile(DEFAULT_ALPHA)) / 2
    scores = _table(pooled, _differences(rng, n, between))
    assert [cg.choose(scores, rows, one_sided_quantile(a))[0] for a in (2 * DEFAULT_ALPHA, DEFAULT_ALPHA)] == [1, 0]
    z = one_sided_quantile(DEFAULT_ALPHA)
    assert cg.choose({r: [pooled[r]] * 3 for r in rows}, rows, z)[0] == 0
    clear = _table(pooled, _differences(rng, n, 10 * z))
    assert cg.choose(clear, [], z)[0] == 0 and cg.choose(clear, [0], z)[0] == 0 and cg.choose(clear, rows, z)[0] == 1
    unscored = {r: [row[0], -math.inf if r == 0 else row[1], row[2]] for r, row in clear.items()}
    assert cg.choose(unscored, rows, z)[0] == 0
    for seed in range(20):
        draws = np.random.default_rng(seed).normal(size=(n, 4)) + np.array([0.0, 0.3, 0.1, -0.2])
        table = {r: list(draws[r]) for r in rows}
        chosen = [cg.choose(table, rows, z_)[0] for z_ in multiples]
        assert all(earlier == 0 for earlier, later in zip(chosen, chosen[1:]) if later == 0), seed


PLANT_SCALE = 0.1  # the noise standard deviation of every field at the first level; no score depends on it
PLANT_RATIO = 2.0  # neighboring levels of the planted component differ by this factor in every field (the recovery test derives it)
PLANT_CYCLES = 60  # the recordings of a block in the recovery test, so that half a block identifies the level
PLANT_SEEDS = (0, 1, 2)


def planted_blocks(space, seed, component=None, cycles=12):
    """Blocks of every combination of the space, all of mean zero, with independent noise in every field of standard deviation
    PLANT_SCALE in every block or, given a component, PLANT_SCALE times PLANT_RATIO to the power of the position of the block's
    level of that component, so that neighboring levels differ by the ratio in every field."""
    rng = np.random.default_rng(seed)
    d = len(space.fields)
    scale = {h: PLANT_SCALE * (PLANT_RATIO ** space.levels[component].index(h[component]) if component is not None else 1.0)
             for h in space.combinations}
    return {h: rng.normal(size=(cycles, d)) * scale[h] for h in space.combinations}


def test_planted_structure_is_recovered_over_seeds():
    """On the made-up grid SMALL (three components of three levels, 27 combinations, d = 4 fields) and the fixed seeds
    PLANT_SEEDS, blocks of one noise scale choose the pooled form and blocks whose scale follows the level of one component
    choose that component at a weight of the grid, every start scored on its two half blocks and the choice taken with z, the
    one-sided quantile of the declared level, over the R = 27 starts. The plant follows from the rule before any run, and so do
    the figures below except those of the null plant, which are measured. A start's score is the log posterior of its own
    combination among the 27, and grouping by the planted component moves it only through the level of that component. The
    figures of the planted rows are those of the weight zero, the grouped tables alone.
    - Level: a record of n = PLANT_CYCLES / 2 = 30 cycles separates the start's level from a neighboring one, variance ratio
      PLANT_RATIO ** 2 = 4 in each field, by an expected log likelihood ratio of at least (n - 1) d (ln 2 - 3/8) = 37 with
      standard deviation (2 (n - 1) d) ** 0.5 * 3/8 = 5.7, far above ln 27 = 3.3, so the grouped form keeps the start's mass on
      its level. Twelve cycles, n = 6, give 6.4 and 2.4, too little: that is why these blocks are longer than elsewhere.
    - Pooled form: every hypothesis takes the within covariance of the pool without its own block, the start's without its
      second block. The pool of 26 blocks mixes the variances 1, 4 and 16 (in units of PLANT_SCALE ** 2), so a hypothesis
      whose own block is quieter than the start's keeps a larger covariance, and its expected log likelihood moves by
      -(n - 1) d (W - v) (v - u) / (50 W ** 2), W the pool's variance, v that of the start and u that of the hypothesis. For a
      start at level 0, 1 or 2 the hypotheses of the other two levels gain (0.8, 4.1), (-0.4, 1.7) and (7.4, 5.9) nats, so the
      start's pooled share falls by 4.2, 2.0 and 7.6 nats below its grouped share among the 9 of its level: the expected gains
      when its second block lies at its own level (4 of its 6 neighbors). When that block lies at another level, the start's
      pooled covariance moves with that level and the gain is 0.2 to 3.4.
    - Spread: the leave one block out covariances of the 9 hypotheses of a level differ by about 0.7 d / (m - 1) = 0.4 in the
      score (m - 1 = 7 blocks) whatever the cycles, since a record is half a block and grows with it.
    - Over the 27 starts the gains average about 3.5 with standard deviation about 2.5, an expected gain of
      27 ** 0.5 * 3.5 / 2.5 = 7 standard errors of the paired total against z = 1.645. The second blocks of SMALL
      (second_block, a fixed hash) lie at the start's level of a, b and c for 21, 14 and 19 of the 27 starts, which gives about
      7.7, 5.7 and 8.3. A component that is not planted groups blocks of all three variances and loses to the pooled form.
      Another weight of the planted component can only raise the largest total among its weights, so the choice is expected
      at a weight of that component, and the test asserts the component, since the rule does not fix the weight in advance.
    - Null plant: one variance and no such move, so grouping only adds estimation noise. Hypotheses of different levels take
      the covariances of disjoint sets of 7 or 8 blocks, which differ by the noise of so few blocks, while the pooled
      covariances of 25 of the same 26 blocks nearly agree, so under the grouped form the log likelihoods of the hypotheses
      scatter more across the levels and the start's log posterior falls. A weight of the grid mixes the pooled covariances
      back in, and as the weight nears one both the loss and the standard error of its paired total shrink, so the rule alone
      does not keep the nearest of the 39 grouped candidates below z. Measured on PLANT_SEEDS, the largest paired total of a
      grouped candidate is that of the weight 0.9 on every seed, -0.10, 0.11 and -0.16, at -0.31, 0.43 and -0.68 standard
      errors, all below z. The seeds are fixed, so the outcome is the same on every run."""
    space, z = SMALL, one_sided_quantile(DEFAULT_ALPHA)
    rows, half = list(space.combinations), PLANT_CYCLES // 2
    for seed in PLANT_SEEDS:
        for component in (None, *range(len(space.components))):
            blocks = planted_blocks(space, seed, component, PLANT_CYCLES)
            recorded = em.RecordedBlocks(space, blocks)
            scores = {h: cg.start_scores(recorded, [], em.DEFAULT_COVARIANCE, h, [blocks[h][:half], blocks[h][half:]]) for h in rows}
            index, gain, se = cg.choose(scores, rows, z)
            chosen = cg.candidates(space)[index]
            assert (None if chosen is None else chosen[0]) == component, (seed, component, chosen, gain, se)


def test_a_singular_grouped_covariance_takes_the_pooled_form(tiny, monkeypatch):
    """On the tiny asset, blocks whose recordings at one level of the component vary in one field alone, the others held at
    exactly zero so that their deviations vanish without rounding, give that level a singular grouped within covariance: every
    start whose chosen candidate is the component at the weight zero takes the pooled form and the selection does not raise,
    while the same blocks with full noise keep it, and the smallest weight that mixes the pooled covariances in keeps the
    component on the singular blocks as well."""
    view = asset_view(tiny.asset_id)
    space = em.EffectSpace.from_view(view)
    blocks = planted_blocks(space, 0)
    level = space.levels[COMPONENT][0]
    flat = {h: (np.concatenate([b[:, :1], np.zeros_like(b[:, 1:])], axis=1) if h[COMPONENT] == level else b) for h, b in blocks.items()}
    listed = cg.candidates(space)
    zero, mixed = (COMPONENT, 0.0), (COMPONENT, min(w for w in cg.GRID if w > 0))
    for candidate, given, kept in ((zero, flat, None), (zero, blocks, zero), (mixed, flat, mixed)):
        monkeypatch.setattr(cg, "choose", lambda scores, rows, multiple, index=listed.index(candidate): (index, 1.0, 0.1))
        recorded = em.RecordedBlocks(space, given)
        forms = {h: {"pairs": [], "covariance": em.DEFAULT_COVARIANCE} for h in recorded.combos}
        assert all((cg.grouped(recorded, [], h, candidate, em.DEFAULT_COVARIANCE) is None) == (kept is None) for h in recorded.combos)
        chosen, _report, _scores = cg.select_groupings(recorded, forms, [], view, [], one_sided_quantile(DEFAULT_ALPHA))
        assert {choice["candidate"] for choice in chosen.values()} == {kept}, candidate
