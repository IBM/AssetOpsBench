"""The grouping of the covariances (offline/covariance_grouping.py, episode_fit.group_tables): every hypothesis's grouped
covariances leave its own block out, or the second block, and reproduce the centred sample covariances of fresh fits; the
candidates are the pooled form and one per component on two assets; the pooled form gives the fits of no grouping, a component
gives its grouped tables, those of the former weight 0, and E3 reads the grouped within covariance of the healthy combination;
the start's block moves no grouped part while another block moves them; the guard multiple is the one-sided quantile of the
declared level; a planted structure is recovered over seeds; a start whose grouped covariance is singular takes the pooled
form; the score of a record is the filter's belief. No test states a value computed from the rig data."""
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


def test_candidates_are_the_pooled_form_and_one_per_component(tiny):
    """On the rig and on the tiny asset the candidates are the pooled form first, so that it wins a tie, then every component
    once, one more than the components, and a score row holds one score per candidate."""
    tiny_space = em.EffectSpace.from_view(asset_view(tiny.asset_id))
    assert len(tiny_space.components) != len(SPACE.components)
    for space in (SPACE, tiny_space):
        assert cg.candidates(space) == [None, *range(len(space.components))] and len(cg.candidates(space)) == 1 + len(space.components)
    blocks = planted_blocks(tiny_space, 0)
    start = tiny_space.combinations[0]
    row = cg.start_scores(em.RecordedBlocks(tiny_space, blocks), [], em.DEFAULT_COVARIANCE, start, [blocks[start][:6]])
    assert len(row) == len(cg.candidates(tiny_space)) and all(math.isfinite(s) for s in row)


def test_the_pooled_form_gives_the_former_fits_a_component_its_grouped_tables_and_e3_reads_the_grouped_healthy_covariance():
    """The pooled form leaves the fits of no grouping, and a component replaces both covariances of every hypothesis by its
    grouped tables, equal to the mix of the former rule at the weight 0, the one candidate per component that the grid kept."""
    recorded = em.RecordedBlocks(SPACE, blocks_of(1))
    former = em.fit_episode(recorded, PAIRS, START, 0, 0).effect
    effect = em.fit_episode(recorded, PAIRS, START, 0, 0, grouping=None).effect
    assert np.array_equal(effect.sigma_within, former.sigma_within) and np.array_equal(effect.sigma_block, former.sigma_block)
    grouped = em.fit_episode(recorded, PAIRS, START, 0, 0, grouping=COMPONENT).effect
    within, block = em.group_tables(recorded, PAIRS, START, COMPONENT)
    weight = 0.0  # the former mix (1 - w) * grouped + w * pooled at the weight that the rule keeps
    assert np.array_equal(grouped.sigma_within, (1 - weight) * within + weight * former.sigma_within)
    assert np.array_equal(grouped.sigma_block, (1 - weight) * block + weight * former.sigma_block)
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


def planted_blocks(space, seed, component=None, cycles=12):
    """Blocks of every combination of the space around the means of a model of main effects, with diagonal noise whose scales
    are one draw for every block, or, given a component, one draw per level of that component, each scale between 0.03 and 0.6,
    so that the levels of the planted component differ by up to a factor of twenty in a field. The means differ by less than
    the noise, so that no posterior is certain and the covariances decide the scores."""
    rng = np.random.default_rng(seed)
    d = len(space.fields)
    design = em.design_matrix(space, space.combinations, [])
    beta = 0.05 * rng.normal(size=(design.shape[1], d))
    shared = rng.uniform(0.03, 0.6, size=d)
    by_level = {level: rng.uniform(0.03, 0.6, size=d) for level in space.levels[component]} if component is not None else {}
    return {h: row @ beta + rng.normal(size=(cycles, d)) * (shared if component is None else by_level[h[component]])
            for row, h in zip(design, space.combinations)}


def test_planted_structure_is_recovered_over_seeds(tiny):
    """On the tiny asset over several seeds, blocks drawn with one noise covariance choose the pooled form, and blocks whose
    noise depends on the level of one component choose that component, every start scored on its two half blocks and the
    choice taken with the multiple of the declared level."""
    space = em.EffectSpace.from_view(asset_view(tiny.asset_id))
    z, rows = one_sided_quantile(DEFAULT_ALPHA), list(space.combinations)
    for seed in range(3):
        for component in (None, *range(len(space.components))):
            blocks = planted_blocks(space, seed, component)
            recorded = em.RecordedBlocks(space, blocks)
            half = len(blocks[rows[0]]) // 2
            scores = {h: cg.start_scores(recorded, [], em.DEFAULT_COVARIANCE, h, [blocks[h][:half], blocks[h][half:]]) for h in rows}
            index, gain, se = cg.choose(scores, rows, z)
            assert cg.candidates(space)[index] == component, (seed, component, gain, se)


def test_a_singular_grouped_covariance_takes_the_pooled_form(tiny, monkeypatch):
    """On the tiny asset, blocks whose recordings at one level of the component vary in one field alone, the others held at
    exactly zero so that their deviations vanish without rounding, give that level a singular grouped within covariance: every start whose chosen candidate is the component takes the pooled form and the
    selection does not raise, while the same blocks with full noise keep the component."""
    view = asset_view(tiny.asset_id)
    space = em.EffectSpace.from_view(view)
    blocks = planted_blocks(space, 0)
    level = space.levels[COMPONENT][0]
    flat = {h: (np.concatenate([b[:, :1], np.zeros_like(b[:, 1:])], axis=1) if h[COMPONENT] == level else b) for h, b in blocks.items()}
    monkeypatch.setattr(cg, "choose", lambda scores, rows, multiple: (1 + COMPONENT, 1.0, 0.1))
    for given, kept in ((flat, None), (blocks, COMPONENT)):
        recorded = em.RecordedBlocks(space, given)
        forms = {h: {"pairs": [], "covariance": em.DEFAULT_COVARIANCE} for h in recorded.combos}
        assert all((cg.grouped(recorded, [], h, COMPONENT) is None) == (kept is None) for h in recorded.combos)
        chosen, _report, _scores = cg.select_groupings(recorded, forms, [], view, [], one_sided_quantile(DEFAULT_ALPHA))
        assert {choice["candidate"] for choice in chosen.values()} == {kept}
