"""The main effects reference of the offline table when the form of the start groups its covariances. The rule of the form picks
the pooled form on the tiny asset, so the tests write a grouping into the form of the starts, as test_offline_table.py writes a
covariance estimator, each as models.json holds it (fit_models.grouping_json) with a weight of the grid of the rule that mixes
the pooled covariances in. The reference is the served call of the fits of an episode without the pairs, so it differs from the
served fits in the pairs alone, as CausalDiagnosis/docs/causal-diagnosis-mcp.md says of the offline table, and on forms without
pairs the rows of the table read the same numbers from it as from the served fits. The last test runs the reference on the rig,
on every development start whose form in the fitted models groups its covariances, and reads no start of the test set; no value
of the rig enters the other tests."""
from pathlib import Path

import numpy as np
import pytest

from CausalDiagnosis.datasets.hyd_1.hyd_1_tables import default_facts_path
from CausalDiagnosis.datasets.tests.conftest import tiny, tiny_data, tiny_recordings  # noqa: F401
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.advice.conformal_intervals import DEFAULT_ALPHA
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.asset_view import asset_view, start_sets
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.effect_model import COVARIANCE_ESTIMATORS, combo_key, fit_episode
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.offline import offline_table
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.offline.covariance_grouping import GRID
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.offline.fit_models import fit, grouping_json
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.tools import Models, load_models

MIXED = [w for w in GRID if 0 < w < 1]  # the weights of the rule that mix the pooled covariances with those of a group
needs_facts = pytest.mark.skipif(not Path(default_facts_path()).exists(), reason="no data file in this clone, as ASSETS_WITHOUT_DATA=1 states")


def with_forms(raw, forms):
    """The models of raw with keys of the forms of some starts replaced, forms {start: {key: value}}."""
    selections = {**raw["selections"], **{combo_key(s): {**raw["selections"][combo_key(s)], **f} for s, f in forms.items()}}
    return Models({**raw, "selections": selections})


def test_the_reference_is_the_served_call_without_the_pairs_under_every_grouping(tiny, tiny_recordings):
    """For every covariance estimator, every component a form can group by and every weight that mixes, the reference is the fit
    of the served call without the pairs, and the grouping moves both covariances, so that a reference built without it is told
    apart."""
    assert MIXED
    raw = fit(tiny_recordings, asset_id=tiny.asset_id, resamples=0)
    space = Models(raw).space
    start = start_sets(asset_view(tiny.asset_id), Models(raw).blocks)[1][0]
    for estimator in COVARIANCE_ESTIMATORS:
        for component in range(len(space.components)):
            for weight in MIXED:
                grouping = grouping_json(space, {"candidate": (component, weight)})
                models = with_forms(raw, {start: {"covariance": estimator, "grouping": grouping}})
                assert models.grouping_without(start) == (component, weight)
                reference = offline_table.start_fits(models, start, DEFAULT_ALPHA).main_effects
                served = fit_episode(models.recorded, [], start, 0, 0, covariance=estimator, grouping=(component, weight)).effect
                pooled = fit_episode(models.recorded, [], start, 0, 0, covariance=estimator).effect
                assert reference.pairs == []
                for part in ("sigma_within", "sigma_block"):
                    assert np.array_equal(getattr(reference, part), getattr(served, part))
                    assert not np.array_equal(getattr(served, part), getattr(pooled, part))


def test_on_forms_without_pairs_every_row_reads_the_reference_as_the_served_fits(tiny, tiny_recordings):
    """Through the table: every start of the test set given a form without pairs and a grouping, the candidates of the grid in
    turn, the reference is the served fits, so every row reads the same top mass, top-1 rate and count of wrong first candidates
    from both and no fewer wrong ones, while the same starts in the pooled form read other top masses, so the grouping reaches
    the rows."""
    assert MIXED
    raw = fit(tiny_recordings, asset_id=tiny.asset_id, resamples=0)
    assert raw["fit"]["resamples"] == 0  # the served fits then carry no resampled mean tables, as the reference does
    view = asset_view(tiny.asset_id)
    space, test = Models(raw).space, start_sets(view, Models(raw).blocks)[1]
    candidates = [(k, w) for k in range(len(space.components)) for w in MIXED]
    grouped = with_forms(raw, {s: {"pairs": [], "grouping": grouping_json(space, {"candidate": candidates[i % len(candidates)]})}
                               for i, s in enumerate(test)})
    pooled = with_forms(raw, {s: {"pairs": [], "grouping": grouping_json(space, {"candidate": None})} for s in test})
    rows, pooled_rows = offline_table.table(grouped, view), offline_table.table(pooled, view)
    for row in rows:
        assert (row["main_effects_top_mass"], row["main_effects_top1_rate"], row["main_effects_exact_wrong"], row["fewer_wrong"]) == (
            row["top_mass"], row["top1_rate"], row["exact_wrong"], 0), row
    assert [row["top_mass"] for row in rows] != [row["top_mass"] for row in pooled_rows]


@needs_facts
def test_on_the_rig_every_grouped_development_start_takes_the_served_call_without_the_pairs_as_its_reference():
    """On the fitted models of the rig, every development start whose form groups its covariances, its grouping read from the
    models file: the reference is the fit of the served call without the pairs, and the grouping moves both covariances away
    from the pooled fit, so that a reference built without the grouping is told apart on the rig as on the tiny asset."""
    models = load_models()
    forms = {start: models.raw["selections"][combo_key(start)]["grouping"] for start in start_sets(asset_view(), models.blocks)[0]}
    grouped = {start: (models.space.components.index(g["component"]), g["weight"]) for start, g in forms.items() if g["component"] is not None}
    assert grouped, "no development start of the rig groups its covariances, so no reference here can take a grouping"
    for start, grouping in grouped.items():
        estimator = models.covariance_without(start)
        assert models.grouping_without(start) == grouping, start
        reference = offline_table.start_fits(models, start, DEFAULT_ALPHA).main_effects
        served = fit_episode(models.recorded, [], start, 0, 0, covariance=estimator, grouping=grouping).effect
        pooled = fit_episode(models.recorded, [], start, 0, 0, covariance=estimator).effect
        assert reference.pairs == [], start
        for part in ("sigma_within", "sigma_block"):
            assert np.array_equal(getattr(reference, part), getattr(served, part)), (start, part)
            assert not np.array_equal(getattr(served, part), getattr(pooled, part)), (start, part)
