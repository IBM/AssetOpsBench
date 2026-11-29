"""The view of the diagnostics server comes from the asset profile of CausalDiagnosis/datasets: every table
of the hyd_1 view is the profile's, the defaults of the processes block follow the profile's rule cards, released
tables that are not the profile's own are refused, and the default view serves the statistics that the asset declares,
whose first is the one that carries the normal range."""
import dataclasses
import json
from contextlib import contextmanager

import pytest

from CausalDiagnosis.datasets.dataset_loader import recordings as records
from CausalDiagnosis.datasets.dataset_loader.profile_data import PROCESS_FIELDS, AssetProfile, processes_block
from CausalDiagnosis.datasets.dataset_loader.profile_registry import get_profile, register_profile, unregister_profile
from CausalDiagnosis.datasets.tests.conftest import TINY_FILE, write_recordings
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.asset_view import asset_view, profile_view, recorded_blocks

WRITTEN_STATISTICS = ("mean", "std", "min", "max")  # the statistics that write_recordings of the asset layer tests writes per channel
DECLARED = pytest.mark.parametrize("served", [("max",), ("min", "mean"), ("std", "mean"), ("mean", "std")],
                                   ids=("outside_the_old_pair", "one_outside_one_inside", "the_old_pair_reordered", "the_old_pair"))


def test_the_view_of_hyd_1_holds_the_tables_of_its_asset_profile():
    profile, view = get_profile("hyd_1"), profile_view()
    assert view.asset_id == profile.asset_id and view.components == tuple(profile.components)
    assert view.levels == {c: tuple(profile.levels[c]) for c in profile.components} and view.healthy == dict(profile.healthy)
    assert view.degradation == {c: tuple(profile.degradation[c]) for c in profile.components}
    assert view.combinations == profile.combinations()
    assert view.sensor_groups == {g: tuple(profile.field_name(s) for s in spec["channels"]) for g, spec in profile.observation_kinds.items()}
    assert list(view.processes) == list(PROCESS_FIELDS) and view.processes == processes_block(profile.default_config())
    assert set(view.processes_source.values()) == {"defaults"}


def test_the_default_processes_follow_the_rule_cards_of_the_profile():
    bundled = get_profile("hyd_1")
    interval = next(c for c in bundled.rules if c["kind"] == "schedule")["parameters"]["interval"] + 3
    cards = tuple({**c, "parameters": {**c["parameters"], "interval": interval}} if c["kind"] == "schedule" else c for c in bundled.rules)
    register_profile(dataclasses.replace(bundled, rules=cards))
    try:
        assert profile_view().processes["schedule"]["interval"] == interval
    finally:
        unregister_profile("hyd_1")
    assert profile_view().processes["schedule"]["interval"] == interval - 3


def test_released_tables_that_are_not_the_profiles_own_are_refused():
    profile = get_profile("hyd_1")
    first = profile.components[0]
    with pytest.raises(ValueError, match="levels"):
        profile_view({"levels": {**{c: list(v) for c, v in profile.levels.items()}, first: list(profile.levels[first][1:])}})
    with pytest.raises(ValueError, match="healthy"):
        profile_view({"healthy": {**dict(profile.healthy), first: profile.levels[first][0]}})


def test_every_function_of_the_asset_model_is_exported_or_called():
    """Every public function at the top of asset_view.py is named in its __all__, the list of what the module offers to
    other packages, or imported or called by name in a module of the server's package, so the module keeps no function that
    nothing uses."""
    import ast
    from pathlib import Path

    from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP import asset_view
    from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.belief import diagnostics_model

    source = Path(asset_view.__file__)
    module = ast.parse(source.read_text(encoding="utf-8"))
    used = set()
    for top in module.body:
        used.update(node.func.id for node in ast.walk(top) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id != getattr(top, "name", None))
    for path in sorted(source.parent.rglob("*.py")):
        if "tests" in path.relative_to(source.parent).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] == "asset_view":
                used.update(alias.name for alias in node.names)
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "asset_view":
                used.add(node.attr)
    functions = [node.name for node in module.body if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")]
    unused = [name for name in functions if name not in (*asset_view.__all__, *diagnostics_model.__all__) and name not in used]
    assert functions and not unused, f"asset_view.py defines public functions that nothing exports or uses: {unused}"


@contextmanager
def declared_asset(served):
    """The synthetic asset of these tests, registered for the length of the block: the tiny asset of the asset layer tests
    with every statistic that write_recordings writes recorded and the given ones served."""
    data = json.loads(TINY_FILE.read_text(encoding="utf-8"))
    data["statistics"] = {"recorded": list(WRITTEN_STATISTICS), "served": list(served)}
    profile = register_profile(AssetProfile.from_json(data, str(TINY_FILE)))
    try:
        yield profile
    finally:
        unregister_profile(profile.asset_id)


@DECLARED
def test_the_default_view_and_its_blocks_take_the_statistics_the_asset_declares(tmp_path, served):
    """The default view of an asset, which the fit and the offline reports build, takes the statistics that the asset file
    declares as served, as a run view takes the released ones that the environment writes from that declaration, and the
    blocks of the fit hold the recorded values of those statistics. The last served list is the pair that the default view
    held before."""
    with declared_asset(served) as profile:
        declared = tuple(profile.statistics["served"])
        view = asset_view(profile.asset_id)
        assert view.statistics == declared and view.rules["statistics"] == list(declared)
        fields = {field for group in view.sensor_groups.values() for field in group}
        assert set(view.summary_fields) == {f"{field}_{statistic}" for field in fields for statistic in declared}
        for released in ({"statistics": list(declared)}, {"statistics": []}):
            assert profile_view({"asset_id": profile.asset_id, **released}).summary_fields == view.summary_fields
        path = write_recordings(tmp_path / "cycles.jsonl", profile)
        cycles = records.load_cycles(path, profile)
        by_index = {cycle.index: cycle for cycle in cycles}
        feature = {f"{profile.field_name(c)}_{s}": records.feature_name(c, s, profile) for c in profile.channels for s in declared}
        expected = {tuple(combination): [[by_index[i].features[feature[f]] for f in view.summary_fields] for i in indices]
                    for combination, indices in records.build_blocks(cycles).items()}
        blocks, _ = recorded_blocks(view, path)
        assert {combination: block.tolist() for combination, block in blocks.items()} == expected


@DECLARED
def test_the_band_of_a_channel_is_the_range_of_the_plain_statistic_its_asset_declares(served):
    """A released normal range is the band of the plain statistic of its channel, the served statistic that the asset file
    lists first, and of no other statistic, whether the release keys it by the channel field or by the summary field of
    the plain statistic. The view is a run view whose release names the statistics, as the environment's does."""
    with declared_asset(served) as profile:
        plain, statistics = profile.plain_statistic(), profile.statistics["served"]
        fields = sorted({field for group in asset_view(profile.asset_id).sensor_groups.values() for field in group})
        by_channel = {field: {"low": float(i), "high": float(i + 1)} for i, field in enumerate(fields)}
        expected = {f"{field}_{s}": by_channel[field] if s == plain else None for field in fields for s in statistics}
        for ranges in (by_channel, {f"{field}_{plain}": band for field, band in by_channel.items()}):
            view = profile_view({"asset_id": profile.asset_id, "statistics": list(statistics), "normal_ranges": ranges})
            assert {field: view.band(field) for field in view.summary_fields} == expected
