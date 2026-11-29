"""The table of an episode of the present agent (tool_table.py): its rows come from the tool contracts, which the driver hands to the surface,
and equal the rows of the page's table that the freeze's fixtures state, it joins with the listing of the episode as the fixtures'
declarations do, and it holds one tool for each step kind that a row serves in the kind form of a plan, with the change summary added
(change 2 of the plan page). The first and the last relation hold on the fixture rows and on the present agent's table of every
registered row, on both surfaces, with and without the diagnostics server, each built from the listing of an episode as the controller
builds it (_live_table)."""
import asyncio
import dataclasses
import functools
import tempfile
from pathlib import Path

import pytest

from CausalDiagnosis.agents.Causal_Diagnosis_Agent import tool_table
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.plan import plan_schema, readers, reply_schema
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tests.conftest import with_contract
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tool_surfaces import OPTIONAL_KIND_TOOLS, RigSurface
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.tests import fixture_declarations as fx
from CausalDiagnosis.agents.utils.declaration import DeclarationError
from CausalDiagnosis.frameworks.AssetOpsBench.agents.causal_diagnosis_agent_surface import AobSurface
from CausalDiagnosis.utils.paths import CONFIGS

SERVERS = {"rig": ["hydraulic_rig", "causal_diagnosis"]}
OPTIONS = type("Options", (), {"recall": True, "plan_length": None})()


def _surface(name):
    """The surface of a row with the engine's contract of hyd_1, as the driver builds it."""
    return with_contract(RigSurface() if name == "rig" else AobSurface(), "hyd_1")


def _CausalDiagnosis_table(name):
    surface, listing = _surface(name), fx.listing(name)
    servers = SERVERS["rig"] if name == "rig" else list(listing)
    return tool_table.table_of_episode(surface.declaration(listing), listing, servers, surface.contract_listing)


def _fixture(name):
    return fx.rig_declaration().table(fx.listing("rig")) if name == "rig" else fx.aob_declaration(name[4:]).table(fx.listing(name))


def _keys(row):
    return {k: v for k, v in row.__dict__.items() if k not in ("description", "schema")}


@pytest.mark.parametrize("name", ["rig", "aob_base", "aob_real_time"])
def test_the_rows_from_the_contracts_equal_the_rows_of_the_page_that_the_freeze_states(name):
    actual, expected = _CausalDiagnosis_table(name), _fixture(name)
    assert list(actual.tools) == list(expected.tools)
    assert {n: _keys(r) for n, r in actual.tools.items()} == {n: _keys(r) for n, r in expected.tools.items()}
    # one table, one schema: the present agent's and the freeze's give the generator the same schema
    assert (reply_schema.plan_schema_of(actual, readers.expectation_forms(actual, ()), OPTIONS)
            == reply_schema.plan_schema_of(expected, readers.expectation_forms(expected, ()), OPTIONS))


def test_a_run_whose_sessions_list_nothing_joins_with_the_listing_of_the_contracts():
    surface = _surface("rig")
    declaration = surface.declaration(None)
    listed = tool_table.table_of_episode(declaration, fx.listing("rig"), SERVERS["rig"], surface.contract_listing)
    written = tool_table.table_of_episode(declaration, None, SERVERS["rig"], surface.contract_listing)
    assert list(written.tools) == list(listed.tools) and {n: _keys(r) for n, r in written.tools.items()} == {n: _keys(r) for n, r in listed.tools.items()}
    assert (reply_schema.plan_schema_of(written, readers.expectation_forms(written, ()), OPTIONS)
            == reply_schema.plan_schema_of(listed, readers.expectation_forms(listed, ()), OPTIONS))


def test_a_listed_tool_without_a_row_raises_by_name():
    surface = _surface("rig")
    surface.contract = {**surface.contract, "tools": {n: e for n, e in surface.contract["tools"].items() if n != "get_fix_history"}}
    with pytest.raises(DeclarationError, match="get_fix_history"):
        tool_table.table_of_episode(surface.declaration(fx.listing("rig")), fx.listing("rig"), SERVERS["rig"])


def test_the_driver_hands_the_engine_contract_to_the_surface_and_a_surface_without_it_has_no_table():
    """The agent's package reads no contract (test_the_agent_package_holds_no_band_of_its_own, utils/tests/test_framework_boundary.py):
    the driver's surface of either row holds the engine's contract of the asset, from which the table's rows come."""
    from CausalDiagnosis.environment.Causal_Diagnosis_Environment import tool_contract
    from CausalDiagnosis.experiments.episode_runners import run_episodes

    for store in (None, {"kind": "memory"}):
        surface = run_episodes.causal_surface("hyd_1", store)
        assert surface.asset == "hyd_1" and surface.contract == tool_contract.load_contract("hyd_1")
        assert surface.declaration(None).rows  # the rows of the run, which the controller joins with the listing
    # control: a surface that the driver handed no contract has no table, and the reason names the driver
    for surface in (RigSurface(), AobSurface()):
        with pytest.raises(ValueError, match="agent_runs.causal_surface"):
            surface.declaration(None)


def test_the_binding_needs_the_facts_before_the_tools_it_writes_from_them_and_the_clock_and_extent_before_a_read():
    real_time = _surface("aob_real_time").declaration(fx.listing("aob_real_time")).binding
    assert real_time.needs("read_sensors") == ("get_asset_profile", "get_current_time", "stream_extent")
    assert _surface("aob_base").declaration(fx.listing("aob_base")).binding.needs("read_sensors") == ("get_asset_profile", "stream_extent")
    assert real_time.needs("submit_diagnosis") == () and real_time.flags["wait_served"]


# the step kinds that each fixture row serves in the kind form of a plan, which a schema of the signature (kinds, modes, plan_length)
# takes: every kind whose tool the row lists, time and extent only where the surface reads them in its opening, and the recall
KIND_FORM_SERVED = {
    "rig": ("declare", "diagnose", "failure_modes", "finish", "fix_history", "order", "profile", "read", "recall", "wait"),
    "aob_base": ("declare", "diagnose", "extent", "failure_modes", "finish", "fix_history", "order", "profile", "read", "recall"),
    "aob_real_time": ("declare", "diagnose", "extent", "failure_modes", "finish", "fix_history", "order", "profile", "read", "recall", "time", "wait"),
}
# the steps of a plan outside the kinds of the kind form, which a row serves where it lists their tool: the change summary (change 2
# of the plan page)
EXTRA_STEPS = tuple(kind for kind in OPTIONAL_KIND_TOOLS if kind not in plan_schema.KINDS)


def _planned(table):
    """The tools that a step of the table can name, the own step recall among them."""
    return {n for n, r in table.tools.items() if r.role != "advice"} | {"recall"}


def _kind_form_tools(surface):
    """The tools of the kinds that the surface serves after its listing, by the rule of the kind form, and of the steps outside those
    kinds where the row lists their tool, mapped through the tool-to-handler map. It reads the surface alone, not the table."""
    unserved, opening = surface.unserved_kinds(), surface.opening_kinds(None)
    kinds = {k for k in plan_schema.KINDS if k not in unserved and (k not in plan_schema.SURFACE_KINDS or k in opening)}
    return {plan_schema.TOOL_OF_HANDLER[kind] for kind in kinds | (set(EXTRA_STEPS) - unserved)}


@pytest.mark.parametrize("name", ["rig", "aob_base", "aob_real_time"])
def test_the_table_holds_the_tools_of_the_kinds_each_row_serves_in_the_kind_form_and_the_change_summary(name):
    table = _CausalDiagnosis_table(name)
    tools = _planned(table)
    assert tools == {plan_schema.TOOL_OF_HANDLER[kind] for kind in KIND_FORM_SERVED[name]} | {"summarize_changes_since"}
    # the surface leaves out of its prompts the same kinds that the table lacks
    surface = _surface(name)
    surface.listed(fx.listing(name))
    assert {plan_schema.TOOL_OF_HANDLER[k] for k in surface.unserved_kinds()}.isdisjoint(tools)
    # the rule that the test of every registered row reads from the surface gives the same tools on the fixture rows
    assert _kind_form_tools(surface) == tools


# ----- the table of every registered row, from the listing of an episode -----

LADDER_PRESETS = CONFIGS / "layer_presets"  # one preset per layer of the layer ladder, from base to deterioration (configs/README.md)
SURFACES = ("rig", "aob")  # the servers of a run that registered_servers names: the rig's own action server, AssetOpsBench's servers


def _ladder_presets():
    """The presets of the layer ladder, each named after the row of AssetOpsBench's servers that it plays."""
    return tuple(sorted(path.stem for path in LADDER_PRESETS.glob("*.json")))


LIVE_CASES = tuple((surface, preset, server) for surface in SURFACES for preset in _ladder_presets() for server in (True, False))


def live_id(case):
    surface, preset, server = case
    return f"{surface}-{preset}-{'server' if server else 'no-server'}"


@functools.lru_cache(maxsize=None)
def _episode_listing(surface, preset, server):
    """The configuration, the servers and the listing of an episode of the preset on a surface, seed 0, started as the driver starts
    it, with the diagnostics server or without it as --no-diagnostics plays (diagnostics_server off): every server of the run
    (registered_servers) with the tools it lists, in process, as the sessions list them."""
    from CausalDiagnosis.datasets.hyd_1.hyd_1_tables import default_facts_path

    if not Path(default_facts_path()).exists():
        pytest.skip("no data file in this clone, as ASSETS_WITHOUT_DATA=1 states")
    pytest.importorskip("mcp")
    from CausalDiagnosis.experiments.episode_runners.run_configuration import load_config, load_world
    from CausalDiagnosis.experiments.episode_runners.run_folder_layout import STATE_FILE
    from CausalDiagnosis.experiments.episode_runners.servers_of_a_run import CAUSAL_SERVER, RIG_SERVER, registered_servers
    from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers import episode_start_and_replay
    from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.digest_families import MEMORY_STORE
    from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.server import EpisodeServer
    from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.main import build_server as diagnostics_server
    from CausalDiagnosis.mcp_servers.Environment_Actions_MCP import episode_state
    from CausalDiagnosis.mcp_servers.Environment_Actions_MCP.main import build_server as action_server

    _name, config = load_config(preset)
    config = type(config).from_json(dataclasses.replace(config, diagnostics_server=server).to_json())
    servers = registered_servers(surface, server)
    start = episode_start_and_replay.start if surface == "aob" else episode_state.start
    with tempfile.TemporaryDirectory() as tmp:
        state_path = Path(tmp) / STATE_FILE
        start(state_path, 0, config, str(load_world()[0]))
        listing = {}
        for name in servers:
            app = (diagnostics_server(None) if name == CAUSAL_SERVER else action_server(state_path, record=False) if name == RIG_SERVER
                   else EpisodeServer(state_path, name, MEMORY_STORE))
            listing[name] = asyncio.run(app.list_tools())
    return config, servers, listing


def _live_table(surface, preset, server):
    """(surface, listing, table) of an episode of the preset: the driver's surface of the row (agent_runs.causal_surface), told the
    listing, and the table that the controller joins from its declaration and the listing (CausalLoopRunner._table)."""
    from CausalDiagnosis.experiments.episode_runners.run_episodes.agent_runs import causal_surface
    from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.digest_families import MEMORY_STORE

    config, servers, listing = _episode_listing(surface, preset, server)
    built = causal_surface(config.asset_id, MEMORY_STORE if surface == "aob" else None)
    built.listed(listing)
    return built, listing, tool_table.table_of_episode(built.declaration(listing), listing, list(servers), built.contract_listing)


def test_the_presets_of_the_layer_ladder_play_every_registered_row_of_assetopsbench_s_servers_each_the_row_of_its_name():
    from CausalDiagnosis.experiments.episode_runners.run_configuration import load_config
    from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers import aob_tool_contract, metering_layer

    assert {name: aob_tool_contract.row_of(load_config(name)[1]) for name in _ladder_presets()} == {row: row for row in metering_layer.ROWS}


@pytest.mark.parametrize(("surface", "preset", "server"), LIVE_CASES, ids=[live_id(case) for case in LIVE_CASES])
def test_the_rows_on_the_listing_of_an_episode_of_every_registered_row_equal_those_that_the_freeze_declares_on_that_listing(
        surface, preset, server, monkeypatch):
    """The rows of the present agent's table of every registered row equal those of the freeze's declaration of the row joined with the same listing
    (fixture_declarations: rig_declaration, or aob_declaration of the row, which reads the listing of its row, given here in place of a
    data file, since the data files hold two rows), and the two tables give the generator the same schema. Control: one key of one row
    changed, a deviation that no list names, fails the equality."""
    from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers import aob_tool_contract

    _built, listing, actual = _live_table(surface, preset, server)
    if surface == "rig":
        expected = fx.rig_declaration().table(listing)
    else:
        row, data_file = aob_tool_contract.row_of(_episode_listing(surface, preset, server)[0]), fx.listing
        monkeypatch.setattr(fx, "listing", lambda wanted: listing if wanted == f"aob_{row}" else data_file(wanted))
        expected = fx.aob_declaration(row).table(listing)
    assert list(actual.tools) == list(expected.tools)
    assert {n: _keys(r) for n, r in actual.tools.items()} == {n: _keys(r) for n, r in expected.tools.items()}
    assert (reply_schema.plan_schema_of(actual, readers.expectation_forms(actual, ()), OPTIONS)
            == reply_schema.plan_schema_of(expected, readers.expectation_forms(expected, ()), OPTIONS))
    # control: one key of one row of the freeze's table changed
    changed, stated = next((n, r) for n, r in expected.tools.items() if r.role != "advice")
    deviating = {**{n: _keys(r) for n, r in expected.tools.items()}, changed: {**_keys(stated), "withheld": not stated.withheld}}
    assert {n: _keys(r) for n, r in actual.tools.items()} != deviating


@pytest.mark.parametrize(("surface", "preset", "server"), LIVE_CASES, ids=[live_id(case) for case in LIVE_CASES])
def test_the_table_of_every_registered_row_holds_the_tools_of_the_kinds_the_row_serves_and_the_change_summary(surface, preset, server):
    """On every registered row: the planned tools of the table equal the tools of the kinds that the surface serves after the same
    listing, and none of the kinds it leaves out of its prompts. Control: a table that lost one served tool fails it."""
    built, listing, table = _live_table(surface, preset, server)
    tools = _planned(table)
    print(f"{live_id((surface, preset, server))}: {len(table.tools)} tools, {len(tools)} that a step can name")
    assert tools == _kind_form_tools(built)
    assert {plan_schema.TOOL_OF_HANDLER[k] for k in built.unserved_kinds()}.isdisjoint(tools)
    # control: the table of the listing without one tool that a step names, against the surface that saw the whole listing
    lost = next(name for name in sorted(tools) if any(tool.name == name for listed in listing.values() for tool in listed))
    smaller = {server_name: [t for t in listed if t.name != lost] for server_name, listed in listing.items()}
    assert _planned(tool_table.table_of_episode(built.declaration(smaller), smaller, list(listing), built.contract_listing)) != _kind_form_tools(built)
