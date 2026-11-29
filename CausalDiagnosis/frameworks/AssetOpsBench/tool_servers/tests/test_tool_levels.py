"""The two tool levels of the AssetOpsBench rows: on every preset of the five grid files, a row without the CausalDiagnosis MCP
(diagnostics_server off) serves the profile, the three answer tools this project adds (the diagnosis, the declaration and finish) and, where the layers
list them, the two time tools beside AssetOpsBench's tools, and a row with them serves every uncovered action of this project's action server by the layer
rule with the change summary and the repair manual; each task tool declares its level, and the tools of a row with the MCP less those of the row without it
are exactly the listed tools whose level is with_mcp; the profile's tool table lists exactly what the row serves; no tool stands on two registered servers
of a run; the rig's own action server lists all twelve actions whatever the flag."""
import re

import pytest

from CausalDiagnosis.environment.Causal_Diagnosis_Environment.layers import layers_on, layer_2_real_time as real_time, layer_4_repair_rules as repair_rules
from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.recorded_history_env import RecordedRigEnv
from CausalDiagnosis.environment.Causal_Diagnosis_Environment import tool_contract as contract
from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers import aob_tool_contract as layer_contract
from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.aob_tool_contract import AOB_SERVERS, COVERS, TASK_SERVER
from CausalDiagnosis.experiments.episode_runners.servers_of_a_run import SURFACES as SERVER_SETS, contract_tools, registered_servers
from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.metering_layer import DEFINITIONS_ONLY
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP.main import build_server

from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.tests.harness import preset_config

from CausalDiagnosis.utils.paths import ROOT
GRIDS = sorted((ROOT / "CausalDiagnosis" / "cluster_jobs" / "grids").glob("grid_*.txt"))
PRESETS = sorted({m for g in GRIDS for m in re.findall(r"--config (\S+)", g.read_text(encoding="utf-8"))})
DIAGNOSTICS_TOOLS = set(contract.tools_of(contract.DIAGNOSTICS_SERVER))


def expected_task_tools(config):
    """The task server's tools at the two tool levels, written out here apart from the code under test: the time tools wherever
    the switch lists them, at both levels, and the change summary and the manual at the level with the CausalDiagnosis MCP."""
    tools = {"get_asset_profile", "submit_diagnosis", "declare_insufficient_evidence", "finish"}
    if config.time_tools:
        tools |= {"get_current_time", "wait_for_notification"}
    if not config.diagnostics_server:
        return tools
    tools.add("summarize_changes_since")
    if repair_rules.NAME in layers_on(config) and real_time.has_clock(config.clock_mode, config.durations):
        tools.add("lookup_fix")
    return tools


def test_the_grid_files_name_presets():
    assert len(GRIDS) == 5 and len(PRESETS) == 19


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("CausalDiagnosis_mcp", (False, True))
def test_each_level_serves_its_tools(preset, CausalDiagnosis_mcp):
    config = preset_config(preset, diagnostics_server=CausalDiagnosis_mcp)
    assert set(layer_contract.tools_for(TASK_SERVER, config)) == expected_task_tools(config)
    served = {name for server in (*AOB_SERVERS, TASK_SERVER) for name in layer_contract.tools_for(server, config)}
    table = {row["name"] for row in layer_contract.public_table(config)}
    assert table == served | (DIAGNOSTICS_TOOLS if CausalDiagnosis_mcp else set())
    assert not set(COVERS) & set(layer_contract.tools_for(TASK_SERVER, config))  # one entry per action


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("CausalDiagnosis_mcp", (False, True))
def test_the_profile_of_the_rows_lists_what_the_row_serves(world, preset, CausalDiagnosis_mcp):
    config = preset_config(preset, diagnostics_server=CausalDiagnosis_mcp)
    cycles, blocks = world
    engine = RecordedRigEnv(cycles, blocks, config)
    engine.reset(7)
    names = [row["name"] for row in engine.public_profile()["tools"]]
    assert names == [row["name"] for row in layer_contract.public_table(config)]


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("time_tools", (False, True))
def test_the_tools_only_the_level_with_the_mcp_serves_are_those_that_declare_it(preset, time_tools):
    without, with_mcp = (preset_config(preset, diagnostics_server=CausalDiagnosis_mcp, time_tools=time_tools) for CausalDiagnosis_mcp in (False, True))
    added = set(layer_contract.tools_for(TASK_SERVER, with_mcp)) - set(layer_contract.tools_for(TASK_SERVER, without))
    declared = {name for name in layer_contract.tools_for(TASK_SERVER, with_mcp)
                if layer_contract.entries(TASK_SERVER)[name]["level"] == layer_contract.WITH_MCP}
    assert added == declared and set(layer_contract.tools_for(TASK_SERVER, without)) <= set(layer_contract.tools_for(TASK_SERVER, with_mcp))
    for server in AOB_SERVERS:  # the level is a key of the task server alone
        assert layer_contract.tools_for(server, without) == layer_contract.tools_for(server, with_mcp)


@pytest.mark.parametrize("server_set", ("rig", *SERVER_SETS))
@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("CausalDiagnosis_mcp", (False, True))
@pytest.mark.parametrize("time_tools", (False, True))
def test_no_tool_stands_on_more_than_one_server_of_a_run(server_set, preset, CausalDiagnosis_mcp, time_tools):
    """For each server set, each preset and both values of the switch, no tool name is listed by two registered servers, and
    each tool of the real-time row is listed by exactly one of them where the layers list it, and on the AssetOpsBench rows by
    none where they do not; the rig's own action server lists every action whatever the switch."""
    config = preset_config(preset, diagnostics_server=CausalDiagnosis_mcp, time_tools=time_tools)
    servers = registered_servers(server_set, CausalDiagnosis_mcp)
    listed = [name for server in servers for name in contract_tools(server, config=config)]
    assert len(listed) == len(set(listed)), sorted(name for name in set(listed) if listed.count(name) > 1)
    clock_tools = [name for name, entry in layer_contract.entries(TASK_SERVER).items() if entry["row"] == real_time.NAME]
    assert clock_tools
    rig_set = TASK_SERVER not in servers
    for name in clock_tools:
        assert listed.count(name) == (1 if rig_set or config.time_tools else 0), (name, servers)


def test_the_framework_actions_cover_the_tools_of_assetopsbench():
    assert set(COVERS) == {"read_sensors", "get_failure_modes", "create_work_order", "get_fix_history"}
    assert layer_contract.ACTION_SERVER_NAME == TASK_SERVER


async def test_the_rig_action_server_lists_all_twelve_actions():
    names = [t.name for t in await build_server(DEFINITIONS_ONLY, record=False).list_tools()]
    assert names == list(contract.tools_of(contract.ACTION_SERVER))


@pytest.mark.parametrize("preset", PRESETS)
def test_a_row_with_the_mcp_serves_each_agent_kind_every_task_tool_of_the_row_but_those_its_declaration_withholds(preset):
    """The driver names the agent kind of a run as the agent design of its configuration. The task server of a row with the
    CausalDiagnosis MCP lists the task tools of the row without those that the declaration of that kind withholds, a row without
    the MCP lists the same tools for every kind, and the profile's tool table follows the listing."""
    from CausalDiagnosis.experiments.episode_runners import run_episodes
    from CausalDiagnosis.utils import frameworks

    declared = frameworks.agents()
    assert any(entry.get("withheld_tools") for entry in declared.values())  # some kind withholds a tool, so the check is not empty
    for CausalDiagnosis_mcp in (True, False):
        unnamed = layer_contract.tools_for(TASK_SERVER, preset_config(preset, diagnostics_server=CausalDiagnosis_mcp))
        for kind in run_episodes.AGENTS:
            args = run_episodes.build_parser().parse_args(["--config", preset, "--agent", kind, *([] if CausalDiagnosis_mcp else ["--no-diagnostics"])])
            config = run_episodes.configure(args)[1]
            withheld = declared.get(kind, {}).get("withheld_tools", ())
            assert config.agent_design == kind and set(withheld) <= set(layer_contract.entries(TASK_SERVER))
            listed = layer_contract.tools_for(TASK_SERVER, config)
            assert listed == (tuple(name for name in unnamed if name not in withheld) if CausalDiagnosis_mcp else unnamed), (kind, CausalDiagnosis_mcp)
            served = {name for server in (*AOB_SERVERS, TASK_SERVER) for name in layer_contract.tools_for(server, config)}
            assert {row["name"] for row in layer_contract.public_table(config)} == served | (DIAGNOSTICS_TOOLS if CausalDiagnosis_mcp else set())


def test_the_two_ports_of_ibm_alone_withhold_the_change_summary():
    """The change summary serves every agent kind on the rows with the CausalDiagnosis MCP but IBM's two ports, the agent kinds
    that reach the model on the completion route, which play those rows with every other task tool of the row."""
    from CausalDiagnosis.experiments.episode_runners import run_episodes
    from CausalDiagnosis.utils import frameworks

    withheld = {name: entry["withheld_tools"] for name, entry in frameworks.agents().items() if "withheld_tools" in entry}
    assert withheld == {name: ("summarize_changes_since",) for name in run_episodes.PAPER_ERA_AGENTS}
