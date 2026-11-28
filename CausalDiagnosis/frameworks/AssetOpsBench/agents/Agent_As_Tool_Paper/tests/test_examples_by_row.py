"""The examples that the two IBM ports show on a row with the CausalDiagnosis MCP: only an agent that only such a row registers
shows its examples, and the supervisor's of it, written for the asset of the run (sub_agent_registry.mcp_row, row_for), and every
agent that the row without the MCP registers too shows them as there. The end to end check on the driver's rows is in
CausalDiagnosis/frameworks/AssetOpsBench/agents/tests/test_plan_execute_driver.py."""
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_registry
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests import stub_servers, test_step_caps_by_row as aat
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.test_meta_agent import RIG_ASSET, RIG_START

# every server of the rig surface, with the CausalDiagnosis MCP and without it
WITHOUT = tuple(dict.fromkeys(server for s in sub_agent_registry.SURFACES["rig"] for server in s.servers if server != sub_agent_registry.CAUSAL_SERVER))
WITH = WITHOUT + (sub_agent_registry.CAUSAL_SERVER,)
TWINS, ADDED = aat.twins_and_added(WITH, WITHOUT)


def test_the_servers_register_an_agent_only_with_the_mcp_and_a_twin_of_every_other_agent():
    assert ADDED and set(TWINS) == {s.name for s in sub_agent_registry.registration(WITHOUT, "rig") if s.kind == "react"}


def test_only_an_agent_that_only_a_row_with_the_mcp_registers_shows_the_mcp_row_of_the_run():
    """row_for gives the McpRow of the run to the agents that only the row with the MCP registers and None to every other agent,
    and None on a run without one."""
    row = sub_agent_registry.mcp_row(WITH, RIG_ASSET, RIG_START, stub_servers.ranked_stand_ins(RIG_ASSET, RIG_START))
    specs = sub_agent_registry.registration(WITH, "rig")
    assert {s.name for s in specs if sub_agent_registry.row_for(s, row) is row} == set(ADDED)
    assert all(sub_agent_registry.row_for(s, row) is None for s in specs if s.name not in ADDED)
    assert all(sub_agent_registry.row_for(s, None) is None for s in specs)


def test_the_supervisor_shows_each_twin_as_on_the_row_without_the_mcp_and_the_added_agent_for_the_asset_of_the_run():
    """The merged supervisor examples of the row with the MCP hold the supervisor's examples of every twin as they stand without an
    McpRow and those of the added agent as written for the McpRow of the run; some twin has examples that an McpRow would rewrite,
    so the check is not empty."""
    row = sub_agent_registry.mcp_row(WITH, RIG_ASSET, RIG_START, stub_servers.ranked_stand_ins(RIG_ASSET, RIG_START))
    specs = sub_agent_registry.registration(WITH, "rig")
    merged = sub_agent_registry.merged_examples(specs, row)
    twins = [s for s in specs if s.name not in ADDED]
    assert any(s.supervisor_examples_for(row) != s.supervisor_examples_for() for s in twins)
    assert all(s.supervisor_examples_for() in merged for s in twins if s.supervisor_examples_for())
    assert all(s.supervisor_examples_for(row) not in merged for s in twins if s.supervisor_examples_for(row) != s.supervisor_examples_for())
    added = [s.supervisor_examples_for(row) for s in specs if s.name in ADDED]
    assert added and all(text and text in merged for text in added)
