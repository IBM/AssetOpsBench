"""The task text and the agent listings of the two paper-era ports name each server alike: every server that the question of an
AssetOpsBench row names appears in at most one agent description of the supervisor's listing (Agent-As-Tool) and of the planner's
(Plan-Execute), and in exactly one, that of the agent registered on it, where the port wrote that description; a description that
IBM wrote stays as IBM wrote it. The CausalDiagnosisAgent's description names the diagnostics server by the question's name and
lists its tools.

The servers that a question names are read from the question and the tool registry, never listed here: a served server whose name
the question writes as a word, and a server that the question names "<word> server" whose sentence lists every tool of a served
server. The questions are rendered on every preset of the grid files at guidance 1 to 3, with and without the CausalDiagnosis MCP,
and the listings as the runners write them for the servers of the row with the tools that the registry lists for the
configuration; a scripted run of each port on the stand-in servers shows that a prompt sent to the model carries that listing."""
import re
from types import SimpleNamespace

import pytest

from CausalDiagnosis.environment.Causal_Diagnosis_Environment.tests.conftest import world  # noqa: F401 - the recorded cycles, skipped in a clone that states that it holds no data
from CausalDiagnosis.experiments.episode_runners.servers_of_a_run import CAUSAL_SERVER, contract_tools, registered_servers
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_registry
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.agent_builders import supervisor_tools
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.sub_agent_runtime import Runtime
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.test_meta_agent import ROWS, SITES_RUN, run_on as run_supervisor
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper import workflow
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.runner import AGENT_HIVE, plan_agent
from CausalDiagnosis.frameworks.AssetOpsBench.agents.ReActXen.utils.tool_description import get_tool_description
from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.tests.test_briefing_levels import question
from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.tests.test_tool_levels import PRESETS

SUPERVISOR_LINE = re.compile(r"^\(\d+\) (\w+)\[[^\]\n]*\] : (.*)$", re.MULTILINE)  # a tool of ReActXen's listing (get_tool_description)
PLANNER_ENTRY = re.compile(r"^\(\d+\) Agent name: (.*)\nAgent description: (.*)$", re.MULTILINE)  # an agent of workflow.agent_descriptions
NAMED_SERVER = re.compile(r"\b(?:the|an?) (\w+) server\b", re.IGNORECASE)
SURFACE = "rig"  # the port surface of the sub-agents of the AssetOpsBench rows


def mentions(text, word):
    return re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE) is not None


def servers_named(text, served):
    """{the word the question names a server by: the served server}, served being {server: its tool names} for the row."""
    named = {server: server for server in served if mentions(text, server)}
    sentences = re.split(r"(?<=\.)\s+", text)
    for word in {w.lower() for w in NAMED_SERVER.findall(text)} - set(served):
        listing = [s for s in sentences if re.search(rf"\b{re.escape(word)} server\b", s, re.IGNORECASE)]
        owners = [server for server, tools in served.items() if tools and any(all(mentions(s, t) for t in tools) for s in listing)]
        if owners:
            assert len(owners) == 1, (word, owners)
            named[word] = owners[0]
    return named


def listings(servers, config):
    """{port: [(listed name, description, spec)]} as the runners write the listing of the agents for these servers, each
    server holding the tools the registry lists for the configuration."""
    definitions = {s: [SimpleNamespace(name=t, description="", inputSchema={}) for t in sorted(contract_tools(s, config=config))] for s in servers}
    specs = [s for s in sub_agent_registry.registration(servers, SURFACE) if s.kind == "react"]
    runtime = Runtime(None, None, definitions, None, None)
    by_name = {s.name: s for s in specs}
    supervisor = [(name, description, by_name[name]) for name, description in SUPERVISOR_LINE.findall(get_tool_description(supervisor_tools(specs, runtime)))
                  if name in by_name]
    agents = [workflow.PlanAgent(*plan_agent(s), [], None) for s in specs]
    planner = [(name, description, spec) for (name, description), spec in zip(PLANNER_ENTRY.findall(workflow.agent_descriptions(agents)), specs)]
    assert [n for n, _, _ in supervisor] == [s.name for s in specs] and len(planner) == len(specs)
    return {"agent_as_tool": supervisor, "plan_execute": planner}


def written_by_ibm(port, spec):
    """Whether the description of spec in the listing of port is IBM's text: the paper's on Agent-As-Tool, AgentHive's on
    Plan-Execute."""
    if port == "agent_as_tool":
        return spec.name in sub_agent_registry.PAPER and spec.description == sub_agent_registry.PAPER[spec.name][0]
    return plan_agent(spec) == AGENT_HIVE.get(spec.name)


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("CausalDiagnosis_mcp", (False, True))
@pytest.mark.parametrize("level", (1, 2, 3))
def test_every_server_the_question_names_appears_in_one_listed_agent_description(world, preset, CausalDiagnosis_mcp, level):
    text, config = question(world, preset, CausalDiagnosis_mcp, level)
    servers = registered_servers("aob", CausalDiagnosis_mcp)
    served = {server: frozenset(contract_tools(server, config=config)) for server in servers}
    named = servers_named(text, served)
    if CausalDiagnosis_mcp and level >= 2:
        assert CAUSAL_SERVER in named.values()  # the case under test: the question names the diagnostics server
    for port, listing in listings(servers, config).items():
        for word, server in named.items():
            naming = [name for name, description, _ in listing if mentions(description, word)]
            owner = [(name, spec) for name, _, spec in listing if server in spec.servers]
            assert len(owner) == 1 and len(naming) <= 1, (port, word, naming)
            if not written_by_ibm(port, owner[0][1]):
                assert naming == [owner[0][0]], (port, word, naming)
            else:
                assert naming in ([], [owner[0][0]]), (port, word, naming)
        if CausalDiagnosis_mcp:
            causal = next(description for _, description, spec in listing if CAUSAL_SERVER in spec.servers)
            assert all(mentions(causal, tool) for tool in served[CAUSAL_SERVER]), (port, causal)


def causal_description(prompt, entry, name):
    found = [description for listed, description in entry.findall(prompt) if listed == name]
    assert len(found) == 1
    return found[0]


def test_the_prompts_sent_on_a_row_with_the_mcp_carry_the_description_that_lists_the_tools_of_its_server(tmp_path):
    """A scripted run of each port on the stand-in servers of the row with the MCP: the first supervisor prompt and the planner's
    and the plan reviewer's prompts carry the CausalDiagnosisAgent's description of the registry, which lists the tools of its
    server."""
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.tests.test_plan_execute_paper import VALID, agent_step, plan, run_on as run_planner

    _, _, supervisor_ep, _ = run_supervisor(ROWS["with the MCP"], list(SITES_RUN), tmp_path / "aat")
    [sites] = [s for s in sub_agent_registry.registration(ROWS["control: without it"], SURFACE) if s.kind == "react"]  # the agent whose server answers sites
    script = [plan(("List the IoT sites.", plan_agent(sites)[0], "None")), VALID, *agent_step("I need the sites.", "sites", "{}", "The sites are MAIN"), "MAIN"]
    _, _, planner_ep, _ = run_planner(ROWS["with the MCP"], script, tmp_path / "pe")
    spec = next(s for s in sub_agent_registry.SURFACES[SURFACE] if CAUSAL_SERVER in s.servers)
    sent = [causal_description(supervisor_ep.completions()[0]["prompt"], SUPERVISOR_LINE, spec.name),
            *(causal_description(body["prompt"], PLANNER_ENTRY, plan_agent(spec)[0]) for body in planner_ep.completions()[:2])]
    assert sent == [spec.description] * 3
    assert all(mentions(spec.description, tool) for tool in contract_tools(CAUSAL_SERVER))
