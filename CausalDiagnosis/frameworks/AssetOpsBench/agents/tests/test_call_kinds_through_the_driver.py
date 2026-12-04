"""The kinds of call through the driver that ships: one scripted episode of each port on the base row, which lists the
CausalDiagnosis MCP, played by run_episodes with a scripted stand-in for SGLang's completion routes in place of a model. The
Plan-Execute episode plans one step and no end of the task, so its workflow runs the summarizer after that step and the driver
ends the episode with the runner's answer. Every call that the driver records in llm_calls.json has a kind that the route names,
the planner and the summarizer of Plan-Execute included, and every recorded max_tokens is the caller's, the paper's 500, as every
request carries. No network, no model."""
import importlib.util
from pathlib import Path

import pytest

from CausalDiagnosis.datasets.hyd_1.hyd_1_tables import default_facts_path
from CausalDiagnosis.utils.json_files import read_json

if not Path(default_facts_path()).exists():
    pytest.skip("no data file in this clone, as ASSETS_WITHOUT_DATA=1 states", allow_module_level=True)
if importlib.util.find_spec("mcp") is None:
    pytest.skip("needs the mcp package", allow_module_level=True)

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_registry
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import REVIEW_OK, finish, step
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.text_completion_route import KINDS, PAPER_DECODING
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper import workflow
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.runner import plan_agent
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.tests.test_plan_execute_paper import VALID, plan
from CausalDiagnosis.frameworks.AssetOpsBench.agents.tests import test_agent_as_tool_driver as agent_as_tool
from CausalDiagnosis.frameworks.AssetOpsBench.agents.tests import test_plan_execute_driver as plan_execute

OTHER = "other"  # the kind of a call that the route cannot name
# the two kinds that the stop list alone does not name, written here from the names and the stop list of Plan-Execute's workflow
NAMED = {(workflow.PLANNER, ()): "planner", (workflow.SUMMARIZER, tuple(workflow.END_OF_RESPONSE)): "summary"}
IOT = next(s for s in sub_agent_registry.SURFACES["rig"] if s.kind == "react" and s.servers[0] == "iot")  # the agent whose server answers sites
AGENT_AS_TOOL_SCRIPT = [*step("I need the sites.", IOT.name, "request=list all the sites"),
                        *step("I need the sites tool.", "sites", "{}"), *finish("The sites are MAIN"), REVIEW_OK,
                        *step("I should end the task.", "TaskAgent", "request=end the task with the summary no repair was made"),
                        *step("I need to end the task.", agent_as_tool.END_TASK, "summary=no repair was made")]
PLAN_EXECUTE_SCRIPT = [plan(("List the IoT sites.", plan_agent(IOT)[0], "None")), VALID, *step("I need the sites.", "sites", "{}"),
                       *finish("The sites are MAIN"), REVIEW_OK, "The IoT site is MAIN"]


def expected_kind(call):
    stop = tuple(call["stop"] or ())
    return NAMED.get((call["agent"], stop)) or KINDS.get(stop, OTHER)


def _agent_as_tool(tmp_path, monkeypatch):
    return agent_as_tool._play(tmp_path, monkeypatch, AGENT_AS_TOOL_SCRIPT, ["--config", "base"])


def _plan_execute(tmp_path, monkeypatch):
    return plan_execute._play(tmp_path, monkeypatch, PLAN_EXECUTE_SCRIPT, ["--config", "base"])


@pytest.mark.parametrize("play", (_agent_as_tool, _plan_execute), ids=("agent_as_tool", "plan_execute"))
def test_every_call_the_driver_records_has_a_named_kind_and_the_callers_max_tokens(tmp_path, monkeypatch, play):
    run_dir, rows, meta, ep = play(tmp_path, monkeypatch)
    assert meta["servers"][-1] == "causal_diagnosis" and len(rows) == 1 and rows[0]["error"] == "", rows
    calls = [call for call in read_json(run_dir / "seed000000" / "llm_calls.json") if "reply" in call]
    bodies = ep.completions()
    assert calls and [call["prompt"] for call in calls] == [body["prompt"] for body in bodies] and not ep.script
    kinds = [call["kind"] for call in calls]
    assert OTHER not in kinds and kinds == [expected_kind(call) for call in calls] and "action" in kinds
    assert [call["max_tokens"] for call in calls] == [body["max_tokens"] for body in bodies] == [workflow.call_max_tokens(call["agent"], PAPER_DECODING["max_tokens"]) for call in calls]
    if play is _plan_execute:
        roles = [(call["agent"], call["kind"]) for call in calls]
        assert {(workflow.PLANNER, "planner"), (workflow.REVIEWER, "review"), (workflow.SUMMARIZER, "summary")} <= set(roles)
        # the summarizer ran after the plan's one step, and its reply is the episode's answer
        assert roles[-1] == (workflow.SUMMARIZER, "summary") and calls[-1]["reply"].startswith(PLAN_EXECUTE_SCRIPT[-1])
