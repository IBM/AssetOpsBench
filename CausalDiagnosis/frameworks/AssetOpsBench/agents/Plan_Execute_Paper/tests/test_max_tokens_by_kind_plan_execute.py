"""The max_tokens of Plan-Execute by the kind of call: the planner, the reviewer of a plan, the thoughts, the actions and the review
of a step agent and the summarizer carry the paper's max_tokens, and the planner and the reviewer PLAN_MAX_TOKENS, with the
CausalDiagnosis MCP as without it, and the prompt of no request is counted."""
import pytest

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_registry
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.text_completion_route import PAPER_DECODING
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper import workflow
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.runner import plan_agent
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.tests.test_plan_execute_paper import ROWS, VALID, agent_step, plan, run_on


@pytest.mark.parametrize("servers", ROWS.values(), ids=ROWS.keys())
def test_on_a_run_of_plan_execute_every_call_carries_the_papers_max_tokens(tmp_path, servers):
    [sites] = [s for s in sub_agent_registry.registration(ROWS["control: without it"], "rig") if s.kind == "react"]  # the agent whose server answers sites
    script = [plan(("List the IoT sites.", plan_agent(sites)[0], "None")), VALID, *agent_step("I need the sites.", "sites", "{}", "The sites are MAIN"), "MAIN"]
    runner, result, ep, _ = run_on(servers, script, tmp_path)
    bodies, calls = ep.completions(), runner.calls
    assert result.error is None and result.end == "finish" and len(bodies) == len(calls)
    roles = [(call["agent"], call["kind"]) for call in calls]
    assert {(workflow.PLANNER, "planner"), (workflow.REVIEWER, "review"), (workflow.SUMMARIZER, "summary")} <= set(roles)
    assert "action" in {kind for _, kind in roles}
    expected = [workflow.call_max_tokens(call["agent"], PAPER_DECODING["max_tokens"]) for call in calls]
    assert [body["max_tokens"] for body in bodies] == expected == [call["max_tokens"] for call in calls]
    assert set(expected) == {PAPER_DECODING["max_tokens"], workflow.PLAN_MAX_TOKENS}
    tokenized = {body["prompt"] for path, body in ep.requests if path.endswith("/v1/tokenize")}
    assert not tokenized & {body["prompt"] for body in bodies}
