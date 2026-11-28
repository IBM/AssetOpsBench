"""The reply limit of Plan-Execute on a run with the CausalDiagnosis MCP, by the kind of call (text_completion_route.CompletionRoute,
reply_room): an action of a step agent carries the room the served context leaves its prompt, and the planner, the reviewer of a
plan, the thoughts and the review of a step agent and the summarizer carry the paper's max_tokens, the request of a run without
the MCP."""
import pytest

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.text_completion_route import PAPER_DECODING
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper import workflow
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.tests.test_plan_execute_paper import ROWS, VALID, agent_step, plan, run_on

CONTEXT = 131072  # the served context of the scripted endpoint
ROOM = ("action",)  # the kind of call that asks for the room on a run with the MCP, written here apart from the route's ROOM_KINDS


@pytest.mark.parametrize("servers", ROWS.values(), ids=ROWS.keys())
def test_on_a_run_of_plan_execute_only_an_action_of_a_step_agent_carries_the_room(tmp_path, servers):
    script = [plan(("List the IoT sites.", "IoT Data Download", "None")), VALID, *agent_step("I need the sites.", "sites", "{}", "The sites are MAIN"), "MAIN"]
    runner, result, ep, _ = run_on(servers, script, tmp_path)
    mcp = "causal_diagnosis" in servers
    bodies, calls = ep.completions(), runner.calls
    assert result.error is None and result.end == "finish" and len(bodies) == len(calls)
    roles = [(call["agent"], call["kind"]) for call in calls]
    assert {(workflow.PLANNER, "other"), (workflow.REVIEWER, "review"), (workflow.SUMMARIZER, "review")} <= set(roles)
    assert {kind for _, kind in roles} > set(ROOM)  # the step agent's actions beside every other kind of the run
    expected = [CONTEXT - len(body["prompt"].split()) - 2 if mcp and kind in ROOM else PAPER_DECODING["max_tokens"]
                for body, (_, kind) in zip(bodies, roles)]
    assert [body["max_tokens"] for body in bodies] == expected == [call["max_tokens"] for call in calls]
    tokenized = {body["prompt"] for path, body in ep.requests if path.endswith("/v1/tokenize")}
    assert [body["prompt"] in tokenized for body in bodies] == [mcp and kind in ROOM for _, kind in roles]  # only an action asks for its count
    # the planner, which passes no stop list, and the summarizer, whose prompt shows no stop string, keep the paper's limit
    assert [call["max_tokens"] for call in calls if call["agent"] in (workflow.PLANNER, workflow.SUMMARIZER)] == [PAPER_DECODING["max_tokens"]] * 2
