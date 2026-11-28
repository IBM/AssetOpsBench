"""The end record of a ReActXen agent that the stop_when switch stops before any of its rounds was reviewed (the switch of the
header of agents.py): its run returns a review whose status names the stop and writes its metric and trajectory, where the
export read the missing review and raised AttributeError. A review of an earlier round stays, an agent that is never stopped
runs as without the switch, and on the Agent-As-Tool port a stopped sub-agent is recorded with the stop as its review and a
stopped supervisor ends the run with the end of the episode and no error.
A scripted stand-in for SGLang's completion routes answers every model call and stand-in MCP servers answer every tool call."""
import asyncio
import json

import pytest

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import react_tool_adapter, sub_agent_registry
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.supervisor_runner import MetaAgentRunner
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests import stub_servers
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import REVIEW_OK, ScriptedEndpoint, finish, step
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.test_meta_agent import RIG_ASSET, RIG_START
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.text_completion_route import CompletionRoute, activated
from CausalDiagnosis.frameworks.AssetOpsBench.agents.ReActXen.agents.react.agents import ReactReflectAgent
from CausalDiagnosis.frameworks.AssetOpsBench.agents.ReActXen.utils.tool_description import get_tool_description

STOPPED = "Stopped: the episode ended"  # the status of the record, written out so that a change of its words changes this check
REVIEW_KEYS = {"status", "reasoning", "suggestions"}  # the keys of a review that the port reads (Runtime.run_sub_agent)
NOT_DONE = '{"status": "Not Accomplished", "reasoning": "The history was not read.", "suggestions": "Read the history of MAIN."}\n(END OF RESPONSE)'
REFLECTION = " I should read the history of MAIN before I answer."
HISTORY = step("I need the history.", "history", "site_name=MAIN")


def stop_after_first_step(agent):
    return agent.step_n > 1


def stop_after_finish(agent):
    return agent.is_finished()


def stop_in_a_later_round(agent):
    return agent.total_reflection_round >= 1 and agent.step_n > 1


def played(script, rounds, max_steps, stop):
    """(agent, the review its run returned, the continuations left) of a ReactReflectAgent with the keywords of the port's
    sub-agents (agent_builders.build_sub_agent) over one tool, with rounds reflexion rounds (the ports run one, ReActXen's
    default is three) and stop_when stop(agent), or no stop_when when stop is None, as upstream."""
    schema = {"properties": {"site_name": {"type": "string"}}, "required": ["site_name"]}
    tools = [react_tool_adapter.mcp_tool("history", "Return the telemetry of a site.", schema, lambda arguments: '{"observations": []}')]
    built = []
    with ScriptedEndpoint(script) as ep, activated(CompletionRoute(ep.base_url, "local", "granite-stand-in")):
        agent = ReactReflectAgent(question="read the history of MAIN", key="", cbm_tools=tools, tool_desc=get_tool_description(tools),
                                  max_steps=max_steps, react_llm_model_id="granite-stand-in", reflect_llm_model_id="granite-stand-in",
                                  react_example="", num_reflect_iteration=rounds, handle_context_length_overflow=True,
                                  apply_loop_detection_check=True, log_structured_messages=True, early_stop=True, enable_agent_ask=True,
                                  debug=False, stop_when=None if stop is None else (lambda: stop(built[0])))
        built.append(agent)
        review = agent.run()
    return agent, review, ep.script


@pytest.mark.parametrize("script, rounds, max_steps, stop", [
    (HISTORY, 1, 3, stop_after_first_step),  # stopped at the step after its first, inside the round
    (finish("The history of MAIN is empty"), 1, 3, stop_after_finish),  # stopped when its Finish ends the round
    ([*HISTORY, REFLECTION, *HISTORY], 2, 1, stop_in_a_later_round),  # a first round that ends unfinished reflects without a review
], ids=["inside the first round", "after its Finish", "in a later round after an unfinished one"])
def test_an_agent_stopped_before_any_review_returns_the_stop_as_its_review_and_writes_its_record(script, rounds, max_steps, stop):
    agent, review, left = played(list(script), rounds, max_steps, stop)
    assert set(review) == REVIEW_KEYS and review["status"] == STOPPED and agent.final_review == review
    assert agent.metric["status"] == STOPPED and agent.metric["num_reflect_iteration"] == rounds
    assert agent.reviews == [] and agent.trajectory["reviews"] == [] and left == []  # no reviewer call after the stop


def test_a_stop_after_a_reviewed_round_keeps_the_reviewers_review():
    """The first round finishes, the reviewer finds it not accomplished, the agent reflects and is stopped in its second round:
    its review is the reviewer's, as without this record."""
    script = [*HISTORY, *finish("No history"), NOT_DONE, REFLECTION, *HISTORY]
    agent, review, left = played(script, 2, 3, stop_in_a_later_round)
    assert review == json.loads(NOT_DONE.split("\n")[0]) and agent.metric["status"] == "Not Accomplished"
    assert len(agent.reviews) == 1 and left == []


def without_wall_time(metric):
    """The metric without total_execution_time, the wall time of the run in minutes (ReactReflectAgent.run)."""
    return {key: value for key, value in metric.items() if key != "total_execution_time"}


@pytest.mark.parametrize("script, rounds", [
    ([*HISTORY, *finish("No history"), REVIEW_OK], 1),
    ([*HISTORY, *finish("No history"), NOT_DONE, REFLECTION, *HISTORY, *finish("The history of MAIN is empty"), REVIEW_OK], 2),
], ids=["one round", "a reviewed round and a second one"])
def test_an_agent_that_is_never_stopped_runs_as_without_the_switch(script, rounds):
    (upstream, upstream_review, upstream_left), (switched, review, left) = (played(list(script), rounds, 3, stop) for stop in (None, lambda agent: False))
    assert review == upstream_review and set(review) == REVIEW_KEYS and review["status"] != STOPPED and left == upstream_left == []
    assert without_wall_time(switched.metric) == without_wall_time(upstream.metric) and switched.trajectory == upstream.trajectory
    assert switched.reviews == upstream.reviews and switched.answer == upstream.answer


def run_ending_at(servers, script, tmp_path, entry):
    """A run over the stand-in servers of a row whose driver ends the episode at its entry-th no_call step: (result, endpoint)."""
    launchers = stub_servers.write_launchers(tmp_path / "servers", servers)
    entries = []
    with ScriptedEndpoint(script) as ep:
        runner = MetaAgentRunner(launchers, base_url=ep.base_url, api_key="local", model="granite-stand-in", log_path=tmp_path / "react_log.txt",  # pragma: allowlist secret
                                 example_start=RIG_START, example_asset=RIG_ASSET, on_idle=lambda: entries.append(1) or len(entries) == entry,
                                 example_ranked=stub_servers.ranked_stand_ins(RIG_ASSET, RIG_START))
        result = asyncio.run(runner.run("What IoT sites are available?"))
    return result, ep


def sub_agent_stopped():
    """The supervisor delegates to the agent that declares no step limit of its own (sub_agent_registry.NO_STEP_CAP), whose
    Finish, no counted call, takes a no_call step."""
    agent = next(s.name for s in sub_agent_registry.SURFACES["rig"] if s.max_steps == sub_agent_registry.NO_STEP_CAP)
    return [*step("I need the ranked causes.", agent, "request=rank the root causes"), *finish("No cause is ranked yet")]


def test_a_sub_agent_stopped_by_the_end_of_the_episode_is_recorded_with_the_stop_as_its_review(tmp_path):
    """With the MCP the Finish of the sub-agent without a step limit of its own takes a no_call step, which ends the episode: the
    sub-agent is recorded with the stop as its review, and the run ends with the end of the episode and no error."""
    result, ep = run_ending_at(("iot", "causal_diagnosis"), sub_agent_stopped(), tmp_path, 1)
    assert result.error is None and result.end == "episode_over"
    [sub_agent] = result.sub_agents
    assert sub_agent["review"]["status"] == sub_agent["metric"]["status"] == STOPPED and set(sub_agent["review"]) == REVIEW_KEYS
    assert ep.script == []


def test_a_supervisor_stopped_by_the_end_of_the_episode_ends_the_run_without_an_error(tmp_path):
    """Without the MCP the supervisor's step whose sub-agent made no counted call takes the no_call step before the next one,
    which ends the episode: the supervisor stops there with the stop as its review."""
    script = [*step("I need the list of sites.", "IoTAgent", "request=list all the sites"), *finish("No site is listed yet"), REVIEW_OK]
    result, ep = run_ending_at(("iot",), script, tmp_path, 1)
    assert result.error is None and result.end == "episode_over" and result.react_steps == 2
    assert result.react_trajectory["overall_metric"]["status"] == STOPPED and result.sub_agents[0]["review"]["status"] == "Accomplished"
    assert ep.script == []


def test_a_sub_agent_stopped_by_the_end_of_the_episode_ends_the_run_at_the_supervisors_step(tmp_path):
    """The run ends at the supervisor's step with the count of a run whose call ends the episode there (test_meta_agent, the run
    stops when the environment ends the episode: the supervisor's step 1 counts as done), and no model call follows it."""
    script = sub_agent_stopped()
    result, ep = run_ending_at(("iot", "causal_diagnosis"), script, tmp_path, 1)
    assert result.end == "episode_over" and result.react_steps == 2 and len(ep.completions()) == len(script)
