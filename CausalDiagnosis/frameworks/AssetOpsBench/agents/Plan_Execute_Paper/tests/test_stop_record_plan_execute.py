"""The end record of a step agent of the Plan-Execute port that the end of the episode stops before any of its rounds was
reviewed (the stop_when switch of ReActXen's agents.py): the step agent is recorded with a review whose status names the stop, and
the run ends with the end of the episode and no error. A scripted stand-in for SGLang's completion routes answers every model call and the stand-in MCP
servers of the Agent-As-Tool port's tests answer every tool call."""
import asyncio

import pytest

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_registry
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests import stub_servers
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import ScriptedEndpoint, finish, step
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import REVIEW_OK
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.text_completion_route import active_route
from CausalDiagnosis.frameworks.AssetOpsBench.agents.ReActXen.agents.reviewer_agent.agent import ReviewerAgent
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.runner import PlanExecutePaperRunner, plan_agent
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.tests.test_plan_execute_paper import RIG_ASSET, RIG_START, VALID, plan

STOPPED = "Stopped: the episode ended"  # the status of the record, written out so that a change of its words changes this check
SECOND = ("List the IoT sites again.", "IoT Data Download", "None")  # a second plan step, which the end of the episode reaches first


def run_ending_at(servers, script, tmp_path, entry):
    """A run over the stand-in servers of a row whose driver ends the episode at its entry-th no_call step: (result, endpoint)."""
    launchers = stub_servers.write_launchers(tmp_path / "servers", servers)
    entries = []
    with ScriptedEndpoint(script) as ep:
        runner = PlanExecutePaperRunner(launchers, base_url=ep.base_url, api_key="local", model="granite-stand-in", log_path=tmp_path / "react_log.txt",  # pragma: allowlist secret
                                        example_start=RIG_START, example_asset=RIG_ASSET, on_idle=lambda: entries.append(1) or len(entries) == entry,
                                        example_ranked=stub_servers.ranked_stand_ins(RIG_ASSET, RIG_START))
        result = asyncio.run(runner.run("What IoT sites are available?"))
    return result, ep


# the work in its first round of the step agent without a step limit of its own, stopped inside that round and after its Finish
STOPS = {"inside the first round": step("I need the ranked causes.", "rank_root_causes", "top_k=3"),
         "after its Finish": finish("No cause is ranked yet")}


def without_a_limit():
    """(the name of the step agent that declares no step limit of its own (sub_agent_registry.NO_STEP_CAP), the first plan step,
    which names it)."""
    spec = next(s for s in sub_agent_registry.SURFACES["rig"] if s.max_steps == sub_agent_registry.NO_STEP_CAP)
    return spec.name, ("Rank the root causes.", plan_agent(spec)[0], "None")


@pytest.mark.parametrize("work", list(STOPS.values()), ids=list(STOPS))
def test_a_step_agent_stopped_by_the_end_of_the_episode_is_recorded_with_the_stop_as_its_review(tmp_path, work):
    """With the MCP the planning round takes the first no_call step and the step without a counted call of the step agent without
    a step limit of its own the second, which ends the episode: a call of the CausalDiagnosis MCP is no counted call, and neither is
    Finish."""
    agent, first = without_a_limit()
    result, ep = run_ending_at(("iot", "causal_diagnosis"), [plan(first, SECOND), VALID, *work], tmp_path, 2)
    assert result.error is None and result.end == "episode_over"
    assert result.step_agents[0]["agent"] == agent and result.step_agents[0]["metric"]["status"] == STOPPED
    assert ep.script == []  # no model call after the step that ended the episode


@pytest.mark.parametrize("work", list(STOPS.values()), ids=list(STOPS))
def test_a_step_agent_stopped_by_the_end_of_the_episode_ends_the_run_at_its_step(tmp_path, work):
    """The second plan step never starts, as when a call ends the episode inside the first (test_plan_execute_paper, the plan
    steps a run reached): one step reached, nothing logged, one step agent."""
    _, first = without_a_limit()
    result, ep = run_ending_at(("iot", "causal_diagnosis"), [plan(first, SECOND), VALID, *work], tmp_path, 2)
    assert (result.executed_steps, result.plan_steps, result.history, len(result.step_agents)) == (1, 2, [], 1)


def test_a_step_agent_with_a_review_of_its_own_returns_as_before_when_the_run_is_cut_after_it(tmp_path, monkeypatch):
    """A cut from outside (the route stopped, as a run cancelled at the end of its wall clock is) that lands after the reviewer's
    answer of the only plan step: the step agent keeps its review and returns its answer, the step is logged, and the run ends at
    the next model call, the summary, as it does without the stop record."""
    reviewed = ReviewerAgent.evaluate_response

    def then_cut(self, *args, **kwargs):
        review = reviewed(self, *args, **kwargs)
        active_route().stop("cancelled")
        return review

    monkeypatch.setattr(ReviewerAgent, "evaluate_response", then_cut)
    script = [plan(("List the IoT sites.", "IoT Data Download", "None")), VALID, *step("I need the sites.", "sites", "{}"),
              *finish("The sites are MAIN"), REVIEW_OK]
    result, ep = run_ending_at(("iot", "causal_diagnosis"), script, tmp_path, 0)  # entry 0: the driver never ends the episode
    assert result.error is None and result.end == "cancelled" and ep.script == []
    assert (result.executed_steps, [h["response"] for h in result.history]) == (1, ["The sites are MAIN"])
    assert result.step_agents[0]["metric"]["status"] == "Accomplished"
