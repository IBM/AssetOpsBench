"""The no_call steps of the two IBM ports on a row with the CausalDiagnosis MCP and on its twin without it: an agent with a step
limit of its own, which both rows register, takes the same no_call steps on both rows, whether its steps call a tool of the
environment or make no counted call, and only an agent without a step limit of its own, which only the row with the MCP
registers, takes one for each of its ReAct steps without a counted call, so that the episode's step cap ends a run of it that
never writes Finish, with the end of the episode and no error. A stand-in model plays the same delegation on both rows: the
supervisor, or the plan, hands a request to the agent under test, and the driver's no_call entry is counted."""
import pytest

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_registry
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests import stub_servers, test_step_caps_by_row as aat
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import REVIEW_OK
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.test_meta_agent import ROWS, run_on as run_supervisor
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.test_stop_record import STOPPED, run_ending_at as supervisor_ending_at
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper import runner as runner_module
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.tests import test_step_caps_by_row_plan_execute as pe
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.tests.test_plan_execute_paper import VALID, plan, run_on as run_planner
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.tests.test_stop_record_plan_execute import run_ending_at as planner_ending_at

FINISH_AT = 3  # the step at which the agent under test writes Finish, below every step limit of the registry
PORTS = ("agent_as_tool", "plan_execute")
ACTS = {"a counted call at every step": aat.varying_call, "no counted call": aat.wander}


def step_agent_model(agent, finish_at, act):
    """The stand-in model of a Plan-Execute run whose one-step plan gives pe.FIRST to agent, which plays act until it writes Finish
    at finish_at; the reviewer accepts the plan and the step agent's answer, and the summarizer answers."""
    def answer(body):
        prompt, kind = body["prompt"], aat.kind_of(body)
        if kind == "other":
            return plan((pe.FIRST, agent, "None"))
        if kind == "review":
            return VALID if prompt.startswith(pe.REVIEWER_HEAD) else "MAIN" if prompt.startswith(pe.SUMMARIZER_HEAD) else REVIEW_OK
        return aat.react_reply(body, finish_at, act)
    return answer


def played(port, servers, agent, act, tmp_path, finish_at=FINISH_AT):
    """The end, the model calls by agent and kind, the calls of the agent's server and the no_call entries of a run on these servers
    in which the agent answers one delegation."""
    if port == "agent_as_tool":
        answer = aat.model(aat.delegate(agent), (finish_at, act))
        runner, result, _, entries = run_supervisor(servers, aat.script(finish_at + sub_agent_registry.SUPERVISOR_STEPS)(answer), tmp_path)
    else:
        answer = step_agent_model(runner_module.plan_agent(aat.spec_of(agent))[0], finish_at, act)
        runner, result, _, entries = run_planner(servers, [answer] * (4 * finish_at + 20), tmp_path)
    server = aat.spec_of(agent).servers[0]
    return {"end": result.end, "error": result.error, "calls": [(c["agent"], c["kind"]) for c in runner.calls],
            "server_calls": [(c["tool"], c["arguments"]) for c in stub_servers.calls(tmp_path / "servers") if c["server"] == server],
            "entries": len(entries)}


@pytest.mark.parametrize("act", ACTS.values(), ids=ACTS.keys())
@pytest.mark.parametrize("agent", aat.TWINS)
@pytest.mark.parametrize("port", PORTS)
def test_an_agent_with_a_step_limit_takes_the_same_no_call_steps_on_both_rows(tmp_path, port, agent, act):
    """Whether its steps call a tool of the environment or make no counted call, the agent and the run around it play the same
    calls and take the same no_call steps on the row with the MCP as on its twin."""
    rows = aat.twin_rows(agent)
    with_mcp, without = (played(port, rows[row], agent, act, tmp_path / str(index)) for index, row in enumerate(("with the MCP", "control: without it")))
    assert with_mcp["end"] == "finish" and with_mcp["error"] is None and with_mcp["entries"] >= 1
    assert with_mcp == without


@pytest.mark.parametrize("agent", aat.ADDED)
@pytest.mark.parametrize("port", PORTS)
def test_every_react_step_without_a_counted_call_of_an_agent_without_a_step_limit_takes_a_no_call_step(tmp_path, port, agent):
    """The agent calls a tool of its server, which is no counted call, at every step before its Finish: each of its FINISH_AT steps
    takes a no_call step, beyond the no_call steps that the run around it takes on the twin row with an agent that calls a tool of
    the environment at every step, the steps of the supervisor or of the planner, which the agent's steps leave as they are."""
    added = played(port, ROWS["with the MCP"], agent, aat.varying_call, tmp_path / "added")
    twin = played(port, ROWS["control: without it"], aat.TWINS[0], aat.varying_call, tmp_path / "twin")
    assert added["end"] == "finish" and len(added["server_calls"]) == FINISH_AT - 1
    assert added["entries"] == twin["entries"] + FINISH_AT


@pytest.mark.parametrize("agent", aat.ADDED)
@pytest.mark.parametrize("port", PORTS)
def test_the_step_cap_of_the_episode_ends_an_agent_without_a_step_limit_that_never_writes_finish(tmp_path, port, agent):
    """The agent calls a tool of its server at every step and never writes Finish, and the driver ends the episode at a no_call
    step past the largest step limit of the supervisor and of every agent of the surface: the agent stops at the step whose
    no_call step ended the episode, it is recorded with the stop as its review, and the run ends with the end of the episode and
    no error, with no model call after that step."""
    finite = [s.max_steps for s in sub_agent_registry.SURFACES["rig"] if s.kind == "react" and s.max_steps != sub_agent_registry.NO_STEP_CAP]
    entry = max(finite + [sub_agent_registry.SUPERVISOR_STEPS, runner_module.STEP_AGENT_STEPS]) + aat.PAST_THE_LIMIT
    never = 10 * entry  # a Finish step the run never reaches
    if port == "agent_as_tool":
        answer = aat.model(aat.delegate(agent), (never, aat.varying_call))
        result, ep = supervisor_ending_at(ROWS["with the MCP"], aat.script(entry + sub_agent_registry.SUPERVISOR_STEPS)(answer), tmp_path, entry)
        records, before = result.sub_agents, 0
    else:
        answer = step_agent_model(runner_module.plan_agent(aat.spec_of(agent))[0], never, aat.varying_call)
        result, ep = planner_ending_at(ROWS["with the MCP"], [answer] * (4 * entry + 20), tmp_path, entry)
        records, before = result.step_agents, 1  # the planning round takes the first no_call step
    server = aat.spec_of(agent).servers[0]
    calls = [c for c in stub_servers.calls(tmp_path / "servers") if c["server"] == server]
    assert result.error is None and result.end == "episode_over"
    assert len(records) == 1 and records[0]["metric"]["status"] == STOPPED
    assert len(calls) == entry - before  # one call at each step, the last of which took the no_call step that ended the episode
    last = ep.completions()[-1]  # the action of that step: no model call follows it
    assert aat.kind_of(last) == "action" and aat.asked(last["prompt"], aat.REQUEST if port == "agent_as_tool" else pe.FIRST)
