"""The step limit of the step agents of Plan-Execute on a row with the CausalDiagnosis MCP and on its twin without it: every step
agent that both rows register keeps AgentHive's limit of the rows without the MCP (runner.STEP_AGENT_STEPS), an agent that only
the row with the MCP registers has none of its own, and each of its steps without a counted call takes a no_call step. The stand-in model of the Agent-As-Tool tests answers every request from its prompt: a
step agent never writes Finish before a few steps past its limit, so a run that ignores the limit runs on and one that keeps it
hands back at the limit, and the next step of the plan starts."""
import pytest

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_registry, supervisor_runner
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests import stub_servers
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import REVIEW_OK
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.test_step_caps_by_row import (ADDED, PAST_THE_LIMIT, TWINS, asked, kind_of,
                                                                                                         react_reply, twin_rows, varying_call)
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper import prompts, runner as runner_module
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.tests.test_plan_execute_paper import ROWS, VALID, plan, run_on

FIRST, SECOND = "Read every part of the records.", "Name what the records hold."  # the tasks of the two steps of the plan
REVIEWER_HEAD, SUMMARIZER_HEAD = (template.split("{")[0] for template in (prompts.REVIEWER, prompts.SUMMARIZER))


def model(agent, finish_first_at):
    """The stand-in model of a run whose plan gives FIRST and then SECOND to agent: the reviewer accepts the plan, the summarizer
    answers, a step agent's review is accepted, the step agent of FIRST writes Finish at step finish_first_at and that of SECOND
    after one call."""
    def answer(body):
        prompt, kind = body["prompt"], kind_of(body)
        if kind == "other":
            return plan((FIRST, agent, "None"), (SECOND, agent, "None"))
        if kind == "review":
            return VALID if prompt.startswith(REVIEWER_HEAD) else "MAIN" if prompt.startswith(SUMMARIZER_HEAD) else REVIEW_OK
        return react_reply(body, finish_first_at if asked(prompt, FIRST) else 2, varying_call)
    return answer


def play(servers, spec, tmp_path, finish_at=None):
    """A run whose plan gives both steps to the step agent of spec; that of FIRST writes Finish at finish_at, by default a few
    steps past AgentHive's limit."""
    finish_at = runner_module.STEP_AGENT_STEPS + PAST_THE_LIMIT if finish_at is None else finish_at
    name = runner_module.plan_agent(spec)[0]
    answer = model(name, finish_at)
    runner, result, ep, entries = run_on(servers, [answer] * (4 * finish_at + 20), tmp_path)
    server = spec.servers[0]
    return {"end": result.end, "error": result.error, "calls": [(c["agent"], c["kind"]) for c in runner.calls],
            "server_calls": [(c["tool"], c["arguments"]) for c in stub_servers.calls(tmp_path / "servers") if c["server"] == server],
            "steps": [s["react_steps"] for s in result.step_agents], "limits": [s["metric"]["max_steps"] for s in result.step_agents],
            "history": [(h["task_number"], h["agent_name"]) for h in result.history], "entries": len(entries)}


def spec_of(name):
    return next(s for s in sub_agent_registry.SURFACES["rig"] if s.name == name)


@pytest.mark.parametrize("agent", TWINS)
def test_a_step_agent_hands_back_at_agenthives_step_limit_on_the_row_with_the_mcp_as_on_its_twin(tmp_path, agent):
    """The step agent of the first step calls a tool at every step and would write Finish only past its limit: on both rows it
    takes exactly AgentHive's limit of calls, the review closes its run, the second step starts and the summary answers, and the
    two rows play the same calls in the same order and take the same no_call steps."""
    limit, spec, rows = runner_module.STEP_AGENT_STEPS, spec_of(agent), twin_rows(agent)
    played = {row: play(servers, spec, tmp_path / row) for row, servers in (("with", rows["with the MCP"]), ("without", rows["control: without it"]))}
    for row, record in played.items():
        assert record["end"] == "finish" and record["error"] is None, row
        assert len(record["server_calls"]) == limit + 1, row  # the limit of the first step, then the one call of the second
        assert record["limits"] == [limit, limit] and record["steps"][0] == limit + 1, row  # ReActXen halts at the step past its limit
        name = runner_module.plan_agent(spec)[0]
        assert record["history"] == [(1, name), (2, name), (3, "SummarizationAgent")], row
    assert played["with"] == played["without"]


@pytest.mark.parametrize("agent", ADDED)
def test_a_step_agent_only_the_row_with_the_mcp_registers_has_no_step_limit_of_its_own(tmp_path, agent):
    """An agent that only the row with the MCP registers calls a tool of its server at every step, no counted call, so every step
    takes a no_call step. As the step agent of the first step it writes Finish a few steps past AgentHive's limit and
    gets there, then the second step and the summary follow: it has no limit of its own, and only the limits of the episode, which
    this stand-in run leaves open, would end it earlier. A guard: the rule before the fix ran it so too."""
    finish_at = runner_module.STEP_AGENT_STEPS + PAST_THE_LIMIT
    record = play(ROWS["with the MCP"], spec_of(agent), tmp_path, finish_at)
    assert record["end"] == "finish" and len(record["server_calls"]) == finish_at  # finish_at - 1 calls, then the one of the second
    assert record["limits"] == [sub_agent_registry.NO_STEP_CAP] * 2
    assert [n for n, _ in record["history"]] == [1, 2, 3] and record["entries"] >= finish_at - 1


@pytest.mark.parametrize("servers", ROWS.values(), ids=ROWS.keys())
def test_the_settings_of_both_rows_record_agenthives_step_limit(servers):
    """run.json of both rows records AgentHive's limit, and the row with the MCP records the limit of every step agent: AgentHive's,
    and null for one without a limit of its own, the agents whose limit Agent-As-Tool records as null on the same servers."""
    settings = runner_module.run_settings(servers)
    assert settings["step_agent_max_steps"] == runner_module.STEP_AGENT_STEPS == runner_module.STEP_AGENT_OPTIONS["max_steps"]
    limits = supervisor_runner.run_settings(servers)["sub_agent_max_steps"]
    expected = {runner_module.plan_agent(s)[0]: None if limits[s.name] is None else runner_module.STEP_AGENT_STEPS
                for s in sub_agent_registry.registration(servers, "rig") if s.kind == "react"}
    unlimited = None in expected.values()
    assert settings.get("step_agent_max_steps_by_agent") == (expected if unlimited else None) and unlimited == sub_agent_registry.with_mcp(servers)
