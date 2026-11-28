"""The step limits of the Agent-As-Tool port on a row with the CausalDiagnosis MCP and on its twin without it: every agent that both
rows register keeps the step limit of the row without the MCP, the supervisor's and each sub-agent's of the registry, an agent
that only the row with the MCP registers has none of its own, and each of its steps without a counted call takes a no_call
step. Every agent that both rows register is played on its own servers with and without the MCP, every such agent of the
registry. A stand-in model answers every request from its prompt (ScriptedEndpoint takes a callable entry): an agent
never writes Finish before a few steps past its limit, so a run that ignores the limit runs on and one that keeps it hands back at
the limit. The limits are read from the registry, never written here."""
import re

import pytest

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_registry, supervisor_runner
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests import stub_servers
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import REVIEW_OK
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.test_meta_agent import ROWS, run_on
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.text_completion_route import KINDS

# the steps past its limit at which a stand-in agent writes Finish, so that a run that ignores the limit still ends; any positive
# number shows the limit, since an agent that keeps it never reaches them
PAST_THE_LIMIT = 2
STEP = re.compile(r"(?:Thought|Action) (\d+):\s*$")  # the ReAct step that a thought or an action request continues
TOOL_WITH_ARGUMENTS = re.compile(r"^\(\d+\) (\w+)\[(\w+(?:, \w+)*)\] : ", re.MULTILINE)  # a tool of the agent's listing that takes arguments
REQUEST = "read every part of the records"  # the request the supervisor hands the sub-agent under test


def kind_of(body):
    return KINDS.get(tuple(body.get("stop") or ()), "other")


def asked(prompt, question):
    """Whether the prompt is that of an agent asked question: its last Question line."""
    questions = re.findall(r"^Question: (.*)$", prompt, re.MULTILINE)
    return bool(questions) and questions[-1].strip() == question.strip()


def react_reply(body, finish_at, act):
    """The thought or the action of a ReAct step n: act(n, prompt) gives (thought, action, input) before step finish_at, and the
    agent writes Finish at it."""
    prompt, kind = body["prompt"], kind_of(body)
    n = int(STEP.search(prompt).group(1))
    if n >= finish_at:
        return " I now know the final answer\nAction" if kind == "thought" else f" Finish\nAction Input: done after {n} steps\nObservation"
    thought, action, argument = act(n, prompt)
    return f" {thought}\nAction" if kind == "thought" else f" {action}\nAction Input: {argument}\nObservation"


def varying_call(n, prompt):
    """A call of the first tool of the agent's listing that takes arguments, with the step number as the value of each, so that no
    two steps repeat a thought or an input (ReActXen's loop rule stops an agent that repeats one)."""
    tool, arguments = TOOL_WITH_ARGUMENTS.search(prompt).groups()
    return f"I need part {n} of the records.", tool, ", ".join(f"{argument}={n}" for argument in arguments.split(", "))


def model(supervisor, sub_agent=None):
    """The stand-in model: a review is accepted, the agent asked REQUEST plays sub_agent and every other prompt is the
    supervisor's, which plays supervisor; each is (finish_at, act) for react_reply."""
    def answer(body):
        if kind_of(body) == "review":
            return REVIEW_OK
        return react_reply(body, *(sub_agent if sub_agent is not None and asked(body["prompt"], REQUEST) else supervisor))
    return answer


def script(calls):
    """Enough entries of one callable model for a run of at most calls ReAct steps, each a thought and an action, with a review of
    every agent."""
    return lambda answer: [answer] * (4 * calls)


def spec_of(name):
    return next(s for s in sub_agent_registry.SURFACES["rig"] if s.name == name)


def react_names(servers):
    """The sub-agents of kind react that a run on these servers registers, in the order of the registry."""
    return [s.name for s in sub_agent_registry.registration(servers, "rig") if s.kind == "react"]


def twins_and_added(with_mcp, without):
    """(the agents both rows register, the agents only the row with the MCP registers), read from the registration."""
    shared = [name for name in react_names(with_mcp) if name in react_names(without)]
    return shared, [name for name in react_names(with_mcp) if name not in shared]


def rows_of(servers):
    """The two rows of a run on these servers: with the CausalDiagnosis MCP and the control without it."""
    return {"with the MCP": servers + (sub_agent_registry.CAUSAL_SERVER,), "control: without it": servers}


# the rows of every server whose sub-agent the surface registers, read from the registry
SURFACE_ROWS = rows_of(tuple(s.servers[0] for s in sub_agent_registry.SURFACES["rig"]
                             if s.kind == "react" and s.servers[0] != sub_agent_registry.CAUSAL_SERVER))
# every agent both rows register, played on the row with the MCP and on its twin without it, and every agent that only the row
# with the MCP registers
TWINS, ADDED = twins_and_added(SURFACE_ROWS["with the MCP"], SURFACE_ROWS["control: without it"])


def twin_rows(agent):
    """The rows of a twin: its own servers with and without the MCP, on which a run registers no other agent of the surface than
    those the MCP adds."""
    return rows_of(spec_of(agent).servers)


def delegate(agent):
    """The supervisor's play: hand REQUEST to agent at its first step, then Finish."""
    return 2, lambda n, prompt: (f"I need {agent}.", agent, f"request={REQUEST}")


def play(servers, agent, tmp_path, finish_at=None):
    """A run in which the supervisor hands REQUEST to agent, which calls a tool at every step and writes Finish at finish_at, by
    default a few steps past its registry limit."""
    finish_at = spec_of(agent).max_steps + PAST_THE_LIMIT if finish_at is None else finish_at
    answer = model(delegate(agent), (finish_at, varying_call))
    runner, result, ep, entries = run_on(servers, script(finish_at + sub_agent_registry.SUPERVISOR_STEPS)(answer), tmp_path)
    server = spec_of(agent).servers[0]
    return {"end": result.end, "calls": [(c["agent"], c["kind"]) for c in runner.calls], "answers": [s["answer"] for s in result.sub_agents],
            "server_calls": [(c["tool"], c["arguments"]) for c in stub_servers.calls(tmp_path / "servers") if c["server"] == server],
            "steps": [s["react_steps"] for s in result.sub_agents], "limits": [s["metric"]["max_steps"] for s in result.sub_agents],
            "entries": len(entries)}


@pytest.mark.parametrize("agent", TWINS)
def test_a_sub_agent_hands_back_at_its_own_step_limit_on_the_row_with_the_mcp_as_on_its_twin(tmp_path, agent):
    """The sub-agent calls a tool at every step and would write Finish only past its limit: on both rows it takes exactly its
    registry limit of calls, the review closes its run and the supervisor takes its next step, and the two rows play the same
    calls in the same order and take the same no_call steps."""
    limit = spec_of(agent).max_steps
    played = {row: play(twin_rows(agent)[name], agent, tmp_path / row) for row, name in (("with", "with the MCP"), ("without", "control: without it"))}
    for row, record in played.items():
        assert len(record["server_calls"]) == limit, row
        assert record["limits"] == [limit] and record["steps"] == [limit + 1], row  # ReActXen halts at the step past its limit
        reviewed = record["calls"].index((agent, "review"))
        assert record["calls"][reviewed + 1] == ("supervisor", "thought") and record["end"] == "finish", row
    assert played["with"] == played["without"]


def test_the_rows_of_the_tests_register_an_agent_only_with_the_mcp_and_a_twin_on_both():
    """The derivation of the two sets from the registration finds every sub-agent of the surface once, the added ones those whose
    first server is the CausalDiagnosis MCP, so that no test of the twins or of the added agents runs on a part of the surface or on
    an empty list."""
    react = [s for s in sub_agent_registry.SURFACES["rig"] if s.kind == "react"]
    assert TWINS and ADDED and not set(TWINS) & set(ADDED) and sorted(TWINS + ADDED) == sorted(s.name for s in react)
    assert ADDED == [s.name for s in react if s.servers[:1] == (sub_agent_registry.CAUSAL_SERVER,)]


@pytest.mark.parametrize("agent", ADDED)
def test_an_agent_only_the_row_with_the_mcp_registers_has_no_step_limit_of_its_own(tmp_path, agent):
    """An agent that only the row with the MCP registers calls a tool of its server at every step, no counted call, so every step
    takes a no_call step. It writes Finish a few steps past the largest step limit of the supervisor and of every agent of the
    surface, and it gets there: it has no limit of its own, and only the limits of the episode, which this stand-in run leaves open,
    would end it earlier. A guard: the rule before the fix ran it so too."""
    finite = [s.max_steps for s in sub_agent_registry.SURFACES["rig"] if s.kind == "react" and s.max_steps != sub_agent_registry.NO_STEP_CAP]
    finish_at = max(finite + [sub_agent_registry.SUPERVISOR_STEPS]) + PAST_THE_LIMIT
    record = play(ROWS["with the MCP"], agent, tmp_path, finish_at)
    assert record["limits"] == [sub_agent_registry.NO_STEP_CAP] and len(record["server_calls"]) == finish_at - 1
    assert len(record["answers"]) == 1 and f"after {finish_at} steps" in record["answers"][0]  # its own Finish, at finish_at
    reviewed = record["calls"].index((agent, "review"))
    assert record["calls"][reviewed + 1] == ("supervisor", "thought") and record["end"] == "finish"
    assert record["entries"] >= len(record["server_calls"])  # every step of the sub-agent that called took a no_call step


def wander(n, prompt):
    """A supervisor step that names no tool: an invalid action, which takes a step and makes no counted call."""
    return f"I should look at part {n}.", "Inspect", f"part {n}"


@pytest.mark.parametrize("servers", ROWS.values(), ids=ROWS.keys())
def test_the_supervisor_ends_at_its_step_limit_on_both_rows(tmp_path, servers):
    """A supervisor that would write Finish only past its limit ends the run at the limit with the end max_steps on both rows."""
    limit = sub_agent_registry.SUPERVISOR_STEPS
    runner, result, _, _ = run_on(servers, script(limit + PAST_THE_LIMIT)(model((limit + PAST_THE_LIMIT, wander))), tmp_path)
    assert runner.supervisor.max_steps == limit and result.end == "max_steps" and result.react_steps == limit + 1
    assert [c["kind"] for c in runner.calls].count("action") == limit


def test_the_settings_of_the_row_with_the_mcp_record_the_step_limits_of_its_twin():
    """run.json of the row with the MCP records the supervisor's and every shared sub-agent's limit as its twin does, and null for
    every agent that only the row with the MCP registers, which has none of its own; the form and the no_call rule stay the marks
    of the row with the MCP."""
    twin, served = (supervisor_runner.run_settings(SURFACE_ROWS[row]) for row in ("control: without it", "with the MCP"))
    assert served["supervisor_max_steps"] == twin["supervisor_max_steps"] == sub_agent_registry.SUPERVISOR_STEPS
    shared = {name: served["sub_agent_max_steps"][name] for name in twin["sub_agent_max_steps"]}
    assert shared == twin["sub_agent_max_steps"] == {s.name: s.max_steps for s in sub_agent_registry.registration(SURFACE_ROWS["control: without it"], "rig")}
    added = set(served["sub_agent_max_steps"]) - set(twin["sub_agent_max_steps"])
    assert added and all(served["sub_agent_max_steps"][name] is None for name in added)
    assert served["form"] == sub_agent_registry.MCP_FORM and served["no_call_steps"] == sub_agent_registry.NO_CALL_RULE and "no_call_steps" not in twin
