"""The kind of a call on the completion route (text_completion_route.call_kind): a function of the agent the call is made under and
the stop list it passes, which names the planner and the summarizer of Plan-Execute apart from the six kinds of the stop lists of
ReActXen. The kind enters the record of a call and no request: a call of every kind sends the request of the same call under the
supervisor, with the max_tokens its caller passes, and the route counts no prompt."""
import random

import pytest

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_registry, text_completion_route
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import ScriptedEndpoint
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.test_meta_agent import SITES_RUN, run_on as agent_as_tool_run_on
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.text_completion_route import KINDS, PAPER_DECODING, SUPERVISOR, CompletionRoute
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper import workflow
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.runner import plan_agent
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.tests.test_plan_execute_paper import ROWS, VALID, agent_step, plan
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.tests.test_plan_execute_paper import run_on as plan_execute_run_on

CONTEXT = 131072  # the served context of the scripted endpoint
OTHER = "other"  # the kind of a call that the route cannot name
# the two kinds that the stop list alone does not name, written here from the names and the stop list of Plan-Execute's workflow,
# apart from the route's own table
NAMED = {(workflow.PLANNER, ()): "planner", (workflow.SUMMARIZER, tuple(workflow.END_OF_RESPONSE)): "summary"}
# one call of every kind as (agent, stop list): the six kinds that the stop list of ReActXen names, under the supervisor, and the
# planner and the summarizer of Plan-Execute under the names its workflow makes their calls under, with the stop lists it passes
CALLS = {**{kind: (SUPERVISOR, list(stop)) for stop, kind in KINDS.items()},
         "planner": (workflow.PLANNER, None), "summary": (workflow.SUMMARIZER, workflow.END_OF_RESPONSE)}
CASES = 200  # calls drawn by the property test, enough to draw every agent and every stop list many times
SEED = 0  # any fixed seed: the calls are drawn, none is chosen


def expected_kind(agent, stop):
    stop = tuple(stop or ())
    return NAMED.get((agent, stop)) or KINDS.get(stop, OTHER)


def counted(ep):
    return [body["prompt"] for path, body in ep.requests if path.endswith("/v1/tokenize")]


def test_the_calls_name_six_kinds_of_the_stop_lists_and_the_planner_and_the_summary():
    assert len(set(KINDS.values())) == len(KINDS) and len(CALLS) == len(KINDS) + len(NAMED)
    assert not {OTHER, *NAMED.values()} & set(KINDS.values())


@pytest.mark.parametrize("kind", CALLS)
def test_a_call_of_every_kind_is_recorded_with_its_kind_and_sends_the_request_of_the_same_call_under_the_supervisor(kind):
    agent, stop = CALLS[kind]
    prompt = f"Question: the prompt of a call of the kind {kind}\nThought:"
    with ScriptedEndpoint([" ok"] * 2, context_length=CONTEXT) as ep:
        route = CompletionRoute(ep.base_url, "local", "granite-stand-in")
        with route.agent(agent):
            route.generate(prompt, stop=stop)
        route.generate(prompt, stop=stop)
    named, plain = ep.completions()
    assert (route.calls[0]["agent"], route.calls[0]["kind"]) == (agent, kind)
    assert named == plain and named["max_tokens"] == route.calls[0]["max_tokens"] == PAPER_DECODING["max_tokens"]
    assert counted(ep) == []


def test_the_kind_of_a_call_is_a_function_of_its_agent_and_its_stop_list_alone():
    """Over drawn calls, any agent of the two ports or another name, any stop list (each of KINDS, none, or a list that names no
    kind), any prompt, any value of the caller, any temperature and any seed: the recorded kind is call_kind of the pair and the
    kind of the pair that the workflow's names give, so two calls of one pair have one kind; the planner's name gives its kind
    only with no stop list and the summarizer's only with the stop list of a review. Every request carries the caller's value."""
    draw = random.Random(SEED)
    agents = [SUPERVISOR, workflow.PLANNER, workflow.REVIEWER, workflow.SUMMARIZER, "IoTAgent", "a name no port uses"]
    stops = [*(list(stop) for stop in KINDS), None, [], ["\nObservation", "\nQuestion"], ["\n(END)"]]
    calls = [(draw.choice(agents), draw.choice(stops), " ".join(draw.choice("abcdefgh") for _ in range(draw.randint(1, 40))),
              draw.randint(1, 4 * PAPER_DECODING["max_tokens"]), draw.choice((0.0, 0.7)), draw.choice((None, draw.randint(0, 99))))
             for _ in range(CASES)]
    kinds = {}
    with ScriptedEndpoint([" ok"] * CASES, context_length=CONTEXT) as ep:
        route = CompletionRoute(ep.base_url, "local", "granite-stand-in")
        for agent, stop, prompt, value, temperature, seed in calls:
            with route.agent(agent):
                route.generate(prompt, temperature=temperature, max_tokens=value, stop=stop, seed=seed)
            kind = route.calls[-1]["kind"]
            assert kind == expected_kind(agent, stop) == text_completion_route.call_kind(agent, stop)
            assert kinds.setdefault((agent, tuple(stop or ())), kind) == kind
    assert set(kinds.values()) == {*CALLS, OTHER}  # every kind was drawn
    assert [body["max_tokens"] for body in ep.completions()] == [value for _, _, _, value, _, _ in calls]
    assert counted(ep) == []


def _plan_execute_episode(servers, tmp_path):
    [sites] = [s for s in sub_agent_registry.registration(ROWS["control: without it"], "rig") if s.kind == "react"]  # the agent whose server answers sites
    script = [plan(("List the IoT sites.", plan_agent(sites)[0], "None")), VALID, *agent_step("I need the sites.", "sites", "{}", "The sites are MAIN"),
              "MAIN"]
    runner, result, _, _ = plan_execute_run_on(servers, script, tmp_path)
    return runner, result


def _agent_as_tool_episode(servers, tmp_path):
    runner, result, _, _ = agent_as_tool_run_on(servers, list(SITES_RUN), tmp_path)
    return runner, result


@pytest.mark.parametrize("episode", (_plan_execute_episode, _agent_as_tool_episode), ids=("plan_execute", "agent_as_tool"))
@pytest.mark.parametrize("servers", ROWS.values(), ids=ROWS.keys())
def test_no_call_of_a_scripted_episode_of_either_port_is_of_a_kind_the_route_cannot_name(tmp_path, servers, episode):
    """Every pair of agent and stop list that a scripted episode of a port sends is named, the planner as planner and the
    summarizer as summary, with the CausalDiagnosis MCP as without it, and every call carries the paper's max_tokens but those of the
    planner and the reviewer of Plan-Execute, which carry PLAN_MAX_TOKENS."""
    runner, result = episode(servers, tmp_path)
    assert result.end == "finish" and runner.calls
    pairs = [(call["agent"], call["stop"]) for call in runner.calls]
    kinds = [call["kind"] for call in runner.calls]
    assert OTHER not in kinds and kinds == [expected_kind(agent, stop) for agent, stop in pairs] and "action" in kinds
    if episode is _plan_execute_episode:
        roles = {(agent, kind) for (agent, _), kind in zip(pairs, kinds)}
        assert {(workflow.PLANNER, "planner"), (workflow.REVIEWER, "review"), (workflow.SUMMARIZER, "summary")} <= roles
    assert [call["max_tokens"] for call in runner.calls] == [workflow.call_max_tokens(call["agent"], PAPER_DECODING["max_tokens"]) for call in runner.calls]
    planned = {call["max_tokens"] for call in runner.calls if call["agent"] in (workflow.PLANNER, workflow.REVIEWER)}
    assert planned == ({workflow.PLAN_MAX_TOKENS} if episode is _plan_execute_episode else set())
    assert PAPER_DECODING["max_tokens"] in {call["max_tokens"] for call in runner.calls}  # the step agents keep the paper's
