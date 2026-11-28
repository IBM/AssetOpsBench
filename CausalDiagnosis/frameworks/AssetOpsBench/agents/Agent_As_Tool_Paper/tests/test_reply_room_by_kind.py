"""The reply limit of the two ports on a run with the CausalDiagnosis MCP, by the kind of call (text_completion_route.CompletionRoute,
reply_room): an action, the tool call or the answer that leaves the agent, carries the room the served context leaves its prompt,
and every other call carries the max_tokens its caller passes, the paper's 500, the request that a run without the MCP sends. The
run settings of both ports record the rule."""
import random

import pytest

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_runtime, supervisor_runner
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import ScriptedEndpoint
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.test_meta_agent import ROWS, SITES_RUN, run_on
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.text_completion_route import KINDS, PAPER_DECODING, CompletionRoute
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper import runner as plan_execute

CONTEXT = 131072  # the served context of the scripted endpoint
ROOM = ("action",)  # the kind of call that asks for the room on a run with the MCP, written here apart from the route's ROOM_KINDS
# every kind that the route reads from a stop list, and "other", the kind of a call whose stop list names no kind, such as the
# planner's of Plan-Execute, which passes none
STOPS = {**{kind: list(stop) for stop, kind in KINDS.items()}, "other": None}
MCP_SERVERS = ROWS["with the MCP"]
CASES = 200  # calls drawn by the property test, enough to draw every stop list many times
SEED = 0  # any fixed seed: the calls are drawn, none is chosen


def room(prompt):
    return CONTEXT - len(prompt.split()) - 2  # the served context less the prompt's whitespace words less the engine's 2


@pytest.mark.parametrize("kind", STOPS)
def test_on_a_route_with_the_room_only_an_action_asks_for_it_and_every_other_call_sends_the_request_of_a_route_without_it(kind):
    prompt = f"Question: the prompt of a call of the kind {kind}\nThought:"
    with ScriptedEndpoint([" ok"] * 2, context_length=CONTEXT) as ep:
        served = CompletionRoute(ep.base_url, "local", "granite-stand-in", reply_room=True)
        plain = CompletionRoute(ep.base_url, "local", "granite-stand-in")
        served.generate(prompt, stop=STOPS[kind])
        plain.generate(prompt, stop=STOPS[kind])
    with_room, without = ep.completions()
    tokenized = [body["prompt"] for path, body in ep.requests if path.endswith("/v1/tokenize")]
    assert served.calls[0]["kind"] == plain.calls[0]["kind"] == kind
    assert without["max_tokens"] == PAPER_DECODING["max_tokens"] and served.calls[0]["max_tokens"] == with_room["max_tokens"]
    if kind in ROOM:
        assert with_room == {**without, "max_tokens": room(prompt)} and tokenized == [prompt]
    else:  # the request of a route without the room, and no count of its prompt
        assert with_room == without and tokenized == []


def test_a_request_carries_the_callers_max_tokens_unless_the_route_has_the_room_and_the_call_is_an_action():
    """Over drawn calls, any prompt, any stop list (each of KINDS, none, or a list that names no kind) and any value of the
    caller: with the room a request carries room_of(prompt) exactly for an action and the caller's value for every other call,
    and without it the caller's value always, so the body of a call that is no action does not depend on the room."""
    draw = random.Random(SEED)
    stops = [*STOPS.values(), ["\nObservation", "\nQuestion"], ["\n(END)"]]
    calls = [(" ".join(draw.choice("abcdefgh") * draw.randint(1, 3) for _ in range(draw.randint(1, 60))), draw.choice(stops),
              draw.randint(1, 4 * PAPER_DECODING["max_tokens"])) for _ in range(CASES)]
    with ScriptedEndpoint([" ok"] * (2 * CASES), context_length=CONTEXT) as ep:
        served = CompletionRoute(ep.base_url, "local", "granite-stand-in", reply_room=True)
        plain = CompletionRoute(ep.base_url, "local", "granite-stand-in")
        for prompt, stop, value in calls:
            served.generate(prompt, max_tokens=value, stop=stop)
            plain.generate(prompt, max_tokens=value, stop=stop)
    bodies = ep.completions()
    assert len(bodies) == 2 * CASES and {call["kind"] for call in served.calls} == set(STOPS)  # every kind was drawn
    for (prompt, _stop, value), call, with_room, without in zip(calls, served.calls, bodies[0::2], bodies[1::2]):
        assert without["max_tokens"] == value
        assert with_room == ({**without, "max_tokens": room(prompt)} if call["kind"] in ROOM else without)
    tokenized = [body["prompt"] for path, body in ep.requests if path.endswith("/v1/tokenize")]
    assert tokenized == [prompt for (prompt, _stop, _value), call in zip(calls, served.calls) if call["kind"] in ROOM]


def test_the_run_settings_of_both_ports_record_the_room_of_an_action_and_the_papers_max_tokens_of_every_other_call():
    rules = {supervisor_runner.run_settings(MCP_SERVERS)["decoding"]["max_tokens"], plan_execute.run_settings(MCP_SERVERS)["decoding"]["max_tokens"],
             sub_agent_runtime.request_settings(servers=MCP_SERVERS)["decoding"]["max_tokens"]}
    assert len(rules) == 1
    rule = rules.pop()
    assert isinstance(rule, str) and all(f"kind {kind}" in rule for kind in ROOM) and str(PAPER_DECODING["max_tokens"]) in rule
    without = ROWS["control: without it"]
    assert (supervisor_runner.run_settings(without)["decoding"]["max_tokens"] == plan_execute.run_settings(without)["decoding"]["max_tokens"]
            == sub_agent_runtime.request_settings(servers=without)["decoding"]["max_tokens"] == PAPER_DECODING["max_tokens"])


@pytest.mark.parametrize("servers", ROWS.values(), ids=ROWS.keys())
def test_on_a_run_of_agent_as_tool_only_an_action_carries_the_room(tmp_path, servers):
    """The supervisor delegates to IoTAgent, which calls sites and writes Finish, and each of the two agents reviews its answer:
    with the MCP every action carries its room and every thought and review the paper's 500, without it every call the 500."""
    runner, result, ep, _ = run_on(servers, list(SITES_RUN), tmp_path)
    mcp = "causal_diagnosis" in servers
    bodies, kinds = ep.completions(), [call["kind"] for call in runner.calls]
    assert result.end == "finish" and len(bodies) == len(kinds)
    assert set(ROOM) <= set(kinds) and set(kinds) - set(ROOM)  # the run holds actions and calls of other kinds
    expected = [room(body["prompt"]) if mcp and kind in ROOM else PAPER_DECODING["max_tokens"] for kind, body in zip(kinds, bodies)]
    assert [body["max_tokens"] for body in bodies] == expected == [call["max_tokens"] for call in runner.calls]
    # the prompt of a request is counted exactly when it asks for the room; ReActXen also counts texts of its own on every row,
    # the agent prompt before a step (ReactAgent.is_halted) and the scratchpad (truncate_scratchpad), which no request sends
    tokenized = {body["prompt"] for path, body in ep.requests if path.endswith("/v1/tokenize")}
    assert [body["prompt"] in tokenized for body in bodies] == [mcp and kind in ROOM for kind in kinds]
