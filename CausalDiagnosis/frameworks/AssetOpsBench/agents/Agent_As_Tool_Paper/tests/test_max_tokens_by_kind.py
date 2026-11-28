"""The max_tokens of the two ports by the kind of call (text_completion_route.CompletionRoute): every call carries the max_tokens
its caller passes, the paper's 500 (PAPER_DECODING), with the CausalDiagnosis MCP as without it, and the route sends the prompt of
no request to the tokenize count. The run settings of both ports record the paper's 500 on both rows."""
import random

import pytest

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_runtime, supervisor_runner
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import ScriptedEndpoint
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.test_meta_agent import ROWS, SITES_RUN, run_on
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.text_completion_route import KINDS, PAPER_DECODING, CompletionRoute
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper import runner as plan_execute

CONTEXT = 131072  # the served context of the scripted endpoint
# every kind that the route reads from a stop list, and "other", the kind of a call whose stop list names no kind, such as the
# planner's of Plan-Execute, which passes none
STOPS = {**{kind: list(stop) for stop, kind in KINDS.items()}, "other": None}
CASES = 200  # calls drawn by the property test, enough to draw every stop list many times
SEED = 0  # any fixed seed: the calls are drawn, none is chosen


def counted(ep):
    return [body["prompt"] for path, body in ep.requests if path.endswith("/v1/tokenize")]


@pytest.mark.parametrize("kind", STOPS)
def test_a_call_of_every_kind_carries_the_papers_max_tokens_and_no_count_of_its_prompt(kind):
    prompt = f"Question: the prompt of a call of the kind {kind}\nThought:"
    with ScriptedEndpoint([" ok"], context_length=CONTEXT) as ep:
        route = CompletionRoute(ep.base_url, "local", "granite-stand-in")
        route.generate(prompt, stop=STOPS[kind])
    (body,) = ep.completions()
    assert route.calls[0]["kind"] == kind and body["max_tokens"] == route.calls[0]["max_tokens"] == PAPER_DECODING["max_tokens"]
    assert counted(ep) == []


def test_a_request_carries_the_callers_max_tokens_for_any_prompt_and_stop_list():
    """Over drawn calls, any prompt, any stop list (each of KINDS, none, or a list that names no kind) and any value of the
    caller: every request carries the caller's value, its model call records it, and the route counts no prompt."""
    draw = random.Random(SEED)
    stops = [*STOPS.values(), ["\nObservation", "\nQuestion"], ["\n(END)"]]
    calls = [(" ".join(draw.choice("abcdefgh") * draw.randint(1, 3) for _ in range(draw.randint(1, 60))), draw.choice(stops),
              draw.randint(1, 4 * PAPER_DECODING["max_tokens"])) for _ in range(CASES)]
    with ScriptedEndpoint([" ok"] * CASES, context_length=CONTEXT) as ep:
        route = CompletionRoute(ep.base_url, "local", "granite-stand-in")
        for prompt, stop, value in calls:
            route.generate(prompt, max_tokens=value, stop=stop)
    bodies = ep.completions()
    assert len(bodies) == CASES and {call["kind"] for call in route.calls} == set(STOPS)  # every kind was drawn
    assert [body["max_tokens"] for body in bodies] == [value for _, _, value in calls] == [call["max_tokens"] for call in route.calls]
    assert counted(ep) == []


def test_the_run_settings_of_both_ports_record_the_papers_max_tokens_on_both_rows():
    for servers in ROWS.values():
        assert (supervisor_runner.run_settings(servers)["decoding"]["max_tokens"] == plan_execute.run_settings(servers)["decoding"]["max_tokens"]
                == sub_agent_runtime.request_settings(servers=servers)["decoding"]["max_tokens"] == PAPER_DECODING["max_tokens"]), servers


@pytest.mark.parametrize("servers", ROWS.values(), ids=ROWS.keys())
def test_on_a_run_of_agent_as_tool_every_call_carries_the_papers_max_tokens(tmp_path, servers):
    """The supervisor delegates to IoTAgent, which calls sites and writes Finish, and each of the two agents reviews its answer:
    on both rows every action, thought and review carries the paper's 500, and the prompt of no request is counted."""
    runner, result, ep, _ = run_on(servers, list(SITES_RUN), tmp_path)
    bodies, kinds = ep.completions(), [call["kind"] for call in runner.calls]
    assert result.end == "finish" and len(bodies) == len(kinds) and {"action", "thought", "review"} <= set(kinds)
    assert [body["max_tokens"] for body in bodies] == [PAPER_DECODING["max_tokens"]] * len(bodies) == [call["max_tokens"] for call in runner.calls]
    # ReActXen counts texts of its own on every row, the agent prompt before a step (ReactAgent.is_halted) and the scratchpad
    # (truncate_scratchpad), which no request sends
    assert not set(counted(ep)) & {body["prompt"] for body in bodies}
