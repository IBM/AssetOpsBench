"""The requests that the two IBM ports send on a row with the CausalDiagnosis MCP and on its twin without it: every call of every
kind carries the max_tokens of the paper's decoding (text_completion_route.PAPER_DECODING) on both rows, and the twin rows send the
same request fields call for call apart from the prompt, which lists the tools and the agent of the MCP. A stand-in model plays the
same delegation on both rows: the supervisor, or the plan, hands a request to an agent that both rows register, which calls a tool
and writes Finish. The fields are read from the requests that the scripted endpoint received, and the run.json blocks from the
settings of both ports."""
import pytest

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_registry, supervisor_runner
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.sub_agent_runtime import request_settings
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests import test_step_caps_by_row as aat
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.test_meta_agent import ROWS, run_on as run_supervisor
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.text_completion_route import PAPER_DECODING
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper import runner as runner_module
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.tests import test_step_caps_by_row_plan_execute as pe
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.tests.test_plan_execute_paper import run_on as run_planner

FINISH_AT = 2  # the step at which the delegated agent writes Finish, after one call
TWIN_ROWS = (ROWS["with the MCP"], ROWS["control: without it"])


def fields(body):
    """A request without its prompt: what the route sends beside the text."""
    return {key: value for key, value in body.items() if key != "prompt"}


def sent(port, servers, agent, tmp_path):
    """[(kind, fields)] of every completion request of a run on these servers in which the agent answers one delegation."""
    if port == "agent_as_tool":
        answer = aat.model(aat.delegate(agent), (FINISH_AT, aat.varying_call))
        _, _, ep, _ = run_supervisor(servers, aat.script(FINISH_AT + sub_agent_registry.SUPERVISOR_STEPS)(answer), tmp_path)
    else:
        answer = pe.model(runner_module.plan_agent(pe.spec_of(agent))[0], FINISH_AT)
        _, _, ep, _ = run_planner(servers, [answer] * (4 * FINISH_AT + 20), tmp_path)
    return [(aat.kind_of(body), fields(body)) for body in ep.completions()]


@pytest.mark.parametrize("agent", aat.TWINS)
@pytest.mark.parametrize("port", ("agent_as_tool", "plan_execute"))
def test_every_call_carries_the_papers_max_tokens_and_the_twin_rows_send_the_same_fields(tmp_path, port, agent):
    """On both rows every request of every kind carries the paper's max_tokens, but the planner and the reviewer of Plan-Execute,
    which carry PLAN_MAX_TOKENS, and the two rows send the same fields in the same order, the kinds of a ReAct step and of its
    review among them."""
    rows = (aat.twin_rows(agent)["with the MCP"], aat.twin_rows(agent)["control: without it"])
    calls = [sent(port, servers, agent, tmp_path / str(index)) for index, servers in enumerate(rows)]
    for servers, row in zip(rows, calls):
        assert row and {request["max_tokens"] for _, request in row} == _sent_max_tokens(port), servers
    assert calls[0] == calls[1]
    assert {"thought", "action", "review"} <= {kind for kind, _ in calls[0]}


@pytest.mark.parametrize("agent", aat.ADDED)
@pytest.mark.parametrize("port", ("agent_as_tool", "plan_execute"))
def test_every_call_of_an_agent_only_the_row_with_the_mcp_registers_carries_the_papers_max_tokens(tmp_path, port, agent):
    """A delegation to an agent that only the row with the MCP registers sends every request, its own actions among them, with the
    paper's max_tokens, as every call of its twin rows does."""
    calls = sent(port, ROWS["with the MCP"], agent, tmp_path)
    assert "action" in {kind for kind, _ in calls}
    assert {request["max_tokens"] for _, request in calls} == _sent_max_tokens(port)


def _sent_max_tokens(port):
    """The max_tokens that the calls of a port send: the paper's, and on Plan-Execute PLAN_MAX_TOKENS of its planner and reviewer."""
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper import workflow
    return {PAPER_DECODING["max_tokens"], *([workflow.PLAN_MAX_TOKENS] if port == "plan_execute" else [])}


def test_the_settings_of_the_twin_rows_record_the_same_decoding():
    """run.json of both ports and the decoding block of the driver record the paper's decoding on both rows."""
    for settings in (supervisor_runner.run_settings, runner_module.run_settings):
        with_mcp, without = (settings(servers)["decoding"] for servers in TWIN_ROWS)
        assert with_mcp == without and with_mcp["max_tokens"] == PAPER_DECODING["max_tokens"]
    assert request_settings(servers=TWIN_ROWS[0]) == request_settings(servers=TWIN_ROWS[1])
