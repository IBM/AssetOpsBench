"""The limits of a run of the two reference designs that follow its servers, in one object (sub_agent_registry.RunLimits): built
once from the servers of a run, each member equals the reader it stands behind, the blocks of run.json that both designs and the
request settings write come from the one member recorded, the runners build the object once and record their settings from it,
and the step limit of an agent and the charge of its ReAct steps follow the agent's spec, not the run."""
import pytest

from CausalDiagnosis.experiments.episode_runners.servers_of_a_run import SURFACES as SERVER_SETS, registered_servers
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_registry, sub_agent_runtime, supervisor_runner
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper import runner as plan_runner

TEMPERATURES = (None, 0.7)


def _server_tuples():
    """Every server tuple that registered_servers gives for a server set of the driver under both values of the diagnostics
    switch, and the empty tuple of a stand-in runtime."""
    tuples = [(), *(tuple(registered_servers(server_set, diagnostics)) for server_set in ("rig", *SERVER_SETS) for diagnostics in (False, True))]
    return list(dict.fromkeys(tuples))


SERVER_TUPLES = _server_tuples()


def _registered(servers, surface):
    try:
        sub_agent_registry.registration(servers, surface)
    except ValueError:
        return False
    return True


def _ids(servers):
    return "+".join(servers) or "none"


@pytest.mark.parametrize("servers", SERVER_TUPLES, ids=_ids)
def test_each_member_of_the_limits_equals_the_reader_it_stands_behind(servers):
    limits = sub_agent_registry.limits_of(servers)
    assert limits == sub_agent_registry.limits_of(list(servers)) and hash(limits) == hash(sub_agent_registry.limits_of(servers))
    mcp = sub_agent_registry.CAUSAL_SERVER in servers
    assert limits.mcp is mcp is sub_agent_registry.with_mcp(servers)
    assert limits.form == (sub_agent_registry.MCP_FORM if mcp else sub_agent_registry.PAPER_FORM)
    assert sub_agent_runtime.Runtime(None, None, {server: [] for server in servers}, None, None).servers == tuple(servers)


@pytest.mark.parametrize("servers", SERVER_TUPLES, ids=_ids)
@pytest.mark.parametrize("temperature", TEMPERATURES)
def test_run_json_takes_the_form_the_decoding_and_the_no_call_rule_of_the_limits(servers, temperature):
    limits = sub_agent_registry.limits_of(servers)
    recorded = limits.recorded(temperature)
    assert list(recorded) == ["form", "decoding", *(["no_call_steps"] if limits.mcp else [])]
    assert recorded["decoding"]["temperature"] == (0.0 if temperature is None else temperature)
    request = sub_agent_runtime.request_settings(temperature=temperature, servers=servers)["decoding"]
    assert (request["max_tokens"], request["temperature"]) == (recorded["decoding"]["max_tokens"], recorded["decoding"]["temperature"])
    for surface in sub_agent_registry.SURFACES:
        if not _registered(servers, surface):
            continue
        for module in (supervisor_runner, plan_runner):
            settings = module.run_settings(servers, surface, temperature)
            assert {key: settings[key] for key in recorded} == recorded and ("no_call_steps" in settings) is limits.mcp
            # the limits a runner passes give the same record, key order included, as the limits of the servers
            assert list(module.run_settings(servers, surface, temperature, limits).items()) == list(settings.items())


@pytest.mark.parametrize("servers", SERVER_TUPLES, ids=_ids)
def test_the_step_limit_and_the_charge_of_an_agent_follow_its_spec_and_not_the_run(servers):
    """Each registered ReAct agent of every server tuple is charged its steps exactly when its spec declares no step limit of its
    own, and run.json records that limit as null; such an agent is registered only where the servers list the CausalDiagnosis MCP."""
    limits = sub_agent_registry.limits_of(servers)
    runtime = sub_agent_runtime.Runtime(None, None, {server: [] for server in servers}, None, None)
    for surface in sub_agent_registry.SURFACES:
        if not _registered(servers, surface):
            continue
        specs = [s for s in sub_agent_registry.registration(servers, surface) if s.kind == "react"]
        uncapped = [s for s in specs if s.max_steps == sub_agent_registry.NO_STEP_CAP]
        for spec in specs:
            assert (runtime.step_charge(spec) is not None) is (spec in uncapped), spec.name
            assert sub_agent_registry.recorded_cap(spec.max_steps) == (None if spec in uncapped else spec.max_steps), spec.name
        assert not uncapped or limits.mcp, surface


def test_the_mcp_row_of_a_runtime_is_built_once_also_where_there_is_none(monkeypatch):
    built = []
    real = sub_agent_registry.mcp_row
    monkeypatch.setattr(sub_agent_registry, "mcp_row", lambda *arguments: built.append(arguments) or real(*arguments))
    runtime = sub_agent_runtime.Runtime(None, None, None, None, None)
    assert runtime.servers == () and runtime.mcp_row() is None and runtime.mcp_row() is None
    assert built == [((), None, None, None)]


@pytest.mark.parametrize("module, runner_class", ((supervisor_runner, supervisor_runner.MetaAgentRunner), (plan_runner, plan_runner.PlanExecutePaperRunner)))
@pytest.mark.parametrize("mcp", (False, True))
def test_a_runner_builds_the_limits_once_and_records_its_settings_from_them(module, runner_class, mcp, monkeypatch):
    servers = ("iot", "fmsr", "wo", "task", *((sub_agent_registry.CAUSAL_SERVER,) if mcp else ()))
    run = runner_class(dict.fromkeys(servers, "launcher.py"), "http://127.0.0.1:9/v1", "", "model")
    try:
        assert run.limits == sub_agent_registry.limits_of(servers)
        assert list(run.settings().items()) == list(module.run_settings(servers, "rig", run.route.temperature).items())
        other = sub_agent_registry.limits_of(() if mcp else (sub_agent_registry.CAUSAL_SERVER,))
        monkeypatch.setattr(run, "limits", other)  # the runner's object is the one its settings record
        assert run.settings()["form"] == other.form != sub_agent_registry.limits_of(servers).form
    finally:
        run.route.close()
