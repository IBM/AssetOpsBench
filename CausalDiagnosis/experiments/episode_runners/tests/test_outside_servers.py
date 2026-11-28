"""Which servers stand outside the environment (servers_of_a_run.outside_servers): the servers that a run adds beyond the action
servers of its server set, read from the composition of the sets and from no name of today's servers. The driver binds them for
the clock in the generation_time mode alone, the two texts of the clock that agents read name them exactly where it does, by the
noun of their contract entry, and the count of counted calls of the ports reads the same set."""
import copy

import pytest

from CausalDiagnosis.environment.Causal_Diagnosis_Environment import env as engine
from CausalDiagnosis.environment.Causal_Diagnosis_Environment import tool_contract as contract
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.clock import time_tools
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.clock.wall_clock import charges_wall_seconds
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.episode_config import CLOCK_MODES, EpisodeConfig
from CausalDiagnosis.experiments.episode_runners import servers_of_a_run as sets
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.sub_agent_runtime import Runtime

SERVER_SETS = ("rig", *sets.SURFACES)


def test_the_diagnostics_server_is_outside_on_every_server_set_and_no_action_server_is():
    for server_set in SERVER_SETS:
        assert sets.outside_servers(sets.registered_servers(server_set, True)) == (sets.CAUSAL_SERVER,)
        assert sets.outside_servers(sets.registered_servers(server_set, False)) == ()


def test_a_made_up_surface_and_a_made_up_extra_server_fall_on_their_sides_and_the_texts_name_its_noun(monkeypatch):
    """A made-up surface with made-up servers and a made-up server that the run adds: the surface's servers are inside, the extra
    server is outside, and both texts of the clock name it by the noun that its contract entry gives. A rule that read today's names
    would put the made-up servers on the wrong side."""
    monkeypatch.setitem(sets.SURFACES, "made_up_surface", {"servers": ("made_up_reader", "made_up_writer")})
    monkeypatch.setattr(sets, "CAUSAL_SERVER", "made_up_advisor")
    servers = sets.registered_servers("made_up_surface", True)
    assert servers == ("made_up_reader", "made_up_writer", "made_up_advisor")
    assert sets.outside_servers(servers) == ("made_up_advisor",)
    assert sets.outside_servers(sets.registered_servers("made_up_surface", False)) == ()
    planted = copy.deepcopy(contract._file_contract())
    planted["servers"]["made_up_advisor"] = "the made-up advisor: tools that a made-up run adds"
    monkeypatch.setattr(contract, "_file_contract", lambda: planted)
    monkeypatch.setattr(contract, "DIAGNOSTICS_SERVER", "made_up_advisor")
    config = EpisodeConfig(clock_mode="generation_time", diagnostics_server=True)
    assert "waits for a call of the made-up advisor with no model request of its own open" in engine.clock_block(config)["modes"]["generation_time"]
    assert "not counting the time you wait for a call of the made-up advisor," in time_tools.get_current_time_description(config)
    assert "diagnostics server" not in time_tools.get_current_time_description(config)


@pytest.mark.parametrize("mode", CLOCK_MODES)
@pytest.mark.parametrize("diagnostics", (True, False))
@pytest.mark.parametrize("server_set", SERVER_SETS)
def test_the_texts_stand_exactly_where_the_driver_binds_an_outside_server(server_set, diagnostics, mode):
    """The driver binds the outside servers of a run where its clock charges wall seconds (play_one_episode.attempt), and the
    clause of the clock text and the reworded description of get_current_time stand on exactly those configurations, each with
    the nouns of the bound servers."""
    config = EpisodeConfig(clock_mode=mode, diagnostics_server=diagnostics)
    bound = sets.outside_servers(sets.registered_servers(server_set, config.diagnostics_server)) if charges_wall_seconds(config) else ()
    nouns = tuple(contract.server_noun(server) for server in bound)
    assert time_tools.outside_nouns(config) == nouns
    assert (time_tools.get_current_time_description(config) != time_tools.GET_CURRENT_TIME) == bool(bound)
    assert ("on this row also" in engine.clock_block(config)["modes"]["generation_time"]) == bool(bound)


@pytest.mark.parametrize("diagnostics", (True, False))
@pytest.mark.parametrize("server_set", SERVER_SETS)
def test_the_ports_count_the_calls_of_the_action_servers_alone(server_set, diagnostics):
    """The counted calls of a port (Runtime.answered) are the answered calls of every server that the clock does not leave out,
    on every registered server set, so the two definitions cannot drift apart."""
    servers = sets.registered_servers(server_set, diagnostics)
    runtime = Runtime(None, None, {server: [] for server in servers}, None, "stand-in")
    runtime.trajectory = [{"server": server, "response": "answered"} for server in servers] + [{"server": servers[0], "response": None}]
    assert runtime.answered() == len(servers) - len(sets.outside_servers(servers))
