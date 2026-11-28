"""The hand-back check of the smoke run on run folders written here by hand: the records of the runs of an agent without a step
limit of its own in the record file of each port, or the model calls of an episode whose port did not return, counted per episode
as handed back, ended inside or not exercised."""
import json
import random

import pytest

from CausalDiagnosis.experiments.episode_runners.run_episodes.harness_rule import HARNESS_FILE
from CausalDiagnosis.experiments.episode_runners.run_folder_layout import STATE_FILE
from CausalDiagnosis.frameworks.AssetOpsBench.agents import handback_check

UNLIMITED, LIMITED = "unlimited", "limited"  # stand-in agents: one without a step limit of its own and one with one
LIMIT = 6  # a step limit of its own for LIMITED, any whole number, since the check reads only whether a limit is null
RETURNED, STOPPED = "Accomplished", handback_check.STOPPED  # the review statuses of a run that returned and of one that the end of the episode stopped
PORTS = list(handback_check.PORT_RECORDS)
BACK = ((LIMITED, RETURNED), (UNLIMITED, RETURNED), (UNLIMITED, RETURNED))  # every run of UNLIMITED returned
INSIDE = ((UNLIMITED, RETURNED), (LIMITED, RETURNED), (UNLIMITED, STOPPED))  # the end of the episode stopped its second run
UNRUN = ((LIMITED, RETURNED), (LIMITED, STOPPED))  # it never ran, the stop of another agent's run aside
HANDED_BACK, ENDED_INSIDE = handback_check.HANDED_BACK, handback_check.ENDED_INSIDE


def _run(root, name, port, episodes, limits=None, cuts=None):
    """A run folder of a port whose run.json records the step limits of its agents in the port's block, LIMITED with one and
    UNLIMITED with none unless limits is given, one episode folder for each entry of episodes with its state file, and the records
    of the runs of its agents as (agent, status of the review) in the port's record file. cuts maps the index of an episode whose
    port did not return to (its runner end, the agents of its model calls in order), which harness.json and llm_calls.json hold."""
    key, record_file, listed = handback_check.PORT_RECORDS[port]
    folder = root / name
    folder.mkdir(parents=True)
    limits = {LIMITED: LIMIT, UNLIMITED: None} if limits is None else limits
    (folder / "run.json").write_text(json.dumps({"agent": port, port: {key: limits}}), encoding="utf-8")
    for i, runs in enumerate(episodes):
        episode = folder / f"seed{i:06d}"
        episode.mkdir()
        (episode / STATE_FILE).write_text("{}", encoding="utf-8")
        records = [{"agent": agent, "metric": {"status": status}} for agent, status in runs]
        (episode / record_file).write_text(json.dumps({listed: records}), encoding="utf-8")
        runner_end, callers = (cuts or {}).get(i, ("finish", [agent for agent, _ in runs]))
        (episode / HARNESS_FILE).write_text(json.dumps({"attempts": 1, "set_aside": None, "standing": {"runner_end": runner_end}}), encoding="utf-8")
        (episode / "llm_calls.json").write_text(json.dumps([{"agent": agent, "kind": "action"} for agent in callers]), encoding="utf-8")
    return folder


@pytest.mark.parametrize("port", PORTS)
def test_the_check_counts_each_episode_and_fails_a_run_in_which_the_end_of_an_episode_stopped_the_agent(tmp_path, capsys, port):
    """Each episode either has every run of the agent without a step limit returned, has one stopped by the end of the episode,
    though an earlier one returned, or never runs it, which is counted as not exercised and is no pass. One episode that ended
    inside its run fails the run, and the line names it."""
    _run(tmp_path, "run", port, [BACK, INSIDE, UNRUN])
    assert handback_check.main([str(tmp_path)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        f"HANDBACK run: {UNLIMITED} {HANDED_BACK} in 1 episodes, {ENDED_INSIDE} in 1, not exercised in 1",
        f"HANDBACK_ENDED_INSIDE run/seed000001: the episode ended inside the run of {UNLIMITED}"]


@pytest.mark.parametrize("port", PORTS)
def test_the_check_passes_a_run_in_which_the_agent_hands_back_and_fails_one_that_never_runs_it(tmp_path, capsys, port):
    """A run passes when some episode handed back and none ended inside, an episode that never runs the agent left as not
    exercised; a run whose episodes never run it has no episode that shows the hand back and fails."""
    _run(tmp_path / "ran", "run", port, [BACK, UNRUN])
    assert handback_check.main([str(tmp_path / "ran")]) == 0
    assert capsys.readouterr().out.splitlines() == [f"HANDBACK run: {UNLIMITED} {HANDED_BACK} in 1 episodes, {ENDED_INSIDE} in 0, not exercised in 1"]
    _run(tmp_path / "unrun", "run", port, [UNRUN, UNRUN])
    assert handback_check.main([str(tmp_path / "unrun")]) == 1
    assert capsys.readouterr().out.splitlines() == [f"HANDBACK run: {UNLIMITED} {HANDED_BACK} in 0 episodes, {ENDED_INSIDE} in 0, not exercised in 2"]


def test_the_check_passes_over_the_runs_that_record_no_agent_without_a_step_limit_and_fails_a_folder_of_only_such_runs(tmp_path, capsys):
    """A run of another agent, which records no step limits of the ports, and a run of a port whose every agent has a step limit of
    its own are passed over; a folder that holds only such runs has nothing to check, which fails rather than passes."""
    other = tmp_path / "causal_run"
    other.mkdir()
    (other / "run.json").write_text(json.dumps({"agent": "causal", **dict.fromkeys(PORTS)}), encoding="utf-8")
    _run(tmp_path, "limited_run", PORTS[0], [INSIDE], limits={LIMITED: LIMIT, UNLIMITED: LIMIT})
    assert handback_check.main([str(tmp_path)]) == 1
    assert capsys.readouterr().out.splitlines() == [f"HANDBACK_NONE no run folder of {tmp_path} records an agent without a step limit of its own"]
    _run(tmp_path, "port_run", PORTS[-1], [BACK])
    assert handback_check.main([str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines() == [f"HANDBACK port_run: {UNLIMITED} {HANDED_BACK} in 1 episodes, {ENDED_INSIDE} in 0, not exercised in 0"]


@pytest.mark.parametrize("port", PORTS)
@pytest.mark.parametrize("runner_end", handback_check.NOT_RETURNED)
def test_an_episode_whose_port_did_not_return_is_judged_by_its_last_model_call(tmp_path, capsys, port, runner_end):
    """When the wall limit or an error ended the port, the record of the run in flight is missing, and what the records hold
    decides nothing: the episode whose last model call is the agent's ended inside its run though its records show a run that
    returned, the one in which another agent called the model after it handed back though its records are empty, and the one in
    which the agent made no model call is not exercised."""
    cuts = {0: (runner_end, [LIMITED, UNLIMITED, LIMITED, UNLIMITED]), 1: (runner_end, [UNLIMITED, LIMITED]), 2: (runner_end, [LIMITED])}
    _run(tmp_path, "run", port, [BACK, (), BACK], cuts=cuts)
    assert handback_check.main([str(tmp_path)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        f"HANDBACK run: {UNLIMITED} {HANDED_BACK} in 1 episodes, {ENDED_INSIDE} in 1, not exercised in 1",
        f"HANDBACK_ENDED_INSIDE run/seed000000: the episode ended inside the run of {UNLIMITED}"]


def test_an_episode_whose_port_did_not_return_ends_inside_exactly_when_its_last_model_call_is_one_of_the_agents():
    """A drawn property of cut_inside: not exercised without a model call of the agents, ended inside when the last model call is
    theirs, and handed back otherwise; calls that name no agent are passed over."""
    rng = random.Random(0)
    for _ in range(200):
        callers = [rng.choice((UNLIMITED, LIMITED, None)) for _ in range(rng.randint(0, 6))]
        calls = [{"kind": "action", **({} if agent is None else {"agent": agent})} for agent in callers]
        named = [agent for agent in callers if agent]
        expected = None if UNLIMITED not in named else ENDED_INSIDE if named[-1] == UNLIMITED else HANDED_BACK
        assert handback_check.cut_inside(calls, {UNLIMITED}) == expected, callers


def test_an_episode_ends_inside_the_run_of_the_agents_exactly_when_the_end_of_the_episode_stopped_one_of_their_runs():
    """A drawn property: the end depends only on the records of the agents without a step limit, not exercised without one,
    ended inside when one of them holds the stop, and handed back otherwise, whatever the records of the other agents hold."""
    rng = random.Random(0)
    for _ in range(200):
        runs = [(rng.choice((UNLIMITED, LIMITED)), rng.choice((RETURNED, STOPPED))) for _ in range(rng.randint(0, 6))]
        records = [{"agent": agent, "metric": {"status": status}} for agent, status in runs]
        own = [status for agent, status in runs if agent == UNLIMITED]
        expected = None if not own else ENDED_INSIDE if STOPPED in own else HANDED_BACK
        assert handback_check.hand_back(records, {UNLIMITED}) == expected, runs
