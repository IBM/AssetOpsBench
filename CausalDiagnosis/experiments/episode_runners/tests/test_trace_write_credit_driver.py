"""The writes of the episode trace on the clock of the thinking time through the driver that ships (run_episodes.main and
play_one_episode, real server processes), on the generation_time preset with and without the CausalDiagnosis MCP. A delay planted
inside every append to trace.jsonl leaves the charge: every counted call is charged less, by at least the planted delays that lie
in the time it charges, than the recomputation of test_outside_calls_driver.py gives from the same files with the writes of the
trace charged, and the seconds that the writes took off the charges are trace_seconds, apart from the waits for outside calls.
Each line of trace.jsonl is one closed span of outside_calls.jsonl that holds its delay, no write of the trace falls inside a
model request, and the replay and the checks of the ledger pass."""
import importlib.util
import json
import time
from pathlib import Path

import pytest

from CausalDiagnosis.datasets.hyd_1.hyd_1_tables import default_facts_path

if not Path(default_facts_path()).exists():
    pytest.skip("no data file in this clone, as ASSETS_WITHOUT_DATA=1 states", allow_module_level=True)
if importlib.util.find_spec("mcp") is None:
    pytest.skip("needs the mcp package", allow_module_level=True)

from CausalDiagnosis.experiments.episode_runners import run_episodes
from CausalDiagnosis.experiments.episode_runners.run_folder_layout import STATE_FILE, read_rows
from CausalDiagnosis.experiments.episode_runners.tests import test_outside_calls_driver as driver_clock
from CausalDiagnosis.experiments.run_verification.replay_check import run_record_checks, run_replay
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import ScriptedEndpoint
from CausalDiagnosis.frameworks.AssetOpsBench.agents.tests.test_plan_execute_driver import MODEL, _script
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP import episode_state as episode
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP.tests.test_outside_calls_clock import minus
from CausalDiagnosis.mcp_servers.utils import transcript
from CausalDiagnosis.utils import episode_trace, outside_calls
from CausalDiagnosis.utils.json_files import read_json

DELAY = 0.3  # seconds slept inside every append to trace.jsonl, far above the time of an append and of a service's credit
SLACK = 1e-5  # the rounding of the stored sums of the charge and of the recomputation, far below DELAY
TRACE = "trace"  # the kind of line as a literal, so that the file runs on a tree without it and fails there by its values
BARE_TASKS = [driver_clock.TASKS[0], driver_clock.TASKS[2]]  # the profile and the end, no call of the diagnostics server


@pytest.fixture(scope="module")
def plays(tmp_path_factory):
    """Plan-and-Execute on the preset without the MCP and the CausalDiagnosis agent with it, each with DELAY slept inside every
    append to trace.jsonl, whose monotonic readings are kept; a play that raised is kept as its error, so that its tests name it."""
    folder = tmp_path_factory.mktemp("trace_plays")
    delays = []
    with pytest.MonkeyPatch.context() as patch:
        append = episode_trace._append

        def slowed(*args):
            began = time.monotonic()
            time.sleep(DELAY)
            delays.append((began, time.monotonic()))
            append(*args)
        patch.setattr(episode_trace, "_append", slowed)

        def bare_port():
            patch.setenv("API_KEY", "stand-in-key")
            patch.setenv("NO_PROXY", "127.0.0.1,localhost")
            driver_clock._healthy_endpoint(patch)
            with ScriptedEndpoint(_script("plan_execute", BARE_TASKS), model=MODEL) as endpoint:
                run_episodes.main(["--config", driver_clock.PRESET, "--agent", "plan_execute", "--model", MODEL, "--base-url",
                                   endpoint.base_url, "--seeds", "1", "--no-grade", "--out", str(folder / "bare"), "--no-diagnostics"])
            return next(p for p in (folder / "bare").iterdir() if p.is_dir())
        runs = {}
        for name, attempt in {"plan_execute_bare": bare_port, "causal_mcp": lambda: driver_clock._causal_play(folder / "causal", patch)}.items():
            delays.clear()
            try:
                runs[name] = (attempt(), list(delays))
            except (Exception, SystemExit) as exc:  # kept for the tests of that play
                runs[name] = exc
    return runs


def _play(plays, name):
    run = plays[name]
    if isinstance(run, BaseException):
        pytest.fail(f"the play of {name} raised {type(run).__name__}: {run}")
    run_dir, delays = run
    assert read_rows(run_dir)[0]["error"] == "", read_rows(run_dir)[0]
    return run_dir / "seed000000", delays


def _ledger(ep_dir):
    path = ep_dir / outside_calls.NAME
    return [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _charged_with_the_trace(ep_dir, monkeypatch):
    """The charge of every counted call as the clock would give it with the writes of the trace charged: the recomputation of
    test_outside_calls_driver.py from the files of the episode, fed its ledger without the lines of the trace."""
    ledger = driver_clock._ledger

    def untraced(data, handover, e):
        return ledger(b"".join(text + b"\n" for text in data.splitlines() if json.loads(text)["kind"] != TRACE), handover, e)
    monkeypatch.setattr(driver_clock, "_ledger", untraced)
    return driver_clock.recomputed(ep_dir)[0]


def _turns(ep_dir, delays, monkeypatch):
    """[(charge, charge with the writes of the trace charged, planted seconds)] per counted call. The planted seconds are those of
    the delays that lie whole between the end of the service of the call before, or the handover, and the entry of the call,
    time that the call is charged for, less any part of them inside an outside call. The harness writes the trace between the
    calls it waits on and outside its model requests, so no start of a server and no failed attempt meets a delay."""
    lines = transcript.read(ep_dir)
    after = next(line["mono"] for line in lines if line["kind"] == "handover")
    entries = {line["n"]: line["mono"] for line in lines if line["kind"] == "enter"}
    stepped = [line for line in lines if line["kind"] == "call" and line.get("stepped")]
    charges = episode.load_state(ep_dir / STATE_FILE)["think_seconds"]
    with_trace = _charged_with_the_trace(ep_dir, monkeypatch)
    assert len(charges) == len(stepped) == len(with_trace) > 1
    ledger = _ledger(ep_dir)
    closes = {line["id"]: line["close"] for line in ledger if line["kind"] != TRACE and "close" in line}
    turns = []
    for line, charge, charged in zip(stepped, charges, with_trace):
        e = entries[line["enter_n"]]
        calls = [(x["open"], closes.get(x["id"], e)) for x in ledger if x["kind"] in ("call", "opening") and "open" in x]
        planted = minus([(a, b) for a, b in delays if after <= a and b <= e], calls)
        turns.append((charge, charged, sum(b - a for a, b in planted)))
        after = line["end_mono"]
    return turns


PLAYS = ("plan_execute_bare", "causal_mcp")


@pytest.mark.parametrize("name", PLAYS)
def test_a_delay_inside_the_writes_of_the_trace_is_not_charged(plays, name, monkeypatch):
    ep_dir, delays = _play(plays, name)
    turns = _turns(ep_dir, delays, monkeypatch)
    assert all(charged - charge >= planted - SLACK for charge, charged, planted in turns), turns
    assert sum(planted for _charge, _charged, planted in turns) >= DELAY  # the check met a planted delay in a charged time


@pytest.mark.parametrize("name", PLAYS)
def test_each_line_of_the_trace_is_one_closed_span_that_holds_its_delay(plays, name):
    ep_dir, delays = _play(plays, name)
    spans = sorted((line["open"], line["close"]) for line in _ledger(ep_dir) if line["kind"] == TRACE)
    written = (ep_dir / episode_trace.NAME).read_text(encoding="utf-8").splitlines()
    assert len(spans) == len(written) == len(delays) > 0
    assert all(start <= a and b <= end for (start, end), (a, b) in zip(spans, sorted(delays))), (spans, delays)


@pytest.mark.parametrize("name", PLAYS)
def test_the_trace_seconds_are_what_the_writes_took_off_the_charges_apart_from_the_waits_for_outside_calls(plays, name, monkeypatch):
    ep_dir, delays = _play(plays, name)
    turns = _turns(ep_dir, delays, monkeypatch)
    state = episode.load_state(ep_dir / STATE_FILE)
    taken = sum(charged - charge for charge, charged, _planted in turns)
    spans = sum(line["close"] - line["open"] for line in _ledger(ep_dir) if line["kind"] == TRACE)
    assert state.get("trace_seconds", 0.0) == pytest.approx(taken, abs=SLACK * len(turns))
    assert sum(planted for _charge, _charged, planted in turns) - SLACK <= state.get("trace_seconds", 0.0) <= spans + SLACK
    kinds = {line["kind"] for line in _ledger(ep_dir)}
    if name == "plan_execute_bare":
        assert kinds == {TRACE} and not [key for key in ("outside_spans", "model_requests", "outside_seconds") if key in state]
    else:
        assert {"call", "opening", "request", TRACE} <= kinds and state["outside_seconds"] > 0.0


def test_no_write_of_the_trace_falls_inside_a_model_request(plays):
    """The form of the credit, the trace spans taken whole beside O minus M, charges as O and T less M would on these designs."""
    ep_dir, _delays = _play(plays, "causal_mcp")
    lines = _ledger(ep_dir)
    closes = {line["id"]: line["close"] for line in lines if line["kind"] == "request" and "close" in line}
    requests = [(line["open"], closes[line["id"]]) for line in lines if line["kind"] == "request" and "open" in line]
    traces = [(line["open"], line["close"]) for line in lines if line["kind"] == TRACE]
    assert requests and traces
    assert not [(t, r) for t in traces for r in requests if t[0] < r[1] and r[0] < t[1]]


@pytest.mark.parametrize("name", PLAYS)
def test_the_replay_and_the_checks_of_the_ledger_pass(plays, name):
    ep_dir, _delays = _play(plays, name)
    run_dir = ep_dir.parent
    assert run_record_checks.outside_call_checks(ep_dir, read_json(run_dir / "run.json"), name) == ([], [])
    result = run_replay.replay_run(run_dir)
    assert result["passed"] and result["warnings"] == [], result["problems"]
