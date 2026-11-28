"""The clock of the calls outside the environment through the driver that ships (run_episodes.main and play_one_episode, real server
processes): on a generation_time preset with the CausalDiagnosis MCP the CausalDiagnosis agent, Plan-Execute, Agent-As-Tool, the
MCP follower and the scripted wiring check each leave a ledger of outside calls, every stored think_seconds equals an independent
recomputation from transcript.jsonl, model_failures.jsonl and outside_calls.jsonl, each credited outside call lies inside the
time its design waited for it, the run checks pass, the texts that agents read name the waits on that row alone, the replay
repeats every charge and names the charge it cannot repeat without the ledger, and the harness finish at a cut and after the
last model call charges what the recomputation gives. A row without the MCP keeps no line of an outside call, its ledger
holding the writes of its trace alone, and its charges follow the clock of the starts, the services, the failed attempts and
those writes."""
import asyncio
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from CausalDiagnosis.datasets.hyd_1.hyd_1_tables import default_facts_path

if not Path(default_facts_path()).exists():
    pytest.skip("no data file in this clone, as ASSETS_WITHOUT_DATA=1 states", allow_module_level=True)
if importlib.util.find_spec("mcp") is None:
    pytest.skip("needs the mcp package", allow_module_level=True)

from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tests.test_causal_diagnosis_agent import ScriptedPlanner, _planner_endpoint, act_now_on_assetopsbench
from CausalDiagnosis.agents.utils.mcp_sessions import open_sessions
from CausalDiagnosis.experiments.episode_runners import run_episodes
from CausalDiagnosis.experiments.episode_runners.run_folder_layout import COLUMNS, STATE_FILE, read_rows
from CausalDiagnosis.experiments.episode_runners.servers_of_a_run import CAUSAL_SERVER, RIG_SERVER
from CausalDiagnosis.experiments.episode_runners import attempt_error_classes as failures, cache_flush, wall_cut
from CausalDiagnosis.experiments.episode_runners.tests.test_harness_rule import FLUSHED, _main
from CausalDiagnosis.experiments.run_verification.replay_check import run_record_checks, run_replay
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import ScriptedEndpoint
from CausalDiagnosis.frameworks.AssetOpsBench.agents.tests.test_plan_execute_driver import END_TASK, MODEL, _script
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP import episode_state as episode
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP.tests.test_outside_calls_clock import minus
from CausalDiagnosis.mcp_servers.utils import transcript
from CausalDiagnosis.utils import outside_calls
from CausalDiagnosis.utils.json_files import read_json

PRESET = "real_time"  # a generation_time preset whose configuration lists the diagnostics server
CLAUSE = "and on this row also of the time in which the agent waits for a call of the diagnostics server with no model request of its own open"
REWORDED_TIME = "the seconds between your calls, not counting the time you wait for a call of the diagnostics server,"
# the tasks of the ports: the profile, a ranking of the diagnostics server and the end, each in the form of the examples
TASKS = [("read the asset profile", "TaskAgent", "TaskAgent", [("I need the profile.", "get_asset_profile", "{}")], "The asset is hyd_1"),
         ("rank the candidate root causes", "CausalDiagnosisAgent", "CausalDiagnosisAgent", [("I need the ranking.", "rank_root_causes", "top_k=3")],
          "The ranking is read"),
         ("end the task with the summary no repair was made", "TaskAgent", "TaskAgent",
          [("I need to end the task.", END_TASK, "summary=no repair was made")], None)]


# ----- the independent recomputation of the clock -----
def _union(intervals):
    out = []
    for a, b in sorted((a, b) for a, b in intervals if b > a):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _uncovered(a, b, intervals):
    if b <= a:
        return 0.0
    return (b - a) - sum(max(0.0, min(b, y) - max(a, x)) for x, y in _union(intervals))


def _ledger(data, handover, e):
    """(spans, requests, traces) of the outside calls and the writes of the trace on record in the bytes data of a ledger, a span
    or a request still open taken up to e, the lines opened before the handover left out."""
    kept, traces = {}, []
    for line in map(json.loads, data.decode("utf-8").splitlines()):
        if line["kind"] == outside_calls.TRACE:  # one closed line per write
            if line["open"] >= handover:
                traces.append((line["open"], line["close"]))
            continue
        key = (line["kind"] == outside_calls.REQUEST, line["id"])
        if "open" in line and line["open"] >= handover:
            kept[key] = [line["open"], None]
        elif "close" in line and key in kept:
            kept[key][1] = line["close"]
    def up_to_e(requests):
        return [(a, e if b is None else b) for (is_request, _id), (a, b) in kept.items() if is_request == requests]
    return up_to_e(False), up_to_e(True), traces


def recomputed(ep_dir):
    """(charges, outside seconds, trace seconds) of every counted call of an episode folder from its transcript and its two
    ledgers alone, read up to the offsets that each stepped line names: |[u, e] less the first starts, the failed attempts, O minus
    M and the writes of the trace|, the cursor moved by the thread time of each service, never past its end."""
    lines = transcript.read(ep_dir)
    handover = next(line["mono"] for line in lines if line["kind"] == "handover")
    failures = (ep_dir / "model_failures.jsonl").read_bytes() if (ep_dir / "model_failures.jsonl").exists() else b""
    outside = (ep_dir / outside_calls.NAME).read_bytes() if (ep_dir / outside_calls.NAME).exists() else b""
    entries = {line["n"]: line for line in lines if line["kind"] == "enter"}
    u, started, starts, charges, left_out, traced, served = handover, set(), [], [], 0.0, 0.0, None
    for line in lines:
        if line["kind"] == "ready" and line.get("server") not in started:
            started.add(line.get("server"))
            if line.get("s_mono") is not None:
                c = max(0.0, min(line["r_mono"] - line["s_mono"], line["r_thread_cpu"] - line["s_thread_cpu"]))
                starts.append((line["s_mono"], line["s_mono"] + c))
        if line["kind"] != "call" or not line.get("stepped"):
            continue
        if served is not None:
            e0, f, thread0, thread1 = served
            g = max(0.0, min(f - e0, thread1 - thread0))
            u = max(u, min(f, max(e0, u) + g))
        entry = entries[line["enter_n"]]
        e = entry["mono"]
        failed = [(x["start"], x["next_start"]) for x in map(json.loads, failures[:line.get("failures_read", 0)].decode("utf-8").splitlines())]
        spans, requests, traces = _ledger(outside[:line["outside_read"]], handover, e) if "outside_read" in line else ([], [], [])
        plain = _uncovered(u, e, starts + failed)
        without_traces = _uncovered(u, e, starts + failed + minus(spans, requests))
        charge = _uncovered(u, e, starts + failed + minus(spans, requests) + traces)
        charges.append(charge)
        left_out += plain - without_traces
        traced += without_traces - charge
        u = max(u, e)
        served = (e, line["end_mono"], entry["thread_cpu"], line["end_thread_cpu"])
    return charges, left_out, traced


def assert_recomputed(ep_dir):
    state = episode.load_state(ep_dir / STATE_FILE)
    charges, left_out, traced = recomputed(ep_dir)
    assert state["think_seconds"] == pytest.approx(charges, abs=1e-6), ep_dir
    assert state.get("outside_seconds", 0.0) == pytest.approx(left_out, abs=1e-6)
    assert state.get("trace_seconds", 0.0) == pytest.approx(traced, abs=1e-6)
    return state


def spans_of(ep_dir, kind=outside_calls.CALL):
    """[(open line, close line)] of the ledger of an episode folder, of one kind, in the order of their open lines."""
    lines, _cursor = outside_calls.lines_since(ep_dir, 0)
    closes = {line["id"]: line for line in lines if "close" in line}
    return [(line, closes.get(line["id"])) for line in lines if "open" in line and line["kind"] == kind]


# ----- the plays -----
def _healthy_endpoint(patch):
    """The two requests that the driver itself sends to a model endpoint on a preset with the wall clock, the flush of the cache
    before an episode and the probe at a cut, answered as a healthy endpoint answers them, as in test_harness_rule.py."""
    patch.setattr(cache_flush, "flush_before_episode", lambda base_url, api_key=None: dict(FLUSHED))
    patch.setattr(failures, "endpoint_health", lambda *a, **k: {"ok": True, "status": 200, "error": None, "seconds": 0.0})
    patch.setattr(wall_cut, "cut_probe", lambda *a, **k: {"ok": True, "status": 200, "error": None, "seconds": 0.0, "cut_probes": 1})


def _causal_play(folder, monkeypatch, *args):
    """The causal agent on the surface that its grid lines play, the AssetOpsBench rows, against a scripted planner."""
    planner = ScriptedPlanner(act_now_on_assetopsbench)
    server, _requests = _planner_endpoint(planner)
    monkeypatch.setenv("API_KEY", "stand-in-key")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    _healthy_endpoint(monkeypatch)
    try:
        run_episodes.main(["--config", PRESET, "--agent", "causal", "--model", "vendor/stand-in-1.0", "--base-url",
                           f"http://127.0.0.1:{server.server_address[1]}/v1/", "--seeds", "1", "--no-grade", "--out", str(folder), *args])
    finally:
        server.shutdown()
    return next(p for p in Path(folder).iterdir() if p.is_dir())


def _port_play(folder, monkeypatch, agent):
    monkeypatch.setenv("API_KEY", "stand-in-key")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    _healthy_endpoint(monkeypatch)
    with ScriptedEndpoint(_script(agent, TASKS), model=MODEL) as endpoint:
        run_episodes.main(["--config", PRESET, "--agent", agent, "--model", MODEL, "--base-url", endpoint.base_url, "--seeds", "1",
                           "--no-grade", "--out", str(folder)])
    return next(p for p in Path(folder).iterdir() if p.is_dir()), endpoint


def _driver_play(folder, *args):
    run_episodes.main([*args, "--seeds", "1", "--no-grade", "--out", str(folder)])
    return next(p for p in Path(folder).iterdir() if p.is_dir()), None


@pytest.fixture(scope="module")
def plays(tmp_path_factory):
    """One episode of every design on the preset with the MCP, one of the scripted check on the same preset without it, and the
    runs whose clock leaves no wait out; a play that raised is kept as its error, so that its tests name it and no other
    play is repeated."""
    folder = tmp_path_factory.mktemp("outside_plays")
    with pytest.MonkeyPatch.context() as patch:
        def declared_port():
            _healthy_endpoint(patch)
            with ScriptedEndpoint(_script("plan_execute", TASKS), model=MODEL) as endpoint:
                return _driver_play(folder / "declared_port", "--config", "base", "--agent", "plan_execute", "--model", MODEL,
                                    "--base-url", endpoint.base_url)
        attempts = {
            "causal": lambda: (_causal_play(folder / "causal", patch), None),
            "plan_execute": lambda: _port_play(folder / "plan_execute", patch, "plan_execute"),
            "agent_as_tool": lambda: _port_play(folder / "agent_as_tool", patch, "agent_as_tool"),
            "mcp_follower": lambda: _driver_play(folder / "follower", "--config", PRESET, "--agent", "mcp_follower", "--servers", "aob"),
            "scripted": lambda: _driver_play(folder / "scripted", "--config", PRESET, "--agent", "scripted"),
            # the row without the MCP, played by the scripted check, whose plan then holds the action server's steps alone
            "no_mcp": lambda: _driver_play(folder / "no_mcp", "--config", PRESET, "--agent", "scripted", "--no-diagnostics"),
            # on the shipped path: a reference policy on the rig set of a run that lists the diagnostics server, a port on a
            # declared preset of the AssetOpsBench rows and the causal agent on the token clock bind nothing
            "oracle": lambda: _driver_play(folder / "oracle", "--config", PRESET, "--agent", "oracle"),
            "declared_port": declared_port,
            "tokens": lambda: (_causal_play(folder / "tokens", patch, "--config", "real_time_token_clock"), None),
        }
        runs = {}
        for name, attempt in attempts.items():
            try:
                runs[name] = attempt()
            except (Exception, SystemExit) as exc:  # kept for the tests of that play
                runs[name] = exc
    return _Plays(runs)


class _Plays(dict):
    """The plays by design, a play that raised failing the test that reads it."""

    def __getitem__(self, design):
        run = super().__getitem__(design)
        if isinstance(run, BaseException):
            pytest.fail(f"the play of {design} raised {type(run).__name__}: {run}")
        return run


WITH_MCP = ("causal", "plan_execute", "agent_as_tool", "mcp_follower", "scripted")
UNBOUND = ("no_mcp", "oracle", "declared_port", "tokens")  # runs whose clock leaves no wait out
# the clock block of run.json and the header of scores.csv as the tree before the build writes them
CLOCK_BLOCK_KEYS = {"model_failures", "credited_seconds", "uncredited_seconds", "uncharged_after_last_seconds", "cuts"}


@pytest.mark.parametrize("design", WITH_MCP)
def test_every_charge_of_every_design_equals_the_recomputation_from_the_files(plays, design):
    run_dir, _endpoint = plays[design]
    row = read_rows(run_dir)[0]
    assert row["error"] == "", row
    ep_dir = run_dir / "seed000000"
    calls = spans_of(ep_dir)
    assert calls and all(close is not None for _open, close in calls), calls  # every design called the diagnostics server
    assert_recomputed(ep_dir)


@pytest.mark.parametrize("design", ("causal", "plan_execute", "agent_as_tool", "mcp_follower"))
def test_each_outside_call_is_credited_within_the_wait_its_design_recorded(plays, design):
    """The seconds credited to each outside call, its span less the model requests inside it, lie above zero and at most the
    duration_ms that the trajectory of its design records around the same call, 1 ms given for the two clocks."""
    run_dir, _endpoint = plays[design]
    ep_dir = run_dir / "seed000000"
    _lines, _cursor = outside_calls.lines_since(ep_dir, 0)
    requests = [(o["open"], c["close"]) for o, c in spans_of(ep_dir, outside_calls.REQUEST) if c is not None]
    waits = [t["duration_ms"] for t in read_json(ep_dir / "trajectory.json") if t["server"] == CAUSAL_SERVER]
    credited = [sum(b - a for a, b in minus([(o["open"], c["close"])], requests)) for o, c in spans_of(ep_dir)]
    assert len(credited) == len(waits) > 0, (credited, waits)
    assert all(0.0 < seconds <= wait / 1000 + 0.001 for seconds, wait in zip(credited, waits)), (credited, waits)


@pytest.mark.parametrize("design", UNBOUND)
def test_a_run_whose_clock_leaves_no_wait_out_keeps_no_outside_call_and_the_clock_of_the_other_credits(plays, design):
    """The row without the MCP on the generation_time preset, a reference policy on the rig set of a run that lists the
    diagnostics server, a port on a declared preset of the AssetOpsBench rows and the causal agent on the token clock: no line of
    an outside call and no key of the outside calls in the state file, a ledger of the writes of the trace alone on the
    generation_time row whose agent writes a trace, and else no ledger and no new field of a transcript line, and on the wall
    clock the charges of the other credits and of the writes of the trace."""
    run_dir, _endpoint = plays[design]
    ep_dir = run_dir / "seed000000"
    assert read_rows(run_dir)[0]["error"] == ""
    kinds = {line["kind"] for line in outside_calls.lines_since(ep_dir, 0)[0]}
    assert kinds == ({outside_calls.TRACE} if design == "no_mcp" else set()), kinds  # the scripted check records its model calls
    state = assert_recomputed(ep_dir) if design in ("no_mcp", "oracle") else episode.load_state(ep_dir / STATE_FILE)
    assert not [key for key in ("outside_spans", "model_requests", "outside_seconds") if key in state]
    if not kinds:
        assert not (ep_dir / outside_calls.NAME).exists() and "outside_cursor" not in state
        assert not [line for line in transcript.read(ep_dir) if "outside_read" in line]


@pytest.mark.parametrize("design", (*WITH_MCP, *UNBOUND))
def test_the_header_of_scores_csv_and_the_clock_block_of_run_json_keep_their_fields(plays, design):
    run_dir, _endpoint = plays[design]
    with open(run_dir / "scores.csv", encoding="utf-8") as scores:
        assert scores.readline().rstrip("\n").split(",") == list(COLUMNS)
    assert set(read_json(run_dir / "run.json")["clock"]) == CLOCK_BLOCK_KEYS


@pytest.mark.parametrize("design", (*WITH_MCP, *UNBOUND))
def test_the_run_checks_of_the_ledger_pass(plays, design):
    run_dir, _endpoint = plays[design]
    meta = read_json(run_dir / "run.json")
    assert run_record_checks.outside_call_checks(run_dir / "seed000000", meta, design) == ([], [])


@pytest.mark.parametrize("design", ("causal", "plan_execute", "agent_as_tool"))
def test_the_model_requests_of_a_design_with_a_model_are_on_record(plays, design):
    """Every model call of llm_calls.json opened a request line, so run check (v) has its premise on the shipped path."""
    run_dir, _endpoint = plays[design]
    ep_dir = run_dir / "seed000000"
    assert len(spans_of(ep_dir, outside_calls.REQUEST)) >= len(read_json(ep_dir / "llm_calls.json")) > 0


@pytest.mark.parametrize("design", ("plan_execute", "agent_as_tool", "causal", "no_mcp"))
def test_the_texts_that_agents_read_name_the_waits_on_the_row_with_the_mcp_alone(plays, design):
    """The clause of the clock text stands in released.json and in the profile answer through the meter, and the reworded
    description of get_current_time in the prompts that list the task server's tools, on the generation_time row with the MCP;
    the row without the MCP holds neither."""
    run_dir, endpoint = plays[design]
    ep_dir = run_dir / "seed000000"
    timed = read_json(ep_dir / "released.json")["rules"]["clock"]["modes"]["generation_time"]
    assert (CLAUSE in timed) == (design != "no_mcp"), timed
    if endpoint is not None:
        profile = next(t for t in read_json(ep_dir / "trajectory.json") if t["tool"] == "get_asset_profile")
        assert CLAUSE in profile["response"]
        assert any(REWORDED_TIME in body["prompt"] for body in endpoint.completions())


@pytest.mark.parametrize("design", (*WITH_MCP, "no_mcp", "oracle"))
def test_the_replay_repeats_every_charge_and_every_listing(plays, design):
    run_dir, _endpoint = plays[design]
    result = run_replay.replay_run(run_dir)
    assert result["passed"] and result["listings_equal"], result["problems"]
    assert result["warnings"] == []


def test_a_replay_without_the_ledger_names_the_charges_it_cannot_repeat(plays, monkeypatch):
    run_dir, _endpoint = plays["plan_execute"]
    monkeypatch.setattr(outside_calls, "NAME", "a_ledger_that_is_not_fed.jsonl")
    result = run_replay.replay_run(run_dir)
    # the servers of the replay read no ledger, so the stepped lines they write lack the offset of the ledger and the charges move
    assert not result["passed"] and any("outside_read" in problem or "think_seconds" in problem for problem in result["problems"]), result["problems"]


def test_the_scripted_check_spans_each_call_of_the_diagnostics_server_with_the_start_of_its_process(plays, tmp_path):
    """The released executor opens one server process per call; under the wrapper of its call point each call of the
    diagnostics server is one span that holds the start of the process that served it, and the steps of the action server
    are no span. A run of the check on a declared preset writes no ledger."""
    run_dir, _endpoint = plays["scripted"]
    ep_dir = run_dir / "seed000000"
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.scripted_wiring_check import ScriptedBackend

    plan = ScriptedBackend((RIG_SERVER, CAUSAL_SERVER)).steps
    calls = spans_of(ep_dir)
    assert [o["tool"] for o, _c in calls] == [tool for _task, server, tool, _arguments in plan if server == CAUSAL_SERVER]
    ready = {line["pid"]: line for line in transcript.read(ep_dir) if line["kind"] == "ready" and line.get("server") == CAUSAL_SERVER}
    for opened, closed in calls:
        start = ready[closed["pid"]]
        assert opened["open"] <= start["s_mono"] <= start["r_mono"] <= closed["close"] and closed["outcome"] == "answered"
    run_episodes.main(["--config", "base", "--agent", "scripted", "--seeds", "1", "--no-grade", "--out", str(tmp_path / "declared")])
    declared = next(p for p in (tmp_path / "declared").iterdir() if p.is_dir())
    assert not (declared / "seed000000" / outside_calls.NAME).exists()


# ----- the harness finish on the shipped path (finish_episode, no_call_at, step) -----
def _stub_of(play):
    """A stand-in of run_causal that plays the coroutine play(sessions, backend) on real sessions of the episode's servers and
    returns what run_limited returns, as the controller would."""
    def run_causal(backend, launchers, question, options, surface=None):
        async def session_play():
            async with open_sessions(dict(launchers)) as sessions:
                return await play(sessions, backend)
        result, error, _seconds = run_episodes.run_limited(session_play, **play.limit)
        stand_in = SimpleNamespace(answer="no repair was made", error=error, end="cancelled" if error else "max_steps", end_reason="",
                                   trajectory=[], plans=[], surprises=[], revisions=0, fallbacks=0, mode_of_first_plan="", differential=[],
                                   model_calls=0, server=False, board={}, reader_faults=[], replaced_characters=[])
        return stand_in, error, 0.0
    return run_causal


def test_an_outside_call_open_at_a_cut_is_credited_up_to_the_stamp_of_the_harness_finish(tmp_path, monkeypatch):
    """A call of the diagnostics server that has not answered when the wall limit cuts the runner: its span closes at the
    cancellation, and the no_call step that the harness plays at the stamp of the cut is charged what the recomputation gives,
    the wait for the call left out."""
    from mcp import ClientSession

    answer = ClientSession.call_tool

    async def late(self, name, arguments=None, *args, **kwargs):
        if name == "get_episode_evidence":
            await asyncio.sleep(30.0)
        return await answer(self, name, arguments, *args, **kwargs)
    monkeypatch.setattr(ClientSession, "call_tool", late)

    async def play(sessions, backend):
        await sessions.call(RIG_SERVER, "get_asset_profile", {})
        await sessions.call(CAUSAL_SERVER, "get_episode_evidence", {"sensor_group": "all"})
    play.limit = {"limit_s": 25.0}  # well past the opening of the servers, well before the answer of the late call
    monkeypatch.setattr(run_episodes.agent_runs, "run_causal", _stub_of(play))
    run_dir = _main(tmp_path, monkeypatch, "--clock-mode", "generation_time")
    row = read_rows(run_dir)[0]
    assert row["wall_limit"] == "1" and row["finish_by"] == "harness", row
    ep_dir = run_dir / "seed000000"
    calls = spans_of(ep_dir)
    assert len(calls) == 1, calls
    (opened, closed), = calls
    assert closed["outcome"] == "cancelled"
    state = assert_recomputed(ep_dir)
    assert [a["type"] for a in state["actions"][-2:]] == ["no_call", "finish"]
    # the wait from the sending of the late call to the cut, which the no_call step at the stamp of the cut leaves out, less the
    # time from the stamp of the cut to the close of the span at the cancellation
    assert state["outside_seconds"] >= closed["close"] - opened["open"] - 1.0, (state["outside_seconds"], opened, closed)


def test_an_outside_call_after_the_last_model_call_leaves_the_charge_of_the_harness_finish_as_the_recomputation_gives(tmp_path, monkeypatch):
    """The last model call ends before a call of the diagnostics server, so the harness finish is stamped before that call and
    its no_call step is charged up to the stamp alone."""
    async def play(sessions, backend):
        await sessions.call(RIG_SERVER, "get_asset_profile", {})
        await asyncio.sleep(1.0)
        backend.calls.append({"prompt": "p", "reply": "r", "started_at": time.time() - 0.5, "ended_at": time.time()})
        await sessions.call(CAUSAL_SERVER, "get_episode_evidence", {"sensor_group": "all"})
    play.limit = {}
    monkeypatch.setattr(run_episodes.agent_runs, "run_causal", _stub_of(play))
    run_dir = _main(tmp_path, monkeypatch, "--clock-mode", "generation_time")
    ep_dir = run_dir / "seed000000"
    assert read_rows(run_dir)[0]["finish_by"] == "harness"
    assert len(spans_of(ep_dir)) == 1
    state = assert_recomputed(ep_dir)
    assert [a["type"] for a in state["actions"][-2:]] == ["no_call", "finish"] and state["think_seconds"][-2] > 0.5
