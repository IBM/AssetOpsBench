"""The writes of the episode trace on the chess clock of the thinking time (CausalDiagnosis/docs/environment.md): in the
generation_time mode each write of a line of trace.jsonl is one closed line of the ledger of outside calls with the readings of its
start and its end, and the clock leaves its whole span out of the charge, apart from the waits for outside calls; a model request
open over it takes nothing back, a line before the handover or cut short changes nothing, the other modes keep their charges and
keys, and the wall limit does not move. The first tests plant the lines as raw JSON with recorded readings, so each value below is
exact; the last ones write real lines through episode_trace on the monotonic clock of the host."""
import json
import math
import random
import time

import pytest

from CausalDiagnosis.environment.Causal_Diagnosis_Environment.clock import thinking_clock
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP import episode_state as episode
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP.tests.test_chess_clock import H, pytestmark, serve, started  # noqa: F401
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP.tests.test_outside_calls_clock import (LEDGER, NEW_KEYS, line, minus, request,
                                                                                                   span, started_in)
from CausalDiagnosis.mcp_servers.utils import transcript
from CausalDiagnosis.utils import episode_trace, model_failures, outside_calls

TRACE = "trace"  # the kind of line as a literal, so that the file runs on a tree without it and fails there by its values
TRACE_KEYS = ("trace_spans", "trace_seconds")
OUTSIDE_KEYS = tuple(key for key in NEW_KEYS if key != "outside_cursor")  # the cursor comes in with any line of the ledger


def trace(path, number, start, end):
    """One write of the trace as the harness records it: one line with both readings."""
    line(path, {"kind": TRACE, "id": number, "open": start, "close": end})


def charged(u, e, segments):
    """|[u, e] less the union of segments|, measured on a grid of the end points (minus): an oracle apart from the arithmetic of
    the clock."""
    return sum(b - a for a, b in minus([(u, e)], segments)) if e > u else 0.0


def test_a_trace_write_between_two_counted_calls_leaves_the_charge_and_adds_no_key_of_the_outside_calls(tmp_path):
    plain, planted = started(tmp_path / "a"), started(tmp_path / "b")
    for path in (plain, planted):
        serve(path, H + 1.0)
    trace(planted, 1, H + 2.0, H + 5.0)
    assert serve(plain, H + 12.0) == 11.0
    assert serve(planted, H + 12.0) == 11.0 - 3.0
    state = episode.load_state(planted)
    assert state["trace_seconds"] == 3.0
    assert not [key for key in OUTSIDE_KEYS if key in state]
    last = [entry for entry in transcript.read(planted.parent) if entry["kind"] == "call"][-1]
    assert last["outside_read"] == (planted.parent / LEDGER).stat().st_size  # the replay feeds the ledger up to it


def test_a_trace_write_is_credited_whole_beside_an_outside_call_and_each_total_counts_its_own_part(tmp_path):
    """A trace span [H + 2, H + 5] under a request [H + 4, H + 6], whose instants it keeps (trace_segments), and an outside call
    [H + 7, H + 10] with a request [H + 8, H + 9] inside it: the charge at H + 12 is 12 - 3 - 2, of which the trace took 3 and the
    outside call 2. A trace span that overlaps an outside call is counted once and, beyond the outside call, as trace time."""
    path = started(tmp_path)
    trace(path, 1, H + 2.0, H + 5.0)
    request(path, 2, H + 4.0, H + 6.0)
    span(path, 3, H + 7.0, H + 10.0)
    request(path, 4, H + 8.0, H + 9.0)
    assert serve(path, H + 12.0) == 12.0 - 3.0 - 2.0
    state = episode.load_state(path)
    assert (state["trace_seconds"], state["outside_seconds"]) == (3.0, 2.0)
    span(path, 5, H + 14.0, H + 18.0)
    trace(path, 6, H + 16.0, H + 20.0)
    assert serve(path, H + 22.0) == 10.0 - 6.0
    state = episode.load_state(path)
    assert (state["trace_seconds"], state["outside_seconds"]) == (3.0 + 2.0, 2.0 + 4.0)


def test_the_charges_and_the_two_totals_meet_their_recomputation_on_random_plays(tmp_path):
    """Spans of the trace, outside calls, model requests, failed attempts and services at random, a trace span now and then
    across a counted call: every charge is |[u, e] less the other credits, O minus M and T| and never more than e - u, the
    outside total sums what O minus M took off beyond the other credits and the trace total what T took off beyond those."""
    rng = random.Random(31)
    for play in range(12):
        path = started(tmp_path / str(play))
        t, u, credited, spans_, requests, traces = H, H, [], [], [], []
        number, outside_total, trace_total = 0, 0.0, 0.0
        for _k in range(rng.randint(3, 9)):
            e = t + rng.uniform(2.0, 9.0)
            if rng.random() < 0.3:
                a = rng.uniform(t, e)
                b = rng.uniform(a, e)
                model_failures.add_failed(path.parent, a, b, 503)
                credited.append((a, b))
            for kind in rng.choices(("call", "request", "trace"), k=rng.randint(0, 4)):
                number += 1
                s = rng.uniform(t, e)
                r = rng.uniform(s, e + (2.0 if kind == "trace" and rng.random() < 0.2 else 0.0))
                if kind == "call":
                    span(path, number, s, r)
                    spans_.append((s, r))
                elif kind == "request":
                    request(path, number, s, r)
                    requests.append((s, r))
                else:
                    trace(path, number, s, r)
                    traces.append((s, r))
            f = e + rng.uniform(0.0, 3.0)
            g = rng.uniform(0.0, f - e)
            outside = minus(spans_, requests)
            plain, without_trace, expected = (charged(u, e, credited), charged(u, e, credited + outside),
                                              charged(u, e, credited + outside + traces))
            charge = serve(path, e, f, g)
            assert charge == pytest.approx(expected, abs=1e-9) and 0.0 <= charge <= max(0.0, e - u)
            outside_total += plain - without_trace
            trace_total += without_trace - expected
            u_next = thinking_clock.advance(u, e, f, g)
            credited.append((max(e, u), u_next))
            u, t = u_next, max(f, max((r for _s, r in traces), default=f))
        state = episode.load_state(path)
        assert state.get("outside_seconds", 0.0) == pytest.approx(outside_total, abs=1e-9)
        assert state.get("trace_seconds", 0.0) == pytest.approx(trace_total, abs=1e-9)


def test_a_trace_line_before_the_handover_changes_nothing_and_one_behind_the_cursor_is_dropped(tmp_path):
    path = started(tmp_path, hand_over=False)
    trace(path, 1, H - 3.0, H - 1.0)  # a write of an earlier play of the folder
    episode.hand_over(path, wall=H, mono=H)
    trace(path, 2, H + 2.0, H + 4.0)
    assert serve(path, H + 10.0) == 10.0 - 2.0
    assert serve(path, H + 11.0) == 1.0
    assert episode.load_state(path)["trace_spans"] == {}


def test_a_trace_line_that_opens_before_the_handover_and_closes_after_it_is_not_taken(tmp_path):
    """A write of the trace in flight at the handover belongs to the play before it: read_outside_calls does not take its span,
    so none of its instants after the handover leaves the charge, while a write that opens after the handover is credited whole."""
    path = started(tmp_path)
    trace(path, 1, H - 1.0, H + 1.0)
    trace(path, 2, H + 2.0, H + 4.0)
    state = episode.load_state(path)
    episode.read_outside_calls(state, path.parent)
    assert state["trace_spans"] == {"2": [H + 2.0, H + 4.0]}
    assert serve(path, H + 10.0) == 10.0 - 2.0
    assert episode.load_state(path)["trace_seconds"] == 2.0


def test_a_trace_line_cut_short_credits_nothing_and_after_the_call_credits_nothing_behind_the_cursor(tmp_path):
    """A kill inside the write of a ledger line leaves part of one line, which no read takes; a line that comes whole after the
    counted call it belonged to lies behind the cursor, so a late record charges more and never less."""
    path = started(tmp_path)
    text = json.dumps({"kind": TRACE, "id": 1, "open": H + 2.0, "close": H + 5.0}) + "\n"
    with (path.parent / LEDGER).open("a", encoding="utf-8") as ledger:
        ledger.write(text[:20])
    assert serve(path, H + 10.0) == 10.0
    with (path.parent / LEDGER).open("a", encoding="utf-8") as ledger:
        ledger.write(text[20:])
    assert serve(path, H + 12.0) == 2.0


def test_accrued_thinking_leaves_out_the_trace_writes_and_writes_nothing(tmp_path):
    path = started(tmp_path)
    trace(path, 1, H + 5.0, H + 8.0)
    before = path.read_bytes(), (path.parent / LEDGER).read_bytes()
    seconds, _cycles = episode.accrued_thinking(path, H + 20.0)
    assert (path.read_bytes(), (path.parent / LEDGER).read_bytes()) == before
    assert seconds == 20.0 - 3.0


@pytest.mark.parametrize("mode", ["declared", "instant", "generated_tokens"])
def test_the_same_trace_lines_change_no_charge_of_another_mode_and_add_no_key(tmp_path, mode):
    plain, planted = started_in(tmp_path / "a", mode), started_in(tmp_path / "b", mode)
    trace(planted, 1, H + 2.0, H + 9.0)
    for path in (plain, planted):
        e = H + 12.0
        with episode.recorded_clock(e, e, generated=1200, stamps=[(e, e, 0.0), (e, e, 0.0)]):
            episode.call(path, "get_asset_profile", {}, {"type": "get_asset_profile"})
    states = [episode.load_state(path) for path in (plain, planted)]
    assert states[0]["think_seconds"] == states[1]["think_seconds"] and states[0]["think_cycles"] == states[1]["think_cycles"]
    assert not [key for key in (*NEW_KEYS, *TRACE_KEYS) if key in states[1]]


def test_the_wall_limit_and_the_credited_seconds_do_not_move_with_the_trace_writes(tmp_path):
    from CausalDiagnosis.experiments.episode_runners.run_episodes.play_one_episode import WallLimit

    plain, planted = started(tmp_path / "a"), started(tmp_path / "b")
    trace(planted, 1, H + 2.0, H + 9.0)
    for path in (plain, planted):
        serve(path, H + 12.0, H + 13.0, 0.5)
    assert WallLimit(planted).deadline() == WallLimit(plain).deadline()
    assert episode.load_state(planted)["credited_seconds"] == episode.load_state(plain)["credited_seconds"]


# ----- real writes through the trace of the episode -----
def ledger_lines(folder, cursor=0):
    path = folder / LEDGER
    if not path.exists():
        return [], cursor
    data = path.read_bytes()
    return [json.loads(text) for text in data[cursor:].decode("utf-8").splitlines()], len(data)


def test_each_write_of_the_trace_is_one_closed_line_of_the_ledger_named_for_the_episode_alone(tmp_path):
    """On a run without an outside server, as the driver names its ledger on the wall clock: one line per line of trace.jsonl,
    of the trace's kind, with its start and its end, and no request line; with no ledger named, or no trace bound, nothing."""
    calls = []
    with outside_calls.episode(tmp_path, ()), episode_trace.bound(tmp_path):
        with episode_trace.recorded(episode_trace.MODEL_CALL, calls, {"prompt": "p" * 5000}):
            calls[-1]["reply"] = "r"
        episode_trace.started(episode_trace.PLAN, 0, {"steps": []})
        episode_trace.ended(episode_trace.PLAN, 0, {"steps": [{"tool": "read"}]})
        assert outside_calls.opened(outside_calls.REQUEST) is None
    lines, _cursor = ledger_lines(tmp_path)
    assert len(lines) == len((tmp_path / episode_trace.NAME).read_text(encoding="utf-8").splitlines()) == 4
    assert all(set(entry) == {"kind", "id", "open", "close"} and entry["kind"] == TRACE and entry["open"] <= entry["close"]
               for entry in lines), lines
    assert len({entry["id"] for entry in lines}) == 4
    with episode_trace.bound(tmp_path / "trace_alone"):
        (tmp_path / "trace_alone").mkdir()
        episode_trace.started(episode_trace.PLAN, 0, {"steps": []})
    with outside_calls.episode(tmp_path / "ledger_alone", ()):
        (tmp_path / "ledger_alone").mkdir()
        episode_trace.started(episode_trace.PLAN, 0, {"steps": []})
    assert not (tmp_path / "trace_alone" / LEDGER).exists() and not list((tmp_path / "ledger_alone").iterdir())


def test_real_writes_of_the_trace_are_credited_as_measured_and_never_past_the_turn(tmp_path, monkeypatch):
    """Random plays of real writes through episode_trace, prompts of up to 200,000 characters, on a generation_time episode
    handed over now, with the ledger named as the driver names it on a run without an outside server. At every counted call the
    seconds that the writes took off the charge (the step of trace_seconds) equal the spans that the ledger recorded for the
    writes of that turn within the resolution of the monotonic clock (or the rounding of its readings, where that is larger),
    are at least the time inside the appends to trace.jsonl (the inner timer) and at most the time inside the calls of the trace
    (the outer timer, which also holds the write of each ledger line), and never exceed e - u, the wall time of the turn from the
    cursor after the counted call before to the entry of this one, of which the call is charged the rest. Nothing else is
    credited in these plays, the domain in which the credit equals the spans."""
    inner = []
    append = episode_trace._append

    def timed_append(*args):
        before = time.monotonic()
        append(*args)
        inner.append(time.monotonic() - before)
    monkeypatch.setattr(episode_trace, "_append", timed_append)
    resolution = time.get_clock_info("monotonic").resolution
    rng = random.Random(29)
    turns_with_writes = 0
    for play in range(6):
        folder = tmp_path / str(play)
        path = started(folder, hand_over=False)
        now = time.monotonic()
        episode.hand_over(path, wall=now, mono=now)  # now on the monotonic clock, as serve stamps its calls, so the writes follow it
        calls, cursor = [], 0
        with outside_calls.episode(folder, ()), episode_trace.bound(folder):
            for _k in range(rng.randint(2, 5)):
                inner.clear()
                outer = 0.0
                before = episode.load_state(path)
                for _write in range(rng.randint(0, 4)):
                    time.sleep(rng.uniform(0.0, 0.01))
                    record = {"prompt": "x" * rng.randint(0, 200_000)}
                    began = time.monotonic()
                    calls.append(record)
                    episode_trace.started(episode_trace.MODEL_CALL, len(calls) - 1, record)
                    outer += time.monotonic() - began
                    record["reply"] = "y" * rng.randint(0, 2_000)
                    began = time.monotonic()
                    episode_trace.ended(episode_trace.MODEL_CALL, len(calls) - 1, record)
                    outer += time.monotonic() - began
                time.sleep(rng.uniform(0.0, 0.01))
                u, e = before["charged_until_mono"], time.monotonic()
                charge = serve(path, e)
                credit = episode.load_state(path).get("trace_seconds", 0.0) - before.get("trace_seconds", 0.0)
                written, cursor = ledger_lines(folder, cursor)
                measured = sum(entry["close"] - entry["open"] for entry in written if entry["kind"] == TRACE)
                tolerance = max(resolution, 8 * math.ulp(e))
                turns_with_writes += bool(inner)
                assert sum(inner) <= credit + tolerance and credit <= outer + tolerance, (sum(inner), credit, outer)
                assert credit == pytest.approx(measured, abs=tolerance)
                assert credit <= e - u + tolerance
                assert charge == pytest.approx((e - u) - credit, abs=tolerance)
    assert turns_with_writes > 0
