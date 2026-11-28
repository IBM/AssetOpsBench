"""The calls to tools outside the environment on the chess clock of the thinking time (CausalDiagnosis/docs/environment.md): in the
generation_time mode the instants inside a span of an outside call or of the opening of an outside server at which no model
request of the agent is open leave the charge, O minus M before the union with the other credits; a span or a request still
open at a counted call counts up to its entry, and a reading later than the entry enters only the next call; a line opened
before the handover and a ledger that an earlier episode of the folder left change nothing; the other modes, the wall limit and
an episode without a ledger keep their charges. The ledger lines are planted as raw JSON with recorded readings, so each value
below is exact."""
import dataclasses
import json
import random

import pytest

from CausalDiagnosis.environment.Causal_Diagnosis_Environment.clock import thinking_clock
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.episode_config import EpisodeConfig
from CausalDiagnosis.datasets.hyd_1.hyd_1_tables import default_facts_path
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP import episode_state as episode
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP.tests.test_chess_clock import H, pytestmark, ready, serve, started  # noqa: F401
from CausalDiagnosis.mcp_servers.utils import transcript
from CausalDiagnosis.utils import model_failures

LEDGER = "outside_calls.jsonl"  # the name as a literal, so that the file runs on a tree without the ledger and fails there by its values
NEW_KEYS = ("outside_cursor", "outside_spans", "model_requests", "outside_seconds")


def line(path, record):
    with (path.parent / LEDGER).open("a", encoding="utf-8") as ledger:
        ledger.write(json.dumps(record) + "\n")


def opened(path, number, at, kind="call"):
    line(path, {"kind": kind, "id": number, "pid": 4242, "server": "causal_diagnosis", "tool": "rank_root_causes", "open": at})


def closed(path, number, at, kind="call"):
    line(path, {"kind": kind, "id": number, "outcome": "answered", "close": at})


def span(path, number, start, end, kind="call"):
    opened(path, number, start, kind)
    closed(path, number, end, kind)


def request(path, number, start, end=None):
    line(path, {"kind": "request", "id": number, "open": start})
    if end is not None:
        line(path, {"kind": "request", "id": number, "close": end})


def minus(segments, removed):
    """The union of segments less the union of removed, measured on a grid of the end points: an oracle of its own, apart from
    the arithmetic of the clock."""
    points = sorted({p for a, b in [*segments, *removed] for p in (a, b)})
    inside = lambda t, intervals: any(a <= t < b for a, b in intervals)  # noqa: E731
    return [(a, b) for a, b in zip(points, points[1:]) if inside((a + b) / 2, segments) and not inside((a + b) / 2, removed)]


def started_in(tmp_path, mode="generation_time"):
    """An episode of a clock mode, handed over at H."""
    if mode == "generation_time":
        return started(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "episode.json"
    with episode.recorded_clock(H - 5.0, H - 5.0):
        episode.start(path, 3, dataclasses.replace(EpisodeConfig(), clock_mode=mode, think_seconds_per_cycle=10.0), default_facts_path())
    episode.hand_over(path, wall=H, mono=H)
    return path


def test_a_slow_outside_call_between_two_counted_calls_leaves_the_charge_whole(tmp_path):
    plain, planted = started(tmp_path / "a"), started(tmp_path / "b")
    for path in (plain, planted):
        serve(path, H + 1.0)
    span(planted, 1, H + 2.0, H + 9.0)
    assert serve(plain, H + 12.0) == 11.0
    assert serve(planted, H + 12.0) == 11.0 - 7.0
    assert episode.load_state(planted)["outside_seconds"] == 7.0


def test_a_slow_model_step_without_an_outside_call_is_charged_whole(tmp_path):
    assert serve(started(tmp_path), H + 30.0) == 30.0


def test_a_model_request_inside_a_closed_span_is_charged(tmp_path):
    path = started(tmp_path)
    span(path, 1, H + 2.0, H + 9.0)
    request(path, 2, H + 4.0, H + 6.0)
    assert serve(path, H + 30.0) == 30.0 - 7.0 + 2.0


@pytest.mark.parametrize("withheld, charge", [(False, 5.0), (True, 3.0)])
def test_a_request_open_inside_a_span_open_at_the_entry_is_charged_up_to_it(tmp_path, withheld, charge):
    """A span open since H + 2, a closed request [H + 3, H + 4] and a request open since H + 6 at a counted call at H + 8: O minus
    M is [H + 2, H + 3] and [H + 4, H + 6], so the charge is 8 - 3. A model client that withheld the open line of the request
    until its close would leave [H + 6, H + 8] in O minus M and charge 3, which the request lines written when they happen rule
    out."""
    path = started(tmp_path)
    opened(path, 1, H + 2.0)
    request(path, 2, H + 3.0, H + 4.0)
    if not withheld:
        request(path, 3, H + 6.0)
    assert serve(path, H + 8.0) == charge


def test_a_close_later_than_the_entry_leaves_its_span_open_at_that_call(tmp_path):
    """A span open at H + 2 and a counted call at H + 8 whose read already holds the close of the span at H + 14 and the open
    line of a request sent at H + 10, whose close at H + 17 lands after the read: the call at H + 8 is charged 8 - 6, and the next
    counted call at H + 20, with no service credit, 12 - 2, since O minus M leaves [H + 8, H + 10] of the gap. A clock that stored
    [H + 2, H + 14] as a credited segment at the first call would charge 12 - 6."""
    path = started(tmp_path)
    span(path, 1, H + 2.0, H + 14.0)
    request(path, 2, H + 10.0)
    assert serve(path, H + 8.0) == 2.0
    line(path, {"kind": "request", "id": 2, "close": H + 17.0})
    assert serve(path, H + 20.0) == 10.0


def test_parallel_and_overlapping_outside_calls_are_credited_once(tmp_path):
    path = started(tmp_path)
    span(path, 1, H + 2.0, H + 6.0)
    span(path, 2, H + 4.0, H + 8.0)
    assert serve(path, H + 10.0) == 10.0 - 6.0


def test_a_call_that_spans_a_counted_call_is_credited_up_to_the_entry_and_then_after_the_cursor(tmp_path):
    path = started(tmp_path)
    opened(path, 1, H + 2.0)
    assert serve(path, H + 5.0) == 2.0
    closed(path, 1, H + 9.0)
    assert serve(path, H + 12.0) == 7.0 - 4.0
    assert serve(path, H + 13.0) == 1.0
    assert episode.load_state(path)["outside_spans"] == {}  # a closed span that ends before the cursor is dropped at the next read


def test_accrued_thinking_counts_an_open_span_up_to_now_and_writes_nothing(tmp_path):
    path = started(tmp_path)
    opened(path, 1, H + 15.0)
    before = path.read_bytes(), (path.parent / LEDGER).read_bytes()
    seconds, _cycles = episode.accrued_thinking(path, H + 20.0)
    assert (path.read_bytes(), (path.parent / LEDGER).read_bytes()) == before
    assert seconds == 15.0


def test_the_charges_meet_the_identity_of_the_clock_with_outside_spans_and_requests_on_random_plays(tmp_path):
    """The charges sum to |[H, u_K]| less the measure of the union of the starts, the failed attempts, O minus M of the whole
    ledger and the service segments, with spans and requests that stay open across a counted call, and no charge is negative."""
    rng = random.Random(23)
    for play in range(12):
        path = started(tmp_path / str(play))
        t, u, credited, spans_, requests = H, H, [], [], []
        number = 0
        open_span = open_request = None
        for k in range(rng.randint(3, 9)):
            if rng.random() < 0.3:
                s = t + rng.uniform(0.0, 3.0)
                r = s + rng.uniform(0.0, 4.0)
                thread = rng.uniform(0.0, r - s)
                ready(path, f"server{k}", s, r, thread=thread)
                credited.append((s, s + thread))
            if rng.random() < 0.3:
                a = t + rng.uniform(0.0, 3.0)
                b = a + rng.uniform(0.0, 3.0)
                model_failures.add_failed(path.parent, a, b, 503)
                credited.append((a, b))
            e = t + rng.uniform(2.0, 9.0)
            if open_span is not None:  # the span left open at the call before closes before this one
                end = rng.uniform(t, e)
                closed(path, open_span[0], end)
                spans_.append((open_span[1], end))
                open_span = None
            if open_request is not None:
                end = rng.uniform(t, e)
                line(path, {"kind": "request", "id": open_request[0], "close": end})
                requests.append((open_request[1], end))
                open_request = None
            for _ in range(rng.randint(0, 2)):
                number += 1
                s = rng.uniform(t, e)
                if rng.random() < 0.3 and open_span is None:
                    opened(path, number, s)
                    open_span = (number, s)
                else:
                    r = rng.uniform(s, e)
                    span(path, number, s, r)
                    spans_.append((s, r))
            if rng.random() < 0.5:
                number += 1
                a = rng.uniform(t, e)
                if rng.random() < 0.3 and open_request is None:
                    request(path, number, a)
                    open_request = (number, a)
                else:
                    b = rng.uniform(a, e)
                    request(path, number, a, b)
                    requests.append((a, b))
            f = e + rng.uniform(0.0, 3.0)
            g = rng.uniform(0.0, f - e)
            assert serve(path, e, f, g) >= 0.0
            u_next = thinking_clock.advance(u, e, f, g)
            credited.append((max(e, u), u_next))
            u, t = u_next, f
        last = t + 1.0
        for pending, kept in ((open_span, spans_), (open_request, requests)):
            if pending is not None:
                kept.append((pending[1], last))
        serve(path, last)
        charges = episode.load_state(path)["think_seconds"][:-1]
        union = thinking_clock.merged(credited + minus(spans_, requests))
        covered = sum(min(b, u) - max(a, H) for a, b in union if b > H and a < u)
        assert sum(charges) == pytest.approx((u - H) - covered, abs=1e-9)


@pytest.mark.parametrize("mode", ["declared", "instant", "generated_tokens"])
def test_the_same_ledger_changes_no_charge_of_another_mode_and_adds_no_key(tmp_path, mode):
    plain, planted = started_in(tmp_path / "a", mode), started_in(tmp_path / "b", mode)
    span(planted, 1, H + 2.0, H + 9.0)
    for path in (plain, planted):
        e = H + 12.0
        with episode.recorded_clock(e, e, generated=1200, stamps=[(e, e, 0.0), (e, e, 0.0)]):  # the token total a call of that mode reads
            episode.call(path, "get_asset_profile", {}, {"type": "get_asset_profile"})
    states = [episode.load_state(path) for path in (plain, planted)]
    assert states[0]["think_seconds"] == states[1]["think_seconds"] and states[0]["think_cycles"] == states[1]["think_cycles"]
    assert not [key for key in NEW_KEYS if key in states[1]]
    assert "outside_read" not in [entry for entry in transcript.read(planted.parent) if entry["kind"] == "call"][-1]


def test_a_generation_time_episode_without_a_ledger_keeps_its_keys_and_lines_and_the_same_span_moves_the_charge(tmp_path):
    plain, planted = started(tmp_path / "a"), started(tmp_path / "b")
    span(planted, 1, H + 2.0, H + 9.0)
    assert serve(plain, H + 12.0) - serve(planted, H + 12.0) == 7.0  # the control: the test sees a change where one is due
    state = episode.load_state(plain)
    assert not [key for key in NEW_KEYS if key in state]
    calls = [entry for entry in transcript.read(plain.parent) if entry["kind"] == "call"]
    assert calls and not [entry for entry in calls if "outside_read" in entry]
    last = [entry for entry in transcript.read(planted.parent) if entry["kind"] == "call"][-1]
    assert last["outside_read"] == (planted.parent / LEDGER).stat().st_size


def test_the_opening_of_an_outside_server_is_credited_whole_and_an_action_server_start_by_its_thread_time(tmp_path):
    path = started(tmp_path)
    ready(path, "hydraulic_rig", H + 0.5, H + 3.5, thread=1.0)  # credited [H + 0.5, H + 1.5]
    ready(path, "causal_diagnosis", H + 4.5, H + 7.0, thread=1.0)  # credited [H + 4.5, H + 5.5] by its thread time
    span(path, 1, H + 4.0, H + 8.0, kind="opening")  # the whole opening, from the spawn to the end of the listing
    assert serve(path, H + 10.0) == 10.0 - 1.0 - 4.0
    state = episode.load_state(path)
    assert state["credited_seconds"]["starts"] == 2.0 and state["outside_seconds"] == 3.0


def test_the_wall_limit_does_not_move_with_the_outside_spans(tmp_path):
    from CausalDiagnosis.experiments.episode_runners.run_episodes.play_one_episode import WallLimit

    plain, planted = started(tmp_path / "a"), started(tmp_path / "b")
    span(planted, 1, H + 2.0, H + 9.0)
    opened(planted, 2, H + 10.0)
    for path in (plain, planted):
        serve(path, H + 12.0, H + 13.0, 0.5)
    assert WallLimit(planted).deadline() == WallLimit(plain).deadline()
    assert episode.load_state(planted)["credited_seconds"] == episode.load_state(plain)["credited_seconds"]


def test_a_ledger_that_an_earlier_episode_of_the_folder_left_is_removed_at_the_start(tmp_path):
    path = started(tmp_path / "first")
    opened(path, 1, H + 2.0)  # a span that the first episode left open
    restarted = started(tmp_path / "first")
    assert not (restarted.parent / LEDGER).exists()
    assert serve(restarted, H + 10.0) == 10.0


def test_a_line_opened_before_the_handover_changes_no_charge(tmp_path):
    path = started(tmp_path, hand_over=False)
    opened(path, 1, H - 3.0)  # a stale open span from before the handover
    request(path, 2, H - 2.0)
    episode.hand_over(path, wall=H, mono=H)
    span(path, 3, H + 2.0, H + 4.0)
    closed(path, 1, H + 6.0)  # the close of a span that was not taken
    assert serve(path, H + 10.0) == 10.0 - 2.0
