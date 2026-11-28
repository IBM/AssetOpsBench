"""The spans of calls to servers outside the environment on real server processes over stdio (CausalDiagnosis.utils.outside_calls,
the transport of CausalDiagnosis.agents.utils.mcp_sessions): while the driver names an episode with outside servers, a call to one
of them writes one open line before it is sent and one close line with its outcome when it ends, an answer, an error answer, a
server that died inside the call, a give-up at the deadline and a cancellation alike, and the opening of such a server writes a
span from the start of its process to the end of its listing. A call to another server, a call refused before it is sent and a
block outside such an episode write nothing. The ledger is read as raw lines."""
import asyncio
import json
import time
from pathlib import Path

import pytest

from CausalDiagnosis.agents.utils.mcp_sessions import ToolTransportError, open_sessions
from CausalDiagnosis.agents.utils.tests.test_mcp_sessions import pid_of, stand_in
from CausalDiagnosis.utils import model_request_retry as retry
from CausalDiagnosis.utils import outside_calls

LEDGER = "outside_calls.jsonl"  # the name as a literal, so that the test reads the file the transport writes


def ledger(folder):
    path = Path(folder) / LEDGER
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def spans(folder, kind):
    """{id: (open line, close line)} of the lines of one kind."""
    lines = [line for line in ledger(folder) if line["kind"] == kind]
    opens = {line["id"]: line for line in lines if "open" in line}
    closes = {line["id"]: line for line in lines if "close" in line}
    assert set(opens) == set(closes) and len(opens) + len(closes) == len(lines)
    return {k: (opens[k], closes[k]) for k in opens}


def play(folder, servers, outside, body):
    Path(folder).mkdir(parents=True, exist_ok=True)

    async def run():
        async with open_sessions({name: stand_in(folder, name) for name in servers}) as sessions:
            return await body(sessions)

    with outside_calls.episode(folder, outside):
        return asyncio.run(run())


def test_a_call_to_an_outside_server_writes_one_span_with_its_outcome_and_the_process_of_its_server(tmp_path):
    async def body(sessions):
        before = time.monotonic()
        await sessions.call("x", "count", {})
        await sessions.call("x", "fail", {})
        return before, time.monotonic()

    before, after = play(tmp_path, ("x",), ("x",), body)
    calls = list(spans(tmp_path, outside_calls.CALL).values())
    assert [(o["tool"], c["outcome"]) for o, c in calls] == [("count", "answered"), ("fail", "error_answer")]
    assert all(o["server"] == "x" and o["pid"] == pid_of(tmp_path, "x") for o, _c in calls)
    assert before <= calls[0][0]["open"] < calls[0][1]["close"] <= calls[1][0]["open"] < calls[1][1]["close"] <= after


def test_the_opening_of_an_outside_server_is_a_span_to_the_end_of_its_listing(tmp_path):
    play(tmp_path, ("rig", "x"), ("x",), lambda sessions: asyncio.sleep(0))
    openings = list(spans(tmp_path, outside_calls.OPENING).values())
    assert [(o["server"], c["outcome"], c["pid"]) for o, c in openings] == [("x", "listed", pid_of(tmp_path, "x"))]
    assert openings[0][0]["open"] < openings[0][1]["close"]


def test_a_server_killed_inside_the_call_closes_the_span_at_once_with_a_transport_error(tmp_path):
    async def body(sessions):
        started = time.monotonic()
        with pytest.raises(ToolTransportError):
            await sessions.call("x", "die", {})
        return started

    started = play(tmp_path, ("x",), ("x",), body)
    calls = list(spans(tmp_path, outside_calls.CALL).values())
    assert len(calls) == 1
    (opened, closed), = calls
    assert closed["outcome"] == "transport_error" and closed["close"] - started < 10


def test_a_call_given_up_at_the_deadline_closes_its_span_at_the_give_up(tmp_path):
    async def body(sessions):
        deadline = time.monotonic() + 0.5
        with pytest.raises(ToolTransportError, match="before the deadline"):
            with retry.episode_deadline(deadline):
                await sessions.call("x", "slow", {"seconds": 30.0, "path": str(tmp_path / "late.txt")})
        return deadline

    deadline = play(tmp_path, ("x",), ("x",), body)
    calls = list(spans(tmp_path, outside_calls.CALL).values())
    assert len(calls) == 1
    (opened, closed), = calls
    assert closed["outcome"] == "deadline" and deadline <= closed["close"] < deadline + 2.0


def test_a_cancelled_call_closes_its_span_with_the_cancellation(tmp_path):
    async def body(sessions):
        task = asyncio.ensure_future(sessions.call("x", "slow", {"seconds": 30.0, "path": str(tmp_path / "late.txt")}))
        await asyncio.sleep(0.5)
        cancelled_at = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return cancelled_at

    cancelled_at = play(tmp_path, ("x",), ("x",), body)
    calls = list(spans(tmp_path, outside_calls.CALL).values())
    assert len(calls) == 1
    (opened, closed), = calls
    assert closed["outcome"] == "cancelled" and cancelled_at <= closed["close"] < cancelled_at + 2.0


def test_a_call_to_another_server_and_a_call_refused_before_it_is_sent_write_nothing(tmp_path):
    async def body(sessions):
        await sessions.call("rig", "count", {})
        with pytest.raises(ToolTransportError, match="no server of that name"):
            await sessions.call("y", "count", {})
        with pytest.raises(ToolTransportError, match="was not sent"):
            with retry.episode_deadline(time.monotonic() - 1.0):
                await sessions.call("x", "count", {})

    play(tmp_path, ("rig", "x"), ("x", "y"), body)
    assert spans(tmp_path, outside_calls.CALL) == {}


def test_no_line_is_written_without_an_outside_server_or_outside_an_episode(tmp_path):
    async def body(sessions):
        await sessions.call("x", "count", {})

    play(tmp_path / "none", ("x",), (), body)
    assert not (tmp_path / "none" / LEDGER).exists()

    async def unbound():
        async with open_sessions({"x": stand_in(tmp_path / "unbound", "x")}) as sessions:
            await sessions.call("x", "count", {})

    (tmp_path / "unbound").mkdir()
    asyncio.run(unbound())
    assert not (tmp_path / "unbound" / LEDGER).exists()
