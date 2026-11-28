"""The ledger of the waits of one episode inside calls to tools outside the environment, beside the model requests of the agent,
whose instants the thinking clock does not charge where no model request is open in them (CausalDiagnosis/docs/environment.md,
the clock of the thinking time).

A server stands outside the environment when the run starts it beyond its action servers, the servers that step the episode's
engine through its state file (CausalDiagnosis.experiments.episode_runners.servers_of_a_run.outside_servers). In the generation_time
mode on a run with such a server the driver names the episode folder and those servers for the time of the episode (episode),
and the benchmark's own code in the agent's process appends to outside_calls.jsonl of that folder, each line under the lock of
the file: the tool transport (CausalDiagnosis.agents.utils.mcp_sessions) an open line just before it sends a call to an outside
server and a close line with its outcome when the call ends, the same for the opening of an outside server from the start of its
process to the end of its listing, and the model client (CausalDiagnosis.utils.model_request_retry) an open line before it sends
a model request and a close line when the request ends. Each reading is taken before its line is written, so a span holds the
write of its open line and a request the writes of both of its lines. The servers read the lines appended since their last
counted call (lines_since). No line is written outside such an episode, so the folder of every other episode keeps its files, and
the file comes into being with its first line. The readings are those of the monotonic clock of the host, which the servers
compare with their own. No import of the MCP package or of the environment, so that the transport, the client and the servers
import this module alike.

The binding is a module global and no context variable, as the folder of the token ledger
(CausalDiagnosis.environment.Causal_Diagnosis_Environment.clock.token_clock) and the deadline of the episode
(CausalDiagnosis.utils.model_request_retry) are: one process plays one episode at a time, and the runner of an episode returns only
after every call of the episode has, so the episode of a call is the episode the driver names.
"""
import itertools
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from CausalDiagnosis.utils.atomic_writes_and_locks import locked

NAME = "outside_calls.jsonl"
# the kinds of line: a call of a tool of an outside server, the opening of an outside server and a model request of the agent
CALL, OPENING, REQUEST = "call", "opening", "request"
# the outcomes of the close line of a call: an answer, an answer that the server marks as an error, a transport that broke, a call
# that was cancelled and a call given up at the deadline of the episode; and of an opening, its listing or its failure
ANSWERED, ERROR_ANSWER, TRANSPORT_ERROR, CANCELLED, DEADLINE = "answered", "error_answer", "transport_error", "cancelled", "deadline"
LISTED, NOT_STARTED = "listed", "not_started"
# the episode folder and the outside servers that the driver names for the time of one episode, None outside one
_BOUND = None
_IDS = itertools.count(1)
_IDS_LOCK = threading.Lock()


@contextmanager
def episode(folder, servers):
    """Name the folder of the episode the driver plays and the servers of its run that stand outside the environment, for the
    time of the episode. Nothing is named for a run without such a server, so no line is written."""
    global _BOUND
    before, _BOUND = _BOUND, ((Path(folder), frozenset(servers)) if servers else None)
    try:
        yield
    finally:
        _BOUND = before


def is_outside(server):
    """Whether a server is one of the outside servers of the episode the driver names."""
    return _BOUND is not None and server in _BOUND[1]


def _append(folder, line):
    path = Path(folder) / NAME
    with locked(path):
        with path.open("a", encoding="utf-8") as ledger:
            ledger.write(json.dumps(line, separators=(",", ":")) + "\n")


def opened(kind, **fields):
    """Append the open line of a span of the named episode, its start read now, and return the span, None outside such an
    episode. The line is in the file before the caller goes on, so a server that reads the ledger after the caller has sent its
    call or its request finds it."""
    if _BOUND is None:
        return None
    start = time.monotonic()
    with _IDS_LOCK:
        number = next(_IDS)
    folder = _BOUND[0]
    _append(folder, {"kind": kind, "id": number, **fields, "open": start})
    return {"folder": folder, "kind": kind, "id": number}


def closed(span, outcome=None, **fields):
    """Append the close line of a span that opened returned, its end read now; nothing for None."""
    if span is None:
        return
    end = time.monotonic()
    _append(span["folder"], {"kind": span["kind"], "id": span["id"], **({} if outcome is None else {"outcome": outcome}), **fields,
                             "close": end})


def lines_since(folder, cursor):
    """(lines, new cursor): the lines appended since the byte offset cursor, in file order, as dicts. A missing ledger gives
    ([], cursor). Only whole lines are read, so a later call reads a line that was being written."""
    path = Path(folder) / NAME
    if not path.is_file():
        return [], cursor
    with locked(path):
        with path.open("rb") as ledger:
            ledger.seek(cursor)
            data = ledger.read()
    whole = data[:data.rfind(b"\n") + 1]
    return [json.loads(text) for text in whole.decode("utf-8").splitlines() if text], cursor + len(whole)


def clear(folder):
    """Remove the ledger that an earlier episode of the folder left, so that no line of it reaches the clock of a new one."""
    (Path(folder) / NAME).unlink(missing_ok=True)
