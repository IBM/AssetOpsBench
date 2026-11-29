"""The checks of the ledger of outside calls of an episode against the lines its servers wrote
(replay_check.run_record_checks.outside_call_checks), one planted case each: (i) a process named outside that wrote a stepped call
line and (iii) an outside process with more answered spans than call lines are refused by name; (ii) an outside process with more
call lines than spans, (iv) a call line of an action server that took no step while the episode was open and (v) fewer request
openings than model calls are named as warnings; a clean episode and an episode without the ledger give neither. The writes of the
trace, which share the ledger, are no call of a server: among the calls they change no check, and a ledger that holds them alone is
checked as an episode without the ledger."""
import json
import random

import pytest

from CausalDiagnosis.experiments.run_verification.replay_check import run_record_checks as checks

META = {"servers": ["iot", "fmsr", "wo", "task", "causal_diagnosis"]}
ADVISOR = 4242  # the process of the diagnostics server
LEDGER = "outside_calls.jsonl"


def episode(tmp_path, calls, spans, requests=0, model_calls=0, ended=True):
    """An episode folder with transcript call lines (server, pid, stepped), ledger spans (pid, outcome) of kind call, request
    lines, an llm_calls.json of model_calls entries and a hidden log that ends when ended."""
    folder = tmp_path / "ep"
    (folder / "hidden").mkdir(parents=True)
    lines = [{"n": 0, "kind": "start"}] + [{"n": n, "kind": "call", "server": server, "pid": pid, "stepped": stepped}
                                          for n, (server, pid, stepped) in enumerate(calls, 1)]
    (folder / "transcript.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    ledger = []
    for number, (pid, outcome) in enumerate(spans, 1):
        ledger += [{"kind": "call", "id": number, "pid": pid, "server": "causal_diagnosis", "tool": "rank_root_causes", "open": float(number)},
                   {"kind": "call", "id": number, "outcome": outcome, "close": number + 0.5}]
    ledger += [{"kind": "request", "id": 100 + k, "open": 50.0 + k} for k in range(requests)]
    (folder / LEDGER).write_text("".join(json.dumps(line) + "\n" for line in ledger), encoding="utf-8")
    (folder / "llm_calls.json").write_text(json.dumps([{"prompt": "p"}] * model_calls), encoding="utf-8")
    (folder / "hidden" / "log.json").write_text(json.dumps([{"event": "reset"}, *([{"event": "end"}] if ended else [])]), encoding="utf-8")
    return folder


CLEAN = dict(calls=[("task", 7, True), ("causal_diagnosis", ADVISOR, False), ("task", 7, True)], spans=[(ADVISOR, "answered")],
             requests=3, model_calls=3)


def test_a_clean_episode_and_an_episode_without_the_ledger_give_nothing(tmp_path):
    folder = episode(tmp_path, **CLEAN)
    assert checks.outside_call_checks(folder, META, "run/ep") == ([], [])
    (folder / LEDGER).unlink()
    assert checks.outside_call_checks(folder, META, "run/ep") == ([], [])


def played(tmp_path, servers):
    """An episode folder of the clean case whose ledger and trace.jsonl the writers of the benchmark fill as the driver plays:
    two model calls, each a record of the trace with its start line and end line around one model request of the ledger, and a
    plan, under the ledger named with the outside servers, or with none as on a row without one, which writes no request line."""
    from CausalDiagnosis.utils import episode_trace, outside_calls

    folder = episode(tmp_path, **{**CLEAN, "spans": [], "requests": 0, "model_calls": 2 if servers else 0})
    calls = []
    with outside_calls.episode(folder, servers), episode_trace.bound(folder):
        for prompt in ("first", "second"):
            with episode_trace.recorded(episode_trace.MODEL_CALL, calls, {"prompt": prompt}):
                outside_calls.closed(outside_calls.opened(outside_calls.REQUEST))
                calls[-1]["reply"] = "ok"
        episode_trace.started(episode_trace.PLAN, 0, {"steps": []})
        episode_trace.ended(episode_trace.PLAN, 0, {"steps": [{"tool": "read"}]})
    return folder


def ledger_of(folder):
    return [json.loads(text) for text in (folder / LEDGER).read_text(encoding="utf-8").splitlines()]


def rewrite(folder, ledger):
    (folder / LEDGER).write_text("".join(json.dumps(line) + "\n" for line in ledger), encoding="utf-8")


def one_trace_span_fewer(folder):
    ledger = ledger_of(folder)
    ledger.remove(next(line for line in reversed(ledger) if line["kind"] == "trace"))
    rewrite(folder, ledger)


def one_trace_line_more(folder):
    with (folder / "trace.jsonl").open("a", encoding="utf-8") as trace:
        trace.write(json.dumps({"record": "plan", "index": 1, "part": "start", "fields": {}}) + "\n")


def a_trace_span_without_its_close(folder):
    ledger = ledger_of(folder)
    del next(line for line in ledger if line["kind"] == "trace")["close"]
    rewrite(folder, ledger)


def _moved_last_trace_span(folder, closes):
    """The last trace span moved past every reading of the ledger, inside a model request opened just before it, which closes
    just after it when closes and never closes otherwise."""
    ledger = ledger_of(folder)
    later = max(value for line in ledger for value in (line.get("open"), line.get("close")) if value is not None) + 10.0
    trace = next(line for line in reversed(ledger) if line["kind"] == "trace")
    trace.update(open=later, close=later + 1.0)
    request = [{"kind": "request", "id": 10_000, "open": later - 1.0}] + ([{"kind": "request", "id": 10_000, "close": later + 2.0}] if closes else [])
    rewrite(folder, ledger + request)


def a_trace_span_inside_a_model_request(folder):
    _moved_last_trace_span(folder, closes=True)


def a_trace_span_after_a_model_request_that_never_closed(folder):
    _moved_last_trace_span(folder, closes=False)


PLANTS = {one_trace_span_fewer: "holds 5 trace spans and trace.jsonl 6 lines", one_trace_line_more: "holds 6 trace spans and trace.jsonl 7 lines",
          a_trace_span_without_its_close: "1 of the 6 trace spans of the ledger of outside calls lack a reading",
          a_trace_span_inside_a_model_request: "1 of the 6 trace spans of the ledger of outside calls overlap a model request",
          a_trace_span_after_a_model_request_that_never_closed: "1 of the 6 trace spans of the ledger of outside calls overlap a model request"}
ROWS = {"outside servers": ("causal_diagnosis",), "no outside server": ()}


@pytest.mark.parametrize("row", ROWS)
def test_the_trace_spans_that_the_writers_record_pass_the_trace_check(tmp_path, row):
    """As many closed trace spans as lines of trace.jsonl and none inside a model request: the trace check and the checks of the
    ledger give nothing, on a row with outside servers and on one without, whose ledger holds the trace spans alone."""
    folder = played(tmp_path, ROWS[row])
    ledger = ledger_of(folder)
    assert len([line for line in ledger if line["kind"] == "trace"]) == len((folder / "trace.jsonl").read_text(encoding="utf-8").splitlines()) == 6
    assert len([line for line in ledger if line["kind"] == "request"]) == (4 if ROWS[row] else 0)
    assert checks.trace_span_checks(folder, "run/ep") == []
    assert checks.outside_call_checks(folder, META, "run/ep") == ([], [])


@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize("plant", PLANTS, ids=lambda plant: plant.__name__)
def test_each_plant_on_the_trace_spans_is_refused_once_by_the_run_checks(tmp_path, row, plant):
    """A trace span fewer in the ledger, a line more in trace.jsonl, a trace span without its close, a trace span inside a model
    request and one after a request that never closed: the trace check names each once, and the checks of the ledger refuse it
    among their problems, also on a row whose ledger holds the trace spans alone."""
    folder = played(tmp_path, ROWS[row])
    plant(folder)
    named = checks.trace_span_checks(folder, "run/ep")
    assert len(named) == 1 and named[0].startswith("run/ep: ") and PLANTS[plant] in named[0], named
    problems, _warnings = checks.outside_call_checks(folder, META, "run/ep")
    assert problems == named, problems


def test_an_episode_without_the_ledger_has_no_trace_check(tmp_path):
    """A row whose clock charges no wall seconds names no ledger, so its trace.jsonl is checked against nothing."""
    folder = played(tmp_path, ())
    (folder / LEDGER).unlink()
    assert checks.trace_span_checks(folder, "run/ep") == [] and checks.outside_call_checks(folder, META, "run/ep") == ([], [])

@pytest.mark.parametrize("case, planted, refused", [
    ("i", {**CLEAN, "calls": [("task", 7, True), ("causal_diagnosis", ADVISOR, True)]}, True),
    ("iii", {**CLEAN, "spans": [(ADVISOR, "answered"), (ADVISOR, "error_answer")]}, True),
    ("ii", {**CLEAN, "calls": [*CLEAN["calls"], ("causal_diagnosis", ADVISOR, False)]}, False),
    ("iv", {**CLEAN, "calls": [("task", 7, False), *CLEAN["calls"]]}, False),
    ("v", {**CLEAN, "model_calls": 4}, False),
])
def test_each_planted_case_is_named_once(tmp_path, case, planted, refused):
    problems, warnings = checks.outside_call_checks(episode(tmp_path, **planted), META, "run/ep")
    named = problems if refused else warnings
    assert len(named) == 1 and named[0].startswith("run/ep: "), (case, problems, warnings)
    assert (warnings if refused else problems) == [], (case, problems, warnings)


def test_a_row_without_request_lines_has_no_count_of_requests(tmp_path):
    """The scripted wiring check records model calls of a backend that sends no request, so its row has no request line."""
    assert checks.outside_call_checks(episode(tmp_path, **{**CLEAN, "requests": 0, "model_calls": 5}), META, "run/ep") == ([], [])


def test_an_unstepped_call_after_the_end_is_no_warning_and_one_before_an_end_never_reached_is(tmp_path):
    after_end = {**CLEAN, "calls": [*CLEAN["calls"], ("task", 7, False)]}
    assert checks.outside_call_checks(episode(tmp_path / "a", **after_end), META, "run/ep") == ([], [])
    _problems, warnings = checks.outside_call_checks(episode(tmp_path / "b", **after_end, ended=False), META, "run/ep")
    assert len(warnings) == 1 and "took no step" in warnings[0]


def with_trace_lines(folder, count, seed):
    """Put count writes of the trace at seeded places among the lines of the ledger, one closed line each with an id of its own,
    as the harness writes one for each line of trace.jsonl, which gains the lines, and before the model requests of the ledger."""
    rng = random.Random(seed)
    ledger = [json.loads(text) for text in (folder / LEDGER).read_text(encoding="utf-8").splitlines()]
    for k in range(count):
        start = rng.uniform(0.0, 40.0)
        ledger.insert(rng.randrange(len(ledger) + 1), {"kind": "trace", "id": 1000 + k, "open": start, "close": start + 0.01})
    (folder / LEDGER).write_text("".join(json.dumps(line) + "\n" for line in ledger), encoding="utf-8")
    with (folder / "trace.jsonl").open("a", encoding="utf-8") as trace:
        trace.write("".join(json.dumps({"record": "plan", "index": k, "part": "start", "fields": {}}) + "\n" for k in range(count)))
    return folder


@pytest.mark.parametrize("case, planted", [
    ("clean", CLEAN),
    ("i", {**CLEAN, "calls": [("task", 7, True), ("causal_diagnosis", ADVISOR, True)]}),
    ("iii", {**CLEAN, "spans": [(ADVISOR, "answered"), (ADVISOR, "error_answer")]}),
    ("ii", {**CLEAN, "calls": [*CLEAN["calls"], ("causal_diagnosis", ADVISOR, False)]}),
    ("iv", {**CLEAN, "calls": [("task", 7, False), *CLEAN["calls"]]}),
    ("v", {**CLEAN, "model_calls": 4}),
])
def test_trace_lines_among_the_calls_change_no_check(tmp_path, case, planted):
    """The clean episode and each planted case give the same problems and warnings with writes of the trace among the lines of
    their ledger as without them."""
    plain = checks.outside_call_checks(episode(tmp_path / "plain", **planted), META, "run/ep")
    for seed in range(5):
        traced = with_trace_lines(episode(tmp_path / f"traced{seed}", **planted), 1 + seed, seed)
        assert checks.outside_call_checks(traced, META, "run/ep") == plain, (case, seed)


def test_a_ledger_that_holds_the_trace_alone_is_checked_as_an_episode_without_the_ledger(tmp_path):
    """On a row without an outside server the ledger holds the writes of the trace alone. A call line of an action server that
    took no step while the episode was open, which warning (iv) names on a ledger of calls (the control, with one request line),
    gives nothing there, as it gives nothing on the same folder without the ledger."""
    unstepped = {**CLEAN, "calls": [("task", 7, False), *CLEAN["calls"]], "spans": [], "requests": 0, "model_calls": 0}
    control = episode(tmp_path / "control", **{**unstepped, "requests": 1})
    problems, warnings = checks.outside_call_checks(control, META, "run/ep")
    assert problems == [] and len(warnings) == 1 and "took no step" in warnings[0], (problems, warnings)
    folder = with_trace_lines(episode(tmp_path / "alone", **unstepped), 3, 0)
    assert {json.loads(text)["kind"] for text in (folder / LEDGER).read_text(encoding="utf-8").splitlines()} == {"trace"}
    assert checks.outside_call_checks(folder, META, "run/ep") == ([], [])
    (folder / LEDGER).unlink()
    assert checks.outside_call_checks(folder, META, "run/ep") == ([], [])
