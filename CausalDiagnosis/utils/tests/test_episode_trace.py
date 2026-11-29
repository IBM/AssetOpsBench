"""The trace of an episode (CausalDiagnosis.utils.episode_trace): a record takes a start line and an end line that holds what it
gained or changed, also inside a nested value, the merge of the two is the record that the end file holds, and nothing is written
outside an episode; a binding inside another has start lines of its own and gives back those of the one around it."""
import copy
import json
import random

import pytest

from CausalDiagnosis.utils import episode_trace


def test_a_record_takes_a_start_line_and_an_end_line_and_their_merge_is_the_record_of_the_end_file(tmp_path):
    """A call that answers and a call that raises each take a start line with the request and an end line with what the record
    gained, so a prompt is written once, and records() gives back the list that llm_calls.json is written from."""
    calls = []
    with episode_trace.bound(tmp_path):
        with episode_trace.recorded(episode_trace.MODEL_CALL, calls, {"prompt": "a long prompt", "started_at": 1.0, "cached_tokens": None}):
            calls[-1].update(reply="ok", cached_tokens=4, ended_at=2.0)
        with pytest.raises(RuntimeError):
            with episode_trace.recorded(episode_trace.MODEL_CALL, calls, {"prompt": "another prompt", "started_at": 3.0}):
                calls[-1]["error"] = "RuntimeError: down"
                raise RuntimeError("down")
    lines = [json.loads(line) for line in (tmp_path / episode_trace.NAME).read_text(encoding="utf-8").splitlines()]
    assert [(line["record"], line["index"], line["part"]) for line in lines] == [
        ("model_call", 0, "start"), ("model_call", 0, "end"), ("model_call", 1, "start"), ("model_call", 1, "end")]
    assert lines[1]["fields"] == {"reply": "ok", "cached_tokens": 4, "ended_at": 2.0} and lines[3]["fields"] == {"error": "RuntimeError: down"}
    assert episode_trace.records(tmp_path) == {"model_call": calls}


def test_a_nested_value_that_the_record_changes_in_place_enters_the_end_line(tmp_path):
    """A list and a dict inside a record that the block changes in place, as a plan marks and adds its steps, enter the end line,
    while a nested value and a field that stay as they started do not, so records() gives back the record as it ended."""
    plans = []
    start = {"index": 1, "steps": [{"status": "pending"}], "usage": {"tokens": 1}, "plan": {"steps": [{"kind": "read"}]}}
    with episode_trace.bound(tmp_path):
        with episode_trace.recorded(episode_trace.PLAN, plans, start):
            plans[-1]["steps"][0]["status"] = "done"
            plans[-1]["steps"].append({"status": "pending"})
            plans[-1]["usage"]["tokens"] = 2
    lines = [json.loads(line) for line in (tmp_path / episode_trace.NAME).read_text(encoding="utf-8").splitlines()]
    assert lines[1]["part"] == "end" and lines[1]["fields"] == {"steps": [{"status": "done"}, {"status": "pending"}], "usage": {"tokens": 2}}
    assert episode_trace.records(tmp_path) == {"plan": plans}


def test_the_deep_copy_of_the_start_fields_falls_inside_the_span_of_the_trace_write(tmp_path):
    """The copy of the start fields that started keeps for ended is part of the write of the trace, so the one span of the
    ledger that times the start line, which the thinking clock credits, holds it: a field whose deep copy reads the monotonic
    clock and then waits is copied after the open and before the close of that span."""
    import time

    from CausalDiagnosis.utils import outside_calls

    copied, wait = [], 0.002

    class Clocked:
        def __deepcopy__(self, memo):
            copied.append(time.monotonic())
            time.sleep(wait)
            return self
    with outside_calls.episode(tmp_path, ()), episode_trace.bound(tmp_path):
        episode_trace.started(episode_trace.MODEL_CALL, 0, {"prompt": "p", "clocked": Clocked()})
    spans = [json.loads(text) for text in (tmp_path / outside_calls.NAME).read_text(encoding="utf-8").splitlines()]
    assert len(copied) == 1 and [span["kind"] for span in spans] == [outside_calls.TRACE], (copied, spans)
    assert spans[0]["open"] <= copied[0] < copied[0] + wait <= spans[0]["close"], (copied, spans)


def test_outside_an_episode_nothing_is_written_and_a_line_that_a_kill_cut_short_is_left_out(tmp_path):
    """The control: a record outside a binding enters its list and no trace. A record with an end line alone, as a failed token
    count is written at once, keeps every field, a plan with its start line alone keeps its decision, and a last line without its
    newline, as a kill in the middle of a write leaves it, is not read."""
    calls = []
    with episode_trace.recorded(episode_trace.MODEL_CALL, calls, {"prompt": "p"}):
        pass
    assert calls == [{"prompt": "p"}] and not (tmp_path / episode_trace.NAME).exists() and episode_trace.records(tmp_path) == {}
    with episode_trace.bound(tmp_path):
        episode_trace.started(episode_trace.PLAN, 0, {"index": 1, "plan": {"steps": [{"kind": "read"}]}, "steps": []})
        episode_trace.ended(episode_trace.MODEL_CALL, 0, {"kind": "tokenize", "prompt": "count me", "error": "HTTPStatusError: 500"})
    with (tmp_path / episode_trace.NAME).open("a", encoding="utf-8") as trace:
        trace.write('{"record": "plan", "index": 0, "part": "end", "fields": {"steps": [{"status": "do')
    assert episode_trace.records(tmp_path) == {"plan": [{"index": 1, "plan": {"steps": [{"kind": "read"}]}, "steps": []}],
                                               "model_call": [{"kind": "tokenize", "prompt": "count me", "error": "HTTPStatusError: 500"}]}


KINDS = (episode_trace.MODEL_CALL, episode_trace.PLAN)
SEEDS = range(60)


class InnerRaised(Exception):
    """The exception of an inner block that raises."""


def _value(rng, depth=0):
    """A field value: a number, a string or None, and below two levels also a list or a dict of such values."""
    choice = rng.randrange(5 if depth < 2 else 3)
    if choice == 0:
        return rng.randrange(100)
    if choice == 1:
        return "".join(rng.choice("abc") for _ in range(rng.randrange(1, 4)))
    if choice == 2:
        return None
    if choice == 3:
        return [_value(rng, depth + 1) for _ in range(rng.randrange(3))]
    return {f"n{i}": _value(rng, depth + 1) for i in range(rng.randrange(3))}


def _changes(rng, fields):
    """What a record does between its start and its end, as data: a field left alone, set to another value, changed in place
    inside (an item appended to a list, a key put into a dict), and fields added."""
    changes = []
    for key, value in fields.items():
        action = rng.choice(("alone", "set", "inside"))
        if action == "set":
            changes.append(("set", key, _value(rng)))
        elif action == "inside" and isinstance(value, list):
            changes.append(("append", key, _value(rng, 2)))
        elif action == "inside" and isinstance(value, dict):
            changes.append(("put", key, f"n{rng.randrange(4)}", _value(rng, 2)))
    for added in range(rng.randrange(3)):
        changes.append(("set", f"added{added}", _value(rng)))
    return changes


def _change(record, change):
    if change[0] == "set":
        record[change[1]] = copy.deepcopy(change[2])
    elif change[0] == "append":
        record[change[1]].append(copy.deepcopy(change[2]))
    else:
        record[change[1]][change[2]] = copy.deepcopy(change[3])


def _records(rng, keys=None):
    """Generated records of both kinds, (kind, index, start fields, changes), with the kinds and indexes keys or new ones, and the
    order of their start lines and of their end lines."""
    if keys is None:
        keys = [(kind, index) for kind in KINDS for index in range(rng.randrange(1, 4))]
    records = []
    for kind, index in keys:
        fields = {f"f{i}": _value(rng) for i in range(rng.randrange(1, 5))}
        records.append((kind, index, fields, _changes(rng, fields)))
    starts, ends = list(range(len(records))), list(range(len(records)))
    rng.shuffle(starts)
    rng.shuffle(ends)
    return {"records": records, "starts": starts, "ends": ends, "inner": [], "raises": False}


def _inner(rng, node, raises=False):
    """Add to node an inner binding whose records take the kinds and indexes of the records of node."""
    child = _records(rng, [(kind, index) for kind, index, _, _ in node["records"]])
    child["raises"] = raises
    node["inner"].append(child)
    return child


def _play(folder, node, around=(), nested=True):
    """Play the records of node in a binding of folder: an end line for each record of the binding around it, with its kind, its
    index and its start fields and no start line of its own, then the start lines of its records, its inner bindings when nested,
    and their end lines. A node that raises raises after its start lines and the end lines of its first half, and the exception
    reaches the caller."""
    folder.mkdir(parents=True, exist_ok=True)
    with episode_trace.bound(folder):
        for kind, index, fields, _ in around:
            episode_trace.ended(kind, index, copy.deepcopy(fields))
        live = {}
        for at in node["starts"]:
            kind, index, fields, _ = node["records"][at]
            live[at] = copy.deepcopy(fields)
            episode_trace.started(kind, index, live[at])
        for place, child in enumerate(node["inner"] if nested else ()):
            try:
                _play(folder.parent / f"{folder.name}-{place}", child, node["records"])
            except InnerRaised:
                assert child["raises"]
        for count, at in enumerate(node["ends"]):
            if node["raises"] and count == len(node["ends"]) // 2:
                raise InnerRaised(folder.name)
            kind, index, _, changes = node["records"][at]
            for change in changes:
                _change(live[at], change)
            episode_trace.ended(kind, index, live[at])


def _folders(node, name="0", around=()):
    """(name, node, the records of the binding around it) of node and of every binding inside it."""
    yield name, node, around
    for place, child in enumerate(node["inner"]):
        yield from _folders(child, f"{name}-{place}", node["records"])


def _trace(folder):
    path = folder / episode_trace.NAME
    return path.read_bytes() if path.exists() else b""


def _assert_each_binding_writes_its_trace_alone(tmp_path, root, seed):
    """The trace of every binding of the nested play equals byte for byte the trace of its records played alone, without the
    bindings inside it, with the same end lines first."""
    try:
        _play(tmp_path / "nested" / "0", root)
    except InnerRaised:
        assert root["raises"]
    for name, node, around in _folders(root):
        alone = tmp_path / "alone" / name
        try:
            _play(alone, node, around, nested=False)
        except InnerRaised:
            assert node["raises"]
        assert _trace(tmp_path / "nested" / name) == _trace(alone), f"seed {seed}, binding {name}"
        assert _trace(alone), f"seed {seed}, binding {name}"


def _seeded_cases(tmp_path, build):
    for seed in SEEDS:
        rng = random.Random(seed)
        root = _records(rng)
        build(rng, root)
        case = tmp_path / f"seed{seed}"
        case.mkdir()
        _assert_each_binding_writes_its_trace_alone(case, root, seed)


def test_a_binding_inside_another_writes_the_trace_of_its_records_alone_and_leaves_the_trace_around_it_unchanged(tmp_path):
    """Generated records of both kinds, flat and nested, changed, added to and left alone between start and end: an inner binding
    opened and closed between the start lines and the end lines of the outer records leaves the outer trace byte equal to the
    trace without it, and its own trace is that of its records played alone, although they take the kinds and indexes of the
    outer records and begin with an end line of each outer record that has no start line in the inner binding."""
    _seeded_cases(tmp_path, lambda rng, root: _inner(rng, root))


def test_an_inner_binding_that_raises_gives_the_exception_to_its_caller_and_leaves_the_trace_around_it_unchanged(tmp_path):
    """The inner block raises with start lines of its own still waiting for their end lines: the exception reaches the caller,
    the outer trace is the trace without the inner binding, and the inner trace is that of its records played alone."""
    _seeded_cases(tmp_path, lambda rng, root: _inner(rng, root, raises=True))
    with episode_trace.bound(tmp_path / "caller"):
        with pytest.raises(InnerRaised):
            with episode_trace.bound(tmp_path / "raising"):
                raise InnerRaised("reaches the caller")


def test_two_levels_of_nesting_and_two_inner_bindings_one_after_the_other(tmp_path):
    """A binding inside a binding inside another, and two inner bindings one after the other in the same outer binding, the
    second of them raising: every binding writes the trace of its records alone."""
    def build(rng, root):
        middle = _inner(rng, root)
        _inner(rng, middle)
        _inner(rng, root, raises=bool(rng.randrange(2)))
        _inner(rng, root, raises=True)
    _seeded_cases(tmp_path, build)


def test_after_the_outermost_binding_nothing_is_bound_and_no_start_field_is_left(tmp_path):
    """Start lines left without their end lines in an outer and in an inner binding, and an inner block that raises: once the
    outermost binding has closed, no folder is bound and no start field stands, so a record outside an episode writes nothing."""
    with episode_trace.bound(tmp_path / "outer"):
        episode_trace.started(episode_trace.MODEL_CALL, 0, {"prompt": "outer"})
        with pytest.raises(InnerRaised):
            with episode_trace.bound(tmp_path / "inner"):
                episode_trace.started(episode_trace.PLAN, 0, {"plan": "inner"})
                raise InnerRaised("inner")
        with episode_trace.bound(tmp_path / "second"):
            episode_trace.started(episode_trace.MODEL_CALL, 0, {"prompt": "second"})
    assert episode_trace._FOLDER is None and episode_trace._STARTS == {}
    written = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))
    calls = []
    with episode_trace.recorded(episode_trace.MODEL_CALL, calls, {"prompt": "outside"}):
        calls[-1]["reply"] = "ok"
    assert calls == [{"prompt": "outside", "reply": "ok"}]
    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == written
    assert episode_trace._STARTS == {}
