"""The step-through page of one episode, the explorer's page of it as one file: a scripted episode that
the driver writes and episodes of the action server played under a recorded clock, all under pytest's tmp_path, outside the
repository. The page holds every tool call of the trajectory in order, the hidden side of the episode behind the toggle of the
ground truth, which is off when the page opens, and no network reference; it is written to --out or to standard output and never
inside the fork or the run folder. In a browser the page reads on every tab as the public page of the same episode does,
with no element of the hidden side showing, until the toggle is on. The page draws a thinking charge in exactly the clock
modes where the engine charges one, and the charges it draws follow the engine's rule call by call. A call that never reached
a server leaves the other calls their own lines. The tests assert relations between the page and the episode files, never a
recorded value."""
import dataclasses
import importlib.util
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from CausalDiagnosis.experiments.episode_runners.run_folder_layout import STATE_FILE
from CausalDiagnosis.experiments.episode_runners.servers_of_a_run import ROOT
from CausalDiagnosis.utils.json_files import read_json
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.episode_config import EpisodeConfig
from CausalDiagnosis.datasets.hyd_1.hyd_1_tables import HEALTHY, default_facts_path
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.layers import layer_2_real_time as real_time

if not Path(default_facts_path()).exists():
    pytest.skip("hydraulic rig facts file not present, set HYD_FACTS_PATH", allow_module_level=True)
if importlib.util.find_spec("mcp") is None:
    pytest.skip("needs the mcp package", allow_module_level=True)

from CausalDiagnosis.episode_viewer import step_through_page as viewer
from CausalDiagnosis.episode_viewer.explorer import cli, data
from CausalDiagnosis.episode_viewer.tests.test_explorer import STATIC, browser_python
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP import episode_state as episode
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP.main import build_server
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP.tests.test_transcript import ask
from CausalDiagnosis.experiments.episode_runners.tests.test_run_episodes import _run

CHARGED = next(m for m in real_time.CLOCK_MODES if real_time.thinking(SimpleNamespace(clock_mode=m), 1))  # a mode that charges thinking
UNCHARGED = next(m for m in real_time.CLOCK_MODES if not real_time.thinking(SimpleNamespace(clock_mode=m), 1))
READ = ("read_sensors", {"sensor_group": "tier1", "cycles": 1})
CALLS = [READ, READ, READ, READ, ("submit_diagnosis", {**HEALTHY, "evidence_ids": ""}), ("finish", {"summary": "done"})]


def scripted_episode(tmp_path):
    run_dir, rows, _meta = _run(["--config", "static", "--agent", "scripted", "--seeds", "1"], tmp_path / "scripted")
    assert rows[0]["error"] == "", rows[0]["error"]
    return run_dir, run_dir / "seed000000"


def served_episode(folder, gap, clock_mode=CHARGED):
    """An episode folder of the action server played through the handler that the MCP package calls for a client, under a
    recorded clock that moves gap seconds per call, in a clock mode of the engine."""
    folder.mkdir(parents=True)
    path = folder / STATE_FILE
    with episode.recorded_clock(100.0, 0.0):
        episode.start(path, 3, dataclasses.replace(EpisodeConfig(), clock_mode=clock_mode), default_facts_path())
        episode.hand_over(path)
    app = build_server(path)
    for k, (tool, arguments) in enumerate(CALLS, start=1):
        with episode.recorded_clock(100.0 + k * gap, k * gap):
            ask(app, tool, arguments)
    return folder


def embedded(text):
    """The files an exported page carries inline, by the URL the page asks for them (explorer/cli.py _files)."""
    payload = re.search(r'<script type="application/json" id="explorer-data">(.*?)</script>', text, re.S).group(1)
    return json.loads(payload.replace("<\\/", "</"))


def test_a_scripted_episode_page_is_the_explorer_page_with_the_hidden_side_behind_its_toggle(tmp_path, capsys):
    run_dir, ep_dir = scripted_episode(tmp_path)
    out = tmp_path / "page.html"
    viewer.main([str(ep_dir), "--out", str(out)])
    text = out.read_text(encoding="utf-8")
    assert text.lower().startswith("<!doctype html>")
    files = embedded(text)
    # every tool call of the trajectory, in order
    calls = json.loads(files["data/data.json"])["episode"]["calls"]
    assert [c["tool"] for c in calls] == [t["tool"] for t in read_json(ep_dir / "trajectory.json")]
    # the hidden side travels with the page and the toggle is off when the page opens
    assert json.loads(files["hidden-status.json"]) == {"served": True} and "data/hidden.json" in files
    assert 'aria-pressed="false"' in text.split('id="hidden-toggle"', 1)[1].split(">", 1)[0] and "show-hidden" not in text.split("<body", 1)[1].split(">", 1)[0]
    # self-contained: no network reference, the style and the script inline
    assert set(re.findall(r"https?://[^\s\"'<>)]*", text)) <= {"http://www.w3.org/2000/svg"} and not re.search(r"<link\b|\bsrc\s*=", text, re.I)
    # written where --out says and never into the episode folder, whose files the run ledger hashes; without --out to standard output
    assert not list(ep_dir.rglob("*.html"))
    capsys.readouterr()
    viewer.main([str(ep_dir)])
    printed = capsys.readouterr().out
    # the same page, but for the time the data was read
    same = lambda text: {k: v for k, v in json.loads(text).items() if k != "generated"}  # noqa: E731
    assert printed.lower().startswith("<!doctype html>") and same(embedded(printed)["data/data.json"]) == same(files["data/data.json"])


# the page that the command writes and the public page of the same episode, opened from their files in a browser at two widths, every tab
# read with the toggle of the ground truth off, and the written page once more with it on: how many elements of the hidden side show
# and the text of the page
PAGE_SCRIPT = r'''
import json, sys
from playwright.sync_api import sync_playwright
COUNT = "() => [...document.querySelectorAll('#app .hidden-side')].filter(e => e.getClientRects().length > 0).length"
NOTES = "() => [...document.querySelectorAll('.dl-hidden-note')].map(e => e.innerText)"


def read(pg, tabs):
    marks, texts = 0, {}
    for tab in tabs:
        pg.click("#" + tab); pg.wait_for_timeout(250)
        marks += pg.evaluate(COUNT)
        texts[tab] = pg.inner_text("body")
    return {"marks": marks, "texts": texts, "notes": pg.evaluate(NOTES)}


out = {}
with sync_playwright() as p:
    try:
        b = p.chromium.launch()
    except Exception:  # the browser this playwright bundles is not installed: the Chrome of the machine
        b = p.chromium.launch(channel="chrome")
    for width in (1440, 390):
        row = {}
        for name, url in (("hidden", sys.argv[1]), ("public", sys.argv[2])):
            pg = b.new_page(viewport={"width": width, "height": 900})
            errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.goto(url); pg.wait_for_selector("[role=tab]"); pg.wait_for_timeout(400)
            tabs = pg.evaluate("() => [...document.querySelectorAll('[role=tab]')].map(t => t.id)")
            row[name] = {"tabs": tabs, "errors": errors, "note": pg.inner_text(".brand-note"), "off": read(pg, tabs)}
            if name == "hidden":
                pg.click("#hidden-toggle"); pg.wait_for_timeout(600)
                row[name]["on"] = read(pg, tabs)
            pg.close()
        out[str(width)] = row
    b.close()
print(json.dumps(out))
'''


def plain_lines(read, tab):
    """The lines of one tab that do not depend on how the page was written: no blank line, the time the data was read replaced by one
    word and the rest of its line kept, and no line of the sentence under the title row that a page written with the hidden option adds."""
    return [re.sub(r"^Data read on \S+ from ", "Data read on TIME from ", line) for line in read["texts"][tab].split("\n")
            if line.strip() and line not in read["notes"]]


def test_the_written_page_reads_as_the_public_page_until_the_toggle_is_on(tmp_path):
    python = browser_python()
    if python is None:
        pytest.skip("needs playwright with a browser, in this interpreter or the one EXPLORER_BROWSER_PYTHON names")
    _, ep_dir = scripted_episode(tmp_path)
    page, public = tmp_path / "page.html", tmp_path / "public.html"
    viewer.main([str(ep_dir), "--out", str(page)])
    cli.export(ep_dir, public)
    script = tmp_path / "read_pages.py"
    script.write_text(PAGE_SCRIPT)
    done = subprocess.run([python, str(script), page.as_uri(), public.as_uri()], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    for width, row in json.loads(done.stdout.strip().splitlines()[-1]).items():
        hidden, bare = row["hidden"], row["public"]
        assert hidden["tabs"] and hidden["tabs"] == bare["tabs"] and not hidden["errors"] and not bare["errors"], (width, hidden["tabs"], bare["tabs"], hidden["errors"], bare["errors"])
        assert "for people" in hidden["note"], (width, hidden["note"])
        # toggle off, as the page opens: no element of the hidden side shows, and every tab reads as the public page of the episode does
        assert hidden["off"]["marks"] == 0, (width, hidden["off"]["marks"])
        for tab in hidden["tabs"]:
            here, there = plain_lines(hidden["off"], tab), plain_lines(bare["off"], tab)
            assert here == there, (width, tab, sorted(set(here) ^ set(there))[:5])
        # toggle on: the same selector finds the hidden side and the text changes, so the checks above can fail
        assert hidden["on"]["marks"] > 0, width
        assert any(plain_lines(hidden["on"], tab) != plain_lines(hidden["off"], tab) for tab in hidden["tabs"]), width


def test_the_page_draws_thinking_in_exactly_the_clock_modes_where_the_engine_charges_it():
    # the thinking label and the thinking of a step show only in the clock modes of the list THINKING_MODES of app.js
    lists = re.findall(r"^const THINKING_MODES = \[([^\]]*)\];$", (STATIC / "app.js").read_text(encoding="utf-8"), re.M)
    assert len(lists) == 1, lists
    drawn = set(re.findall(r'"([^"]+)"', lists[0]))
    charging = {m for m in real_time.CLOCK_MODES if real_time.thinking(SimpleNamespace(clock_mode=m), 1)}
    assert drawn == charging, (drawn, charging)
    assert charging and charging != set(real_time.CLOCK_MODES)  # the engine holds a mode of either kind, so both sides of the rule are read


def test_the_carry_of_the_thinking_clock_follows_the_engine_rule_call_by_call(tmp_path):
    folder = served_episode(tmp_path / "charged", gap=7.3)
    state = read_json(folder / STATE_FILE)
    carry = data.think_carry(state)
    per = EpisodeConfig.from_json(state["config"]).think_seconds_per_cycle
    assert len(carry) == len(state["think_seconds"]) == len(state["think_cycles"]) == len(CALLS)
    for k, (entry, seconds, recorded) in enumerate(zip(carry, state["think_seconds"], state["think_cycles"])):
        assert entry["think_rule_cycles"] == recorded, k
        assert entry["think_carried_in"] + seconds == pytest.approx(recorded * per + entry["think_carried_out"]), k
        assert k == 0 and entry["think_carried_in"] == 0 or entry["think_carried_in"] == carry[k - 1]["think_carried_out"], k
    assert max(state["think_cycles"]) >= 1  # at least one call charges a cycle
    if "think_seconds_carried" in state:
        assert carry[-1]["think_carried_out"] == pytest.approx(state["think_seconds_carried"])
    # a clock mode that charges no thinking: no cycle and no carry, whatever the seconds
    plain = read_json(served_episode(tmp_path / "plain", gap=7.3, clock_mode=UNCHARGED) / STATE_FILE)
    assert all(e["think_rule_cycles"] == 0 and e["think_carried_out"] == 0 for e in data.think_carry(plain))


def test_one_call_that_never_reached_a_server_leaves_the_other_calls_their_lines(tmp_path):
    run_dir, ep_dir = scripted_episode(tmp_path)
    trajectory = read_json(ep_dir / "trajectory.json")
    first = next(i for i, step in enumerate(trajectory) if step.get("server") == "hydraulic_rig")
    failed = {**trajectory[first], "task": "a call that failed in the client", "response": "", "error": "the connection closed"}
    (ep_dir / "trajectory.json").write_text(json.dumps(trajectory[:first + 1] + [failed] + trajectory[first + 1:]), encoding="utf-8")
    state = read_json(ep_dir / STATE_FILE)
    rules = (read_json(ep_dir / "released.json") or {}).get("rules", {})
    calls, idle, _ = data.episode_calls(ep_dir, rules)
    assert calls[first + 1]["line"] is None and calls[first + 1]["think_seconds"] is None and calls[first + 1]["stepped"] is None
    placed = sorted([*calls, *idle], key=lambda x: x["n"] if "n" in x else x["after"] + 0.5)
    assert [x["think_seconds"] for x in placed if x["think_seconds"] is not None] == state["think_seconds"]
    assert all(c["line"] is not None for k, c in enumerate(calls) if k != first + 1)


def test_the_page_is_refused_inside_the_fork_and_inside_the_episode_folder(tmp_path):
    folder = served_episode(tmp_path / "plain", gap=1.0, clock_mode=UNCHARGED)
    for out in (ROOT / "CausalDiagnosis" / "episode_viewer" / "page.html", folder / "page.html", folder / "deeper" / "page.html"):
        with pytest.raises(SystemExit, match="lies inside"):
            viewer.main([str(folder), "--out", str(out)])
        assert not out.exists()
    assert not (folder / "deeper").exists()
