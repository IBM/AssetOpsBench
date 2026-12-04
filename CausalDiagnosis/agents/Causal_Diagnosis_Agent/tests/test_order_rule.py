"""The work orders that the CausalDiagnosis agent places. An order names a component that the agent's own stated belief holds faulty:
a component that its diagnosis holds faulty and that holds no work order of the agent's yet, or, after a declaration or a reading
newer than the diagnosis, a component that the candidate its plan follows holds faulty now. The plan check and the controller at the
step ask one rule, and the plan check leaves an order that a read of the plan precedes to the controller. The board says when the
first candidates of the ranking tie and shows the steps behind a surprise as not run, and the advice after a commitment names what
the agent's belief still holds faulty without a work order. Every episode plays through the driver with a scripted model on a
development start of the asset, chosen by a property of its levels, or on the healthy control, and every script reads before it
diagnoses, except the scripts that test the refusal of a diagnosis before any reading. A diagnosis needs a reading before it. Run
folders go under pytest's tmp_path."""
import ast
import asyncio
import copy
import dataclasses
import inspect
import json
import re
from pathlib import Path
from unittest import mock

import pytest

from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tests.test_causal_diagnosis_agent import (
    ADVISED, AOB_EVIDENCE_ID, CAUSAL_SERVER, COMPONENTS, HEALTHY, HIDDEN, METERED_SERVERS, ORDER_ROW, ORDERED, READ_TOOLS, RIG_SERVER,
    TIME_LINE, VERIFYING_READ, EpisodeRunner, RecordingBackend, ScriptedPlanner, _in_process, _section, kind_of, load_config, load_world, pinned, plan_json,
    _synthetic_board, _synthetic_board_without_server, run_episodes, top_faulty)
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tests import test_causal_diagnosis_agent as causal
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tests.conftest import rig_surface
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tests.test_parallel_exploration import TINY_ASSET, asset_profile
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tests.test_shared_planning_texts import registered_names
from CausalDiagnosis.agents.Causal_Diagnosis_Agent import controller, episode_result, prompts
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.plan import Plan, Step, check_plan, order_rule, plan_check, repair_options, rule_plan, standing
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.plan.repair_budget import plan_components
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.situation_board import Board
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.situation_board.board import KIND_WORDS
from CausalDiagnosis.agents.utils import core_texts
from CausalDiagnosis.datasets.splits.development_split import DEVELOPMENT_SEED, coverage_order, development_starts, faulty_levels, starts_of_test_set
from CausalDiagnosis.experiments.episode_runners.run_episodes import planned_episodes, play_one_episode
from CausalDiagnosis.utils.json_files import read_json


FINISH = {"tool": "finish", "args": {}, "expect": {}, "evidence": []}
WAIT_ONE = {"tool": "wait_for_notification", "args": {"timeout": 1}, "expect": {}, "evidence": []}
NO_CLOCK = re.compile(r"^Time [^\n]*no clock runs", re.MULTILINE)  # the status line of a row where no cycle runs after a close
TIE = re.compile(r"The first (\d+) candidates hold equal mass")  # the sentence of the ranking whose first candidates tie
RANK_ROW = re.compile(r"^\| (\d+) \| ([^|]+) \| [^|]+ \| [^|]+ \|$", re.MULTILINE)  # rank, combination now, codes, mass
PLAN_ROW = re.compile(r"^\| (\d+) \| (\w+) \| .* \| ([a-z ]+) \|$", re.MULTILINE)  # step, tool, ..., status of the last plan
ORDER_TOOLS = ("create_work_order", "generate_work_order")  # the order call on the rig and on AssetOpsBench's servers


# ----- the starts, each chosen among the development starts of the asset by a property of its levels -----

def _faulty(levels, healthy):
    return [c for c in levels if levels[c] != healthy[c]]


def _two_faulty_and_a_healthy(levels, healthy, config):
    return 2 <= len(_faulty(levels, healthy)) < len(levels)


def _a_healthy(levels, healthy, config):
    return len(_faulty(levels, healthy)) < len(levels)


def _healthy_as_many_as_the_schedule_drops(levels, healthy, config):
    """The schedule draws the components it drops among those healthy at the start first, so with as many healthy components as it
    drops, it drops every one of them."""
    return len(levels) - len(_faulty(levels, healthy)) == config.schedule["components"] > 0


def _development_start(config_name, rule):
    """The preset widened to the development starts of its asset, as --starts development plays it, at the first development start in
    grid order whose levels meet rule(levels, healthy, config), and that start as {component: level}. A test thus names no
    combination and plays no start of the test set, and an asset without such a start fails the test by name."""
    _facts, _cycles, blocks = load_world()
    _name, config = load_config(config_name)
    healthy = {c: config.healthy[c] for c in config.components}
    starts = development_starts(play_one_episode.get_profile(config.asset_id), set(blocks))
    start = next((s for s in starts if rule(dict(zip(config.components, s)), healthy, config)), None)
    if start is None:
        pytest.fail(f"no development start of {config.asset_id} meets {rule.__name__}")
    return _widened(config, blocks, start), dict(zip(config.components, start))


def _widened(config, blocks, start):
    """The preset widened to the development starts of its asset, as --starts development plays it, at the start given."""
    widened = planned_episodes.development_config(config, blocks)
    return type(widened).from_json(dataclasses.replace(widened, start={"combination": list(start), "entry_offset": 0}).to_json())


def _episode(tmp_path, config_name, config, planner, aob, rule_only=False):
    """One episode of the causal agent through EpisodeRunner, as the driver plays it: on AssetOpsBench's servers over stdio on the
    memory store with the clock pinned, as _aob_run plays a row, or on the rig's servers in process, as _play does; with rule_only, the
    rule only controller, an internal test tool, plans every turn. Returns the episode folder."""
    facts_path, cycles, blocks = load_world()
    servers = (*METERED_SERVERS, CAUSAL_SERVER) if aob else (RIG_SERVER, CAUSAL_SERVER)
    config = pinned(config) if aob else config
    runner = EpisodeRunner(config, config_name, "causal", servers, cycles, blocks, facts_path, "causal-orders",
                           {"judge": None, "grade": True, "ranking_model": run_episodes.DEFAULT_RANKING_MODEL}, backend=RecordingBackend(planner),
                           scripted=planner, model=planner.model_id,
                           causal_options={"branches": True, "single_hypothesis": False, "plan_length": None, "expectations": True, "rule_only": rule_only},
                           **({"store": {"kind": "memory"}} if aob else {}))
    ep_dir = tmp_path / "seed000000"
    meta = {"config_name": config_name, "agent": "causal", "servers": list(servers), "model": planner.model_id,
            "clock_mode": config.clock_mode, "guidance_level": config.guidance_level}
    if aob:
        row = runner.play(ep_dir, "seed000000", 0, None, config, meta)
    else:
        with _in_process(ep_dir):
            row = runner.play(ep_dir, "seed000000", 0, None, config, meta)
    assert row["error"] == "", row["error"]
    return ep_dir


# ----- the steps of the scripts and what a test reads back -----

def _read_step(prompt):
    """The head of the reads the board advises, else one cycle of the group that verifies a repair."""
    match = ADVISED.search(prompt)
    if match is None:
        return dict(VERIFYING_READ)
    return {"tool": "read_sensors", "args": {"sensor_group": match.group(1), "cycles": int(match.group(2))}, "expect": {}, "evidence": []}


def _diagnose_rank_one(prompt):
    return {"tool": "submit_diagnosis", "args": {"candidate": 1}, "expect": {"top_rank": 1}, "evidence": AOB_EVIDENCE_ID.findall(prompt)[:3]}


def _order(component):
    return {"tool": "create_work_order", "args": {"component": component}, "expect": {}, "evidence": []}


def _ranked(prompt):
    """{rank: {component: level now}} of the ranking the board shows."""
    rows = RANK_ROW.findall(_section(prompt, "## Ranking"))
    return {int(rank): {p.rsplit(" ", 1)[0]: int(p.rsplit(" ", 1)[1]) for p in combination.strip().split(", ")} for rank, combination in rows}


def _rank_holding_faulty(prompt, component):
    """The first rank of the ranking the board shows whose candidate holds the component faulty now, or None."""
    return next((rank for rank, levels in sorted(_ranked(prompt).items()) if levels[component] != HEALTHY[component]), None)


def _close_out(prompt):
    """The plans after the orders: where no clock runs, finish; else a wait of one cycle a plan while an order is open, then one cycle
    more, the read of the cycle recorded after the last close and finish."""
    if NO_CLOCK.search(prompt):
        return plan_json([FINISH])
    if any(row[4] == "open" for row in ORDER_ROW.findall(_section(prompt, "## Work orders"))):
        return plan_json([WAIT_ONE])
    return plan_json([WAIT_ONE, dict(VERIFYING_READ), FINISH])


def _remaining_then_close_out(prompt, state):
    """The orders on the diagnosed components that hold no work order yet, then the close out."""
    left = [c for c in state["faulty"] if c not in set(ORDERED.findall(prompt))]
    return plan_json([_order(c) for c in left]) if left else _close_out(prompt)


def _records(ep_dir):
    return read_json(ep_dir / "plans.json")


def _orders_placed(ep_dir):
    """The components of every work order that the environment created, in creation order."""
    return [o["component"] for o in _records(ep_dir)["board"]["orders"].values()]


def _order_calls(ep_dir):
    return [t for t in read_json(ep_dir / "trajectory.json") if t["tool"] in ORDER_TOOLS and "refused" not in t["response"]]


def _verdict(ep_dir):
    return read_json(ep_dir / HIDDEN / "verdict.json")


def _reason_of_step(reasons, number):
    """The reason that the plan check gave for step number, without the name of the step, or None."""
    return next((r.split(": ", 1)[1] for r in reasons if r.startswith(f"step {number} (")), None)


def _opens_with_the_change(reason):
    return reason.startswith(("leave this step out", "name the candidate", "list your candidates", "read a sensor group"))


# ----- an order outside the diagnosis: refused by the plan check, by the controller behind a read, and the turns after it -----

def _outside_plans(after_cut):
    """The scripted model of an order outside its diagnosis: a plan of one read; then, on the ranking after it, a diagnosis of rank 1
    with an order on a component it holds faulty, an order on a component it holds healthy and the orders on its other faulty
    components; after that, after_cut(prompt, state) answers. state keeps the diagnosed components, the healthy one and the plan."""
    state = {}

    def plans(prompt, call):
        state.setdefault("prompts", []).append(prompt)
        if call == 1:
            return plan_json([_read_step(prompt)])
        if "steps" not in state:
            faulty = top_faulty(prompt)
            healthy = [c for c in COMPONENTS if c not in faulty]
            state.update(faulty=faulty, healthy=healthy[0] if healthy else None)
            if len(faulty) < 2 or not healthy:
                state["steps"] = []
                return plan_json([FINISH])
            state["steps"] = [_diagnose_rank_one(prompt), _order(faulty[0]), _order(healthy[0]), *[_order(c) for c in faulty[1:]]]
            return plan_json(state["steps"])
        return after_cut(prompt, state)
    return plans, state


def _the_cut_decision(ep_dir, state):
    """The plan record of the diagnosis and its orders, after asserting that the ranking after the reading gave the script what it
    needs: two faulty components and a healthy one."""
    assert len(state.get("faulty", ())) >= 2 and state.get("healthy"), f"the ranking after the reading holds no two faulty and one healthy component: {state}"
    return next(p for p in _records(ep_dir)["plans"] if any(kind_of(s) == "diagnose" for s in p["plan"]["steps"]))


def test_an_order_on_a_component_that_the_diagnosis_holds_healthy_cuts_the_plan_and_names_what_is_left(tmp_path):
    """On the base preset widened to the development starts, through AssetOpsBench's servers: the model reads, then diagnoses rank 1
    and orders one component of its diagnosis, a component the diagnosis holds healthy and the rest. The plan check cuts the plan at
    the order on the healthy component, whose reason opens with the change and lists the diagnosed components with and without a
    work order; the next planning turn reads it, no order names the healthy component and the verdict counts no unnecessary order."""
    config, _start = _development_start("base", _two_faulty_and_a_healthy)
    plans, state = _outside_plans(lambda prompt, state: _close_out(prompt))
    ep_dir = _episode(tmp_path, "base", config, ScriptedPlanner(plans), aob=True)
    decision = _the_cut_decision(ep_dir, state)
    assert decision["cut"] is not None and decision["cut"]["step"] == 3, f"the plan check did not cut the plan at the order on {state['healthy']}: {decision['cut']}"
    reason = _reason_of_step(decision["cut"]["reasons"], 3)
    assert reason is not None and _opens_with_the_change(reason) and state["healthy"] in reason, reason
    assert all(c in reason for c in state["faulty"]), (reason, state["faulty"])  # the diagnosed components, with a work order and without one
    assert reason in state["prompts"][2], "the next planning turn does not carry the reason"
    assert state["healthy"] not in _orders_placed(ep_dir) and len(_order_calls(ep_dir)) == len(_orders_placed(ep_dir))
    assert _verdict(ep_dir)["unnecessary"] == 0


def test_an_order_behind_a_read_is_judged_at_its_step_on_the_diagnosis_actually_submitted(tmp_path):
    """The same start, one plan: a read, a diagnosis that writes the levels of rank 1 out, an order on a component it holds faulty,
    one on a component it holds healthy and the rest. The read precedes the orders, so the plan check accepts the plan; the
    controller places the order of the diagnosis and refuses the other at its step before any call, a surprise with the reason."""
    config, _start = _development_start("base", _two_faulty_and_a_healthy)
    state = {}

    def plans(prompt, call):
        if "steps" in state:
            return _close_out(prompt)
        levels = _ranked(prompt)[1]
        faulty = top_faulty(prompt)
        healthy = [c for c in COMPONENTS if c not in faulty]
        state.update(faulty=faulty, healthy=healthy[0] if healthy else None)
        if not faulty or not healthy:
            state["steps"] = []
            return plan_json([FINISH])
        diagnosis = {"tool": "submit_diagnosis", "args": {c: levels[c] for c in faulty}, "expect": {}, "evidence": []}
        state["steps"] = [_read_step(prompt), diagnosis, _order(faulty[0]), _order(healthy[0]), *[_order(c) for c in faulty[1:]]]
        return plan_json(state["steps"])
    ep_dir = _episode(tmp_path, "base", config, ScriptedPlanner(plans), aob=True)
    assert state.get("faulty") and state.get("healthy"), f"rank 1 of the first ranking holds no faulty and healthy component: {state}"
    decision = next(p for p in _records(ep_dir)["plans"] if any(kind_of(s) == "diagnose" for s in p["plan"]["steps"]))
    assert decision["cut"] is None and not decision["check_problems"], decision["check_problems"]  # the orders wait for the read
    assert state["healthy"] not in _orders_placed(ep_dir), f"the order on {state['healthy']}, outside the diagnosis, reached the environment"
    assert state["faulty"][0] in _orders_placed(ep_dir)
    refused = next(s for s in decision["steps"] if kind_of(s) == "order" and s["args"]["component"] == state["healthy"])
    assert refused["status"] == "surprise" and _opens_with_the_change(refused["note"]) and state["healthy"] in refused["note"], refused


# ----- the pattern of an order list made before the reading, on the base row -----

def _first_listed_candidate_of_the_prior(tmp_path):
    """The levels of rank 1 of the ranking that the first planning turn after the opening shows, before any reading, on the base preset
    widened to the development starts: the first listed candidate of the prior."""
    seen = {}

    def plans(prompt, call):
        seen.setdefault("levels", _ranked(prompt).get(1))
        return plan_json([FINISH])
    config, _start = _development_start("base", _a_healthy)
    _episode(tmp_path / "prior", "base", config, ScriptedPlanner(plans), aob=True)
    return seen["levels"]


@pytest.fixture(scope="module")
def stale_order_list(tmp_path_factory):
    """The pattern of an order list made before any reading, on the base preset widened to the development starts and on a start with a
    healthy component that the first listed candidate of the prior holds faulty: a first plan of a read, a diagnosis of rank 1 and the
    orders of rank 1; the read surprises and stops it; the model sends the same plan again, now on the ranking after the read; then it
    orders what its diagnosis still holds faulty without a work order and finishes."""
    tmp_path = tmp_path_factory.mktemp("stale_order_list")
    prior = _first_listed_candidate_of_the_prior(tmp_path)

    def healthy_but_faulty_in_the_prior(levels, healthy, config):
        return any(levels[c] == healthy[c] != prior[c] for c in levels)
    config, start = _development_start("base", healthy_but_faulty_in_the_prior)
    state = {}

    def plans(prompt, call):
        state.setdefault("prompts", []).append(prompt)
        if call == 1:
            state["levels"] = _ranked(prompt).get(1)
            read = dict(_read_step(prompt), expect={"top_rank": 1})
            state["steps"] = [read, _diagnose_rank_one(prompt), *[_order(c) for c in top_faulty(prompt)]]
            return plan_json(state["steps"])
        if call == 2:
            state["faulty"] = top_faulty(prompt)
            return plan_json(state["steps"])
        return _remaining_then_close_out(prompt, state)
    ep_dir = _episode(tmp_path, "base", config, ScriptedPlanner(plans), aob=True)
    return ep_dir, state, prior, start


def test_the_board_says_the_first_candidates_tie_and_shows_the_steps_behind_a_surprise_as_not_run(stale_order_list):
    """The board of the first planning turn after the opening says that the first candidates of the prior hold equal mass, the board
    after the surprise of the read shows the steps behind it as not run, and the order outside the diagnosis made after the read is
    refused."""
    ep_dir, state, prior, _start = stale_order_list
    assert state["levels"] == prior, "the first planning turn shows another rank 1 than the prior's first listed candidate"
    first, after = state["prompts"][0], state["prompts"][1]
    tie = TIE.search(_section(first, "## Ranking"))
    assert tie is not None and int(tie.group(1)) >= 2, "the ranking of the prior does not say that its first candidates tie"
    records = _records(ep_dir)["plans"]
    stopped = next((p for p in records if p["surprise"] is not None and p["surprise"]["tool"] in ("read_sensors", "history")), None)
    assert stopped is not None, "the read of the first plan did not surprise on this start"
    statuses = {int(step): status for step, _tool, status in PLAN_ROW.findall(_section(after, "## Last plan"))}
    behind = range(stopped["surprise"]["step"] + 1, len(stopped["plan"]["steps"]) + 1)
    assert behind and all(statuses.get(k) == "not run" for k in behind), statuses
    assert set(_orders_placed(ep_dir)) <= set(state["faulty"]), (_orders_placed(ep_dir), state["faulty"])


def test_end_to_end_an_order_list_made_before_the_reading_leaves_no_unnecessary_order_and_the_episode_passes(stale_order_list):
    """The same episode, end to end on the path the base row ships on: the verdict counts no unnecessary order and the episode passes."""
    ep_dir, _state, _prior, _start = stale_order_list
    verdict = _verdict(ep_dir)
    assert verdict["unnecessary"] == 0, {k: verdict.get(k) for k in ("unnecessary", "pass", "failure_class", "diagnosis_all_correct")}
    assert verdict["pass"] is True, {k: verdict.get(k) for k in ("recovered", "diagnosis_all_correct", "failure_class")}


# ----- the healthy control, a declaration -----

def test_on_the_healthy_control_an_order_after_a_diagnosis_of_no_fault_is_refused_and_the_episode_passes(tmp_path):
    """The control preset, whose starts hold no fault: the model reads, lists the combination with no faulty component as a candidate of
    its own, diagnoses it and orders a component. The order is refused, no work order is created and the episode passes."""
    _name, config = load_config("healthy_control")

    def plans(prompt, call):
        if call == 1:
            return plan_json([_read_step(prompt)])
        if "Commitment: none" in prompt:
            rank = len(_ranked(prompt)) + 1  # the candidate of its own follows the ranked ones
            return json.dumps({"follow": rank, "why": "scripted: a start with no fault", "candidates": [{"cites": []}],
                               "steps": [{"tool": "submit_diagnosis", "args": {"candidate": rank}, "expect": {}, "evidence": []}, _order(COMPONENTS[0])]})
        return _close_out(prompt)
    ep_dir = _episode(tmp_path, "healthy_control", config, ScriptedPlanner(plans), aob=False)
    decision = next(p for p in _records(ep_dir)["plans"] if any(kind_of(s) == "diagnose" for s in p["plan"]["steps"]))
    assert decision["cut"] is not None and decision["cut"]["step"] == 2, f"the plan check did not cut the order: {decision['cut']}"
    assert _orders_placed(ep_dir) == [] and _order_calls(ep_dir) == []
    verdict = _verdict(ep_dir)
    assert verdict["unnecessary"] == 0 and verdict["pass"] is True, {k: verdict.get(k) for k in ("unnecessary", "pass", "diagnosis_all_correct")}


def test_after_a_declaration_an_order_needs_a_followed_candidate_that_holds_the_component_faulty(tmp_path):
    """On a development start with a healthy component, on the development preset of the rig: the model reads, declares insufficient
    evidence and orders a component that rank 1 holds faulty while its plan follows no candidate; the order is refused with the reason
    that asks for the candidate. It then orders the component following rank 1, and the order is placed."""
    config, _start = _development_start("static", _a_healthy)
    state = {}

    def plans(prompt, call):
        if call == 1:
            state["read"] = _read_step(prompt)
            return plan_json([state["read"]])
        if "component" not in state:
            faulty = top_faulty(prompt)
            state["component"] = faulty[0] if faulty else None
            declare = {"tool": "declare_insufficient_evidence", "args": {"sensor_group": state["read"]["args"]["sensor_group"], "cycles": 1},
                       "expect": {}, "evidence": AOB_EVIDENCE_ID.findall(prompt)[:2]}
            return plan_json([declare] + ([_order(faulty[0])] if faulty else []), follow=None)
        if "followed" not in state:
            state["followed"] = _rank_holding_faulty(prompt, state["component"])
            return plan_json([_order(state["component"])], follow=state["followed"])
        return _close_out(prompt)
    ep_dir = _episode(tmp_path, "static", config, ScriptedPlanner(plans), aob=False)
    assert state.get("component"), f"rank 1 after the reading holds no faulty component: {state}"
    declared = next(p for p in _records(ep_dir)["plans"] if any(kind_of(s) == "declare" for s in p["plan"]["steps"]))
    assert declared["cut"] is not None and declared["cut"]["step"] == 2, f"the order without a followed candidate was not refused: {declared['cut']}"
    reason = _reason_of_step(declared["cut"]["reasons"], 2)
    assert reason is not None and reason.startswith("name the candidate") and state["component"] in reason, reason
    assert state["followed"] is not None and _orders_placed(ep_dir) == [state["component"]]


# ----- the turns after the cut: the remaining order, and a repeated order on a component that holds a work order -----

def _repeat_then_remaining(prompt, state):
    """The model sends its plan again without the refused order, then again with it, then orders what is left and closes out."""
    sent = state.setdefault("repeats", 0)
    state["repeats"] = sent + 1
    if sent == 0:
        return plan_json([s for s in state["steps"] if s != _order(state["healthy"])])
    if sent == 1:
        return plan_json(state["steps"])
    return _remaining_then_close_out(prompt, state)


ROWS_OF_THE_TURN_AFTER = [("base", True), ("static", False)]  # the base preset, where an order closes inside its call, and a preset where orders take time


@pytest.mark.parametrize("config_name,aob", ROWS_OF_THE_TURN_AFTER)
def test_after_the_cut_the_remaining_order_of_the_diagnosis_is_placed_and_the_episode_passes(tmp_path, config_name, aob):
    """After the cut at the order outside the diagnosis, the model writes only the remaining orders of its diagnosis, then closes out:
    every diagnosed component holds one work order, none other does, and the episode passes."""
    config, _start = _development_start(config_name, _two_faulty_and_a_healthy)
    plans, state = _outside_plans(_remaining_then_close_out)
    ep_dir = _episode(tmp_path, config_name, config, ScriptedPlanner(plans), aob)
    decision = _the_cut_decision(ep_dir, state)
    assert decision["cut"] is not None and decision["cut"]["step"] == 3, f"the plan check did not cut the plan at the order on {state['healthy']}: {decision['cut']}"
    assert sorted(_orders_placed(ep_dir)) == sorted(state["faulty"]), (_orders_placed(ep_dir), state["faulty"])
    verdict = _verdict(ep_dir)
    assert verdict["unnecessary"] == 0 and verdict["pass"] is True, {k: verdict.get(k) for k in ("unnecessary", "recovered", "diagnosis_all_correct", "pass")}


@pytest.mark.parametrize("config_name,aob", ROWS_OF_THE_TURN_AFTER)
def test_a_repeated_plan_is_cut_at_the_order_on_a_component_that_holds_a_work_order_and_names_that_order(tmp_path, config_name, aob):
    """After the cut, the model sends its whole plan again, once without the refused order and once with it. Each repeat is cut at the
    order on the component that already holds a work order, before any call: where orders take time with the reason that names the
    open repair and its close, and where an order closes inside its call with the reason that names the closed work order; with the
    refused order in the plan its reason is carried too. The remaining orders are then placed and the episode passes."""
    config, _start = _development_start(config_name, _two_faulty_and_a_healthy)
    plans, state = _outside_plans(_repeat_then_remaining)
    ep_dir = _episode(tmp_path, config_name, config, ScriptedPlanner(plans), aob)
    decision = _the_cut_decision(ep_dir, state)
    assert decision["cut"] is not None and decision["cut"]["step"] == 3, f"the plan check did not cut the plan at the order on {state['healthy']}: {decision['cut']}"
    records = _records(ep_dir)
    first = state["faulty"][0]
    order_id = next(o["id"] for o in records["board"]["orders"].values() if o["component"] == first)
    repeats = records["plans"][decision["index"]:decision["index"] + 2]
    for repeat, with_refused in zip(repeats, (False, True)):
        assert repeat["cut"] is not None and repeat["cut"]["step"] == 2, repeat["cut"]
        reason = _reason_of_step(repeat["cut"]["reasons"], 2)
        if aob:
            assert reason is not None and _opens_with_the_change(reason) and order_id in reason and first in reason, reason
        else:
            assert reason is not None and reason.startswith(core_texts.OPEN_REPAIR.format(**KIND_WORDS, name=first)), reason
        assert (_reason_of_step(repeat["cut"]["reasons"], 3) is not None) is with_refused, repeat["cut"]["reasons"]
        assert all(s["status"] == "standing" for s in repeat["steps"]), repeat["steps"]  # the turn makes no call
    assert sorted(_orders_placed(ep_dir)) == sorted(state["faulty"]), (_orders_placed(ep_dir), state["faulty"])
    verdict = _verdict(ep_dir)
    assert verdict["unnecessary"] == 0 and verdict["pass"] is True, {k: verdict.get(k) for k in ("unnecessary", "recovered", "diagnosis_all_correct", "pass")}


# ----- a component that drops after the diagnosis: refused before a reading shows it, accepted after under the followed candidate -----

@pytest.fixture(scope="module")
def drop_after_the_diagnosis(tmp_path_factory):
    """On the development preset with the schedule of level drops, a start whose healthy components the schedule drops: the model reads,
    diagnoses rank 1, orders its diagnosis and the healthy component; once its orders closed and the latest first drop has passed it
    reads every sensor group, follows the first candidate that holds the dropped component faulty and orders it, then closes out."""
    tmp_path = tmp_path_factory.mktemp("drop_after_the_diagnosis")
    config, start = _development_start("timed", _healthy_as_many_as_the_schedule_drops)
    dropped = next(c for c in config.components if start[c] == config.healthy[c])
    latest_first_drop = config.schedule["first_drop"][1]
    state = {"dropped": dropped}

    def plans(prompt, call):
        if call == 1:
            return plan_json([_read_step(prompt)])
        if "faulty" not in state:
            state["faulty"] = top_faulty(prompt)
            state["steps"] = [_diagnose_rank_one(prompt), *[_order(c) for c in state["faulty"] if c != dropped], _order(dropped)]
            return plan_json(state["steps"])
        if "later_read" in state and "followed" not in state:
            state["followed"], state["advice_prompt"] = _rank_holding_faulty(prompt, dropped), prompt
            return plan_json([_order(dropped)], follow=state["followed"]) if state["followed"] else _close_out(prompt)
        if "later_read" in state or any(row[4] == "open" for row in ORDER_ROW.findall(_section(prompt, "## Work orders"))):
            return _close_out(prompt)
        time = int(TIME_LINE.search(prompt).group(1))
        if time <= latest_first_drop:  # one wait to the cycle after the latest first drop, which a notification may end sooner
            return plan_json([dict(WAIT_ONE, args={"timeout": latest_first_drop + 1 - time})])
        state["later_read"] = time
        return plan_json([{"tool": "read_sensors", "args": {"sensor_group": g, "cycles": 1}, "expect": {}, "evidence": []} for g in config.sensor_groups])
    ep_dir = _episode(tmp_path, "timed", config, ScriptedPlanner(plans), aob=False)
    return ep_dir, state


def test_an_order_on_a_component_that_drops_later_is_refused_before_a_reading_shows_it_and_placed_after(drop_after_the_diagnosis):
    """The order on the healthy component in the plan of the diagnosis is refused, since no reading is newer than the diagnosis; after
    the later reading the order on the dropped component, following a candidate that holds it faulty, reaches the environment."""
    ep_dir, state = drop_after_the_diagnosis
    dropped = state["dropped"]
    assert dropped not in state["faulty"], f"rank 1 after the first reading holds {dropped} faulty before its drop: {state['faulty']}"
    decision = next(p for p in _records(ep_dir)["plans"] if any(kind_of(s) == "diagnose" for s in p["plan"]["steps"]))
    step = len(state["steps"])
    assert decision["cut"] is not None and decision["cut"]["step"] == step, f"the plan check did not cut the early order on {dropped}: {decision['cut']}"
    reason = _reason_of_step(decision["cut"]["reasons"], step)
    assert reason is not None and _opens_with_the_change(reason) and dropped in reason, reason
    assert state.get("followed"), f"no candidate holds {dropped} faulty after the later reading"
    orders = [o for o in _records(ep_dir)["board"]["orders"].values() if o["component"] == dropped]
    assert len(orders) == 1 and orders[0]["created_t"] >= state["later_read"], orders
    assert any(t["tool_args"].get("component") == dropped for t in _order_calls(ep_dir))


def test_after_a_later_reading_the_advice_names_the_component_still_faulty_and_a_rank_to_follow(drop_after_the_diagnosis):
    """The planning turn after the later reading shows the advice line that names the dropped component, which holds no work order,
    and the rank of a candidate that holds it faulty."""
    _ep_dir, state = drop_after_the_diagnosis
    prompt = state.get("advice_prompt")
    assert prompt is not None, "the episode did not reach the turn after the later reading"
    dropped = state["dropped"]
    lines = [line for line in _section(prompt, "## Advice").splitlines()
             if dropped in line and re.search(r"\brank (\d+)\b", line) and not line.startswith("Advice of the server")]
    assert lines, "the advice names no rank to follow for " + dropped
    ranks = [int(m) for line in lines for m in re.findall(r"\brank (\d+)\b", line)]
    assert any(_ranked(prompt).get(r, {}).get(dropped, HEALTHY[dropped]) != HEALTHY[dropped] for r in ranks), (lines, _ranked(prompt))


# ----- a step without a call between two orders, in the walk of the plan check and in the environment -----

def _two_faulty(levels, healthy, config):
    return len(_faulty(levels, healthy)) >= 2


def test_a_step_without_a_call_between_two_orders_keeps_them_in_one_visit_in_the_walk_as_in_the_environment(tmp_path):
    """On the development preset with the repair rules, whose visit has a charge: the model reads, diagnoses rank 1 and orders two
    components with a read of the opening between them, which stands. The walk of the plan check prices and schedules the plan as the
    environment charges and schedules it: one visit, one visit charge, the same closes."""
    config, _start = _development_start("static", _two_faulty)
    state = {}

    def plans(prompt, call):
        if call == 1:
            return plan_json([_read_step(prompt)])
        if "steps" not in state:
            state["faulty"] = top_faulty(prompt)[:2]
            state["steps"] = [_diagnose_rank_one(prompt), _order(state["faulty"][0]), {"tool": "get_fix_history", "args": {}, "expect": {}, "evidence": []},
                              _order(state["faulty"][-1])]
            return plan_json(state["steps"])
        return _close_out(prompt)
    walks, closes = [], []
    limit_problems, visit_closes = plan_check._limit_problems, plan_check.visit_closes

    def walked_closes(profile, members):
        result = visit_closes(profile, members)
        closes.append(dict(result))
        return result

    def walked_totals(plan, board, totals):
        walks.append((plan, list(totals), list(closes)))
        closes.clear()
        return limit_problems(plan, board, totals)
    with mock.patch.object(plan_check, "_limit_problems", walked_totals), mock.patch.object(plan_check, "visit_closes", walked_closes):
        ep_dir = _episode(tmp_path, "static", config, ScriptedPlanner(plans), aob=False)
    assert len(state["faulty"]) == 2, f"rank 1 after the reading holds fewer than two faulty components: {state['faulty']}"
    plan, totals, walk_closes = next(w for w in walks if sum(1 for s in w[0].steps if s.kind == "order") == 2)
    log = read_json(ep_dir / HIDDEN / "log.json")
    created = [e for e in log if e["event"] == "work_order_created"]
    charged = sum(e["cost"] for e in created)
    assert [e["component"] for e in created] == state["faulty"] and len({e["visit"] for e in created}) == 1, created
    priced = totals[-1][0] - totals[1][0]  # the steps from the first order on, after the diagnosis
    assert priced == charged, f"the walk prices the orders and the step between them at {priced}, the environment charged {charged}"
    scheduled = {o["component"]: o["closed_t"] for o in _records(ep_dir)["board"]["orders"].values()}
    walked = {}
    for result in walk_closes:
        walked.update(result)
    assert {c: walked.get(c) for c in scheduled} == scheduled, (walked, scheduled)


# ----- the starts -----

def test_every_start_these_tests_play_is_a_development_start_and_none_of_the_test_set(stale_order_list):
    """Each start that the tests above choose by a property is a development start of its asset and no start of the test set."""
    _facts, _cycles, blocks = load_world()
    chosen = [_development_start(name, rule) for name, rule in (("base", _two_faulty_and_a_healthy), ("static", _two_faulty_and_a_healthy),
                                                                ("static", _a_healthy), ("static", _two_faulty),
                                                                ("timed", _healthy_as_many_as_the_schedule_drops))]
    chosen.append((chosen[0][0], stale_order_list[3]))  # the start of the pattern of an order list made before the reading
    for config, levels in chosen:
        profile = play_one_episode.get_profile(config.asset_id)
        combination = tuple(levels[c] for c in config.components)
        assert combination in development_starts(profile, set(blocks)) and combination not in starts_of_test_set(profile, set(blocks)), combination


# ----- the rule itself, on synthetic boards of the asset of the tests and of the tiny asset -----

def _board(asset):
    """A board with no ranking that a test does not set: the suite's synthetic board of the asset of the tests after one reading, or a
    board of the tiny asset, whose components have other names, with the prices, durations and limits that the asset declares and an
    observation count of one."""
    if asset == "hyd_1":
        board = _synthetic_board(read_first=False)
    else:
        data, profile = asset_profile(TINY_ASSET)
        declared = data["defaults"]
        profile = {**profile, "prices": declared["prices"], "durations": declared["durations"], "downtime_rate": {}, "clock_mode": "declared",
                   **{key: declared["limits"][key] for key in ("budget", "horizon", "max_steps")}}
        board = Board()
        board.set_profile(profile)
        board.status = {"time": 1, "budget_left": profile["budget"], "steps_left": profile["max_steps"], "open_work_orders": [], "episode_over": False}
        board.observations = 1
    board.orders = {}
    return board


def _levels(board, faulty):
    """The combination with the components of faulty at their first level off healthy, the others healthy."""
    healthy = board.profile["healthy"]
    return {c: next(v for v in board.profile["levels"][c] if v != healthy[c]) if c in faulty else healthy[c] for c in board.profile["components"]}


def _diagnosed(board, faulty, newer=False):
    """The board holding a diagnosis of faulty, written at the board's observations, or before them with newer."""
    board.diagnosis = {"diagnosis": _levels(board, faulty), "evidence_ids": []}
    board.commitment_observations = board.observations - 1 if newer else board.observations
    return board


def _orders_closed_on(board, components):
    for i, c in enumerate(components, 1):
        board.orders[f"wo-{i}"] = {"id": f"wo-{i}", "component": c, "created_t": 1, "expected_close_t": 1, "status": "closed", "closed_t": 1,
                                   "prediction_id": "", "visit": i}
    return board


def _candidate(board, faulty, rank=1, own=False):
    levels = _levels(board, faulty)
    return {"rank": rank, "combination": dict(levels), "current_combination": dict(levels), **({"own": True} if own else {})}


def _subsets(items):
    items = list(items)
    return [[c for i, c in enumerate(items) if mask >> i & 1] for mask in range(2 ** len(items))]


ASSETS = ["hyd_1", "tiny"]


@pytest.mark.parametrize("asset", ASSETS)
def test_on_the_evidence_of_the_diagnosis_the_orders_accepted_are_the_diagnosis_less_what_holds_an_order(asset):
    """With no reading newer than the diagnosis, for every diagnosed set, every set of components that hold a closed work order and
    every component: an order is accepted exactly when the diagnosis holds the component faulty and it holds no work order, by the
    rule and by the plan check alike."""
    components = _board(asset).profile["components"]
    for faulty in _subsets(components):
        for ordered in _subsets(components):
            for component in components:
                board = _orders_closed_on(_diagnosed(_board(asset), faulty), ordered)
                answer = order_rule.order_answer(board, component, None)
                expected = component in faulty and component not in ordered
                assert (answer.verdict == order_rule.WARRANTED) is expected, (faulty, ordered, component, answer)
                assert answer.verdict in (order_rule.WARRANTED, order_rule.REFUSED)
                reasons = check_plan(Plan(follow=None, why="", steps=[Step("create_work_order", {"component": component})]), board)
                assert (answer.reason is None or any(answer.reason in r for r in reasons)) and (expected or answer.reason is not None), reasons


@pytest.mark.parametrize("asset", ASSETS)
def test_more_belief_never_refuses_an_order_that_less_belief_accepts_and_a_later_reading_keeps_the_diagnosis(asset):
    """Adding a component to the diagnosis or to the faulty set of the followed candidate never turns an accepted order into a refused
    one, and a reading newer than the diagnosis never refuses an order that the diagnosis alone accepts."""
    components = _board(asset).profile["components"]
    pairs = [(small, large) for small in _subsets(components) for large in _subsets(components) if set(small) <= set(large)]
    for small, large in pairs:
        for component in components:
            for newer in (False, True):
                less = order_rule.order_answer(_diagnosed(_board(asset), small, newer), component, None).verdict
                more = order_rule.order_answer(_diagnosed(_board(asset), large, newer), component, None).verdict
                assert less != order_rule.WARRANTED or more == order_rule.WARRANTED, (small, large, component, newer)
            followed_less = order_rule.order_answer(_diagnosed(_board(asset), [], True), component, _candidate(_board(asset), small)).verdict
            followed_more = order_rule.order_answer(_diagnosed(_board(asset), [], True), component, _candidate(_board(asset), large)).verdict
            assert followed_less != order_rule.WARRANTED or followed_more == order_rule.WARRANTED, (small, large, component)
    for faulty in _subsets(components):
        for component in faulty:
            assert order_rule.order_answer(_diagnosed(_board(asset), faulty, newer=True), component, None).verdict == order_rule.WARRANTED


@pytest.mark.parametrize("asset", ASSETS)
def test_after_a_newer_reading_or_a_declaration_an_order_follows_a_candidate_listed_after_the_reading(asset):
    """Outside the diagnosis, after a newer reading or a declaration: no followed candidate, a candidate of the model's own listed before
    the latest reading, and a followed candidate that holds the component healthy are refused, each with its own reason; a followed
    candidate that holds it faulty now is accepted."""
    board = _board(asset)
    first, *rest = board.profile["components"]
    for commit in ("newer", "declared"):
        def fresh():
            b = _diagnosed(_board(asset), rest, newer=True)
            if commit == "declared":
                b.diagnosis, b.declaration = None, {"separating_test": {"sensor_group": next(iter(b.profile["sensor_groups"])), "cycles": 1}}
            return b
        no_followed = order_rule.order_answer(fresh(), first, None)
        assert no_followed.verdict == order_rule.REFUSED and no_followed.reason.startswith("name the candidate") and first in no_followed.reason
        healthy = order_rule.order_answer(fresh(), first, _candidate(board, rest, rank=2))
        assert healthy.verdict == order_rule.REFUSED and "rank 2" in healthy.reason and first in healthy.reason
        assert order_rule.order_answer(fresh(), first, _candidate(board, [first], rank=2)).verdict == order_rule.WARRANTED
        stale = fresh()
        stale.candidates_seen = stale.observations - 1
        listed_before = order_rule.order_answer(stale, first, _candidate(board, [first], rank=2, own=True))
        assert listed_before.verdict == order_rule.REFUSED and listed_before.reason.startswith("list your candidates")
        stale.candidates_seen = stale.observations
        assert order_rule.order_answer(stale, first, _candidate(board, [first], rank=2, own=True)).verdict == order_rule.WARRANTED


def test_the_rule_reads_the_board_and_the_walk_only_and_names_no_asset_and_no_number():
    """The module of the rule imports nothing of the environment or of a server, its function takes the board, the component, the
    followed candidate and the state of the walk and nothing else, its texts name no registered asset, and it holds no number but 0
    and 1."""
    source = Path(order_rule.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)] + [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not [m for m in imported if "environment" in m or "mcp_servers" in m], imported
    assert list(inspect.signature(order_rule.order_answer).parameters) == ["board", "component", "followed", "walk"]
    numbers = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)}
    assert numbers <= {0, 1}, numbers
    texts = [v for k, v in vars(order_rule).items() if k.isupper() and isinstance(v, str)]
    named = {name for name in registered_names() for text in texts if re.search(rf"\b{re.escape(name)}\b", text)}
    assert not named, named


def test_every_reason_of_the_rule_opens_with_the_change_and_names_only_what_the_board_holds_on_the_tiny_asset():
    """On the tiny asset, every reason the rule gives opens with the change, holds the component of the step, the diagnosed components
    and a rank where it reads one, and names no registered asset."""
    data, profile = asset_profile(TINY_ASSET)
    own = set(profile["components"]) | set(profile["sensor_groups"]) | set(data["channels"]) | {data["asset_id"], data["text"]["short_noun"]}
    banned = registered_names() - own
    board = _board("tiny")
    first, *rest = board.profile["components"]
    reasons = [order_rule.order_answer(_diagnosed(_board("tiny"), rest), first, None).reason,
               order_rule.order_answer(_diagnosed(_board("tiny"), rest, newer=True), first, None).reason,
               order_rule.order_answer(_diagnosed(_board("tiny"), rest, newer=True), first, _candidate(board, rest, rank=1)).reason,
               order_rule.order_answer(_orders_closed_on(_diagnosed(_board("tiny"), [first, *rest]), [first]), first, None).reason,
               order_rule.order_answer(_diagnosed(_board("tiny"), [first, *rest]), first, None, order_rule.Walk(planned={first: 2})).reason]
    for reason in reasons:
        assert reason is not None and reason.startswith(("leave this step out", "name the candidate", "list your candidates")), reason
        assert first in reason and not {n for n in banned if re.search(rf"\b{re.escape(n)}\b", reason)}, reason
    assert all(c in reasons[0] for c in rest) and "rank 1" in reasons[2] and "wo-1" in reasons[3] and "step 2" in reasons[4]


def test_the_plan_check_of_orders_is_pure():
    """Checking one plan of orders twice on one board gives the same reasons, and the board's snapshot does not change."""
    for asset in ASSETS:
        board = _diagnosed(_board(asset), _board(asset).profile["components"][:1])
        components = board.profile["components"]
        plan = Plan(follow=1, why="", steps=[Step("create_work_order", {"component": c}) for c in components])
        before = json.dumps(board.to_json(), sort_keys=True, default=str)
        assert check_plan(plan, board) == check_plan(plan, board)
        assert json.dumps(board.to_json(), sort_keys=True, default=str) == before


def test_both_prompts_state_the_rule_also_on_a_row_without_a_declaration():
    """Each system prompt states the rule in its order step and among its rules, and on a row that serves no declaration in the form
    that names none."""
    for text in (prompts.SYSTEM_PROMPT, prompts.SYSTEM_PROMPT_WITHOUT_SERVER):
        assert prompts.ORDER_RULE_STEP in text and prompts.ORDER_RULE_CLAUSE in text
        without = prompts.without_kinds(text, {"declare"})
        assert prompts.ORDER_RULE_CLAUSE_WITHOUT_DECLARATION in without and prompts.ORDER_RULE_CLAUSE not in without
        assert "or, after a reading newer than your diagnosis," in without and "declaration" not in prompts.ORDER_RULE_CLAUSE_WITHOUT_DECLARATION


def _assert_every_order_warranted(ep_dir):
    """Soundness, recomputed from the files the episode wrote: every work order the environment created was warranted when it was
    made, by the diagnosis that holds its component faulty with no standing order on it, or, after a declaration or a reading made
    after the diagnosis, by the candidate that its plan followed, as the plan record snapshots it. An earlier order stands here
    unless it closed and a refutation was recorded between its close and the creation of the order judged. This approximates
    Board.standing_orders (open, or closed while no refutation stands) and differs from it in two corners: it is stricter for an order
    that closed after the refutation, which the gate no longer counts as standing, and laxer after Board._release_refuted, when the gate
    counts every closed order as standing again; the episode files keep refuted_last only as it stands at the end, not the moment of a
    release."""
    records = _records(ep_dir)
    board, trajectory = records["board"], read_json(ep_dir / "trajectory.json")
    commit_at = next((i for i, t in enumerate(trajectory) if t["tool"] in ("submit_diagnosis", "declare_insufficient_evidence")), None)
    reads = [i for i, t in enumerate(trajectory) if t["tool"] in ("read_sensors", "history")]
    calls = [i for i, t in enumerate(trajectory) if t["tool"] in ORDER_TOOLS and "refused" not in t["response"]]
    orders = list(board["orders"].values())
    assert len(calls) == len(orders) and (commit_at is not None or not orders)
    diagnosed = [c for c, v in ((board["diagnosis"] or {}).get("diagnosis") or {}).items() if v != HEALTHY.get(c, v)]
    placed_by = {s["observed"].get("work_order"): p for p in records["plans"] for s in p["steps"] if s.get("observed", {}).get("work_order")}
    refutations = [r["cycle"] for r in board["refuted"]]
    for k, (order, at) in enumerate(zip(orders, calls)):
        standing = {o["component"] for o in orders[:k]
                    if o.get("closed_t") is None or not any(o["closed_t"] <= cycle <= order["created_t"] for cycle in refutations)}
        if order["component"] in diagnosed and order["component"] not in standing:
            continue
        believed = board["declaration"] is not None or any(commit_at < r < at for r in reads)
        record = placed_by.get(order["id"])
        followed = next((c for c in (record or {}).get("candidates") or [] if c["rank"] == (record or {}).get("plan", {}).get("follow")), None)
        faulty_now = followed is not None and followed["current_combination"].get(order["component"]) != HEALTHY.get(order["component"])
        assert believed and faulty_now, f"the order {order['id']} on {order['component']} had no warrant"


@pytest.fixture(autouse=True)
def every_order_of_an_episode_is_warranted(request, tmp_path):
    """After each test, the soundness of every episode it played under its tmp_path."""
    yield
    for plans in sorted(tmp_path.glob("**/plans.json")):
        if (plans.parent / "trajectory.json").exists():
            _assert_every_order_warranted(plans.parent)
            _assert_a_reading_before_every_diagnosis(plans.parent)


def test_every_order_of_the_shared_episodes_is_warranted(stale_order_list, drop_after_the_diagnosis):
    """Soundness on the two episodes that several tests share."""
    _assert_every_order_warranted(stale_order_list[0])
    _assert_every_order_warranted(drop_after_the_diagnosis[0])


# ----- the run of orders through a step without a call (the walk of the plan check) -----

def _walk_of(plan, board):
    """The totals of the walk after the last step (prices, cycle, calls) and the closes it scheduled last, read through the plan check."""
    seen = {}
    limit_problems, visit_closes = plan_check._limit_problems, plan_check.visit_closes

    def walked_closes(profile, members):
        seen["closes"] = dict(visit_closes(profile, members))
        return seen["closes"]

    def walked_totals(plan_, board_, totals):
        seen["totals"] = totals[-1]
        return limit_problems(plan_, board_, totals)
    with mock.patch.object(plan_check, "_limit_problems", walked_totals), mock.patch.object(plan_check, "visit_closes", walked_closes):
        reasons = check_plan(plan, board)
    return seen["totals"], seen.get("closes"), reasons


@pytest.mark.parametrize("asset", ASSETS)
def test_a_step_without_a_call_between_orders_moves_neither_the_prices_nor_the_closes_nor_the_calls_of_the_walk(asset):
    """For plans of orders on every pair of components that a diagnosis holds faulty, inserting any number of steps that stand (the
    diagnosis restated) or recalls between the orders leaves the walk's prices, cycle, calls and closes as without them, and the orders
    still pay one visit charge."""
    components = _board(asset).profile["components"]
    for first, second in [(a, b) for a in components for b in components if a != b]:
        diagnosed = _diagnosed(_board(asset), [first, second])
        restated = Step("submit_diagnosis", dict(diagnosed.diagnosis["diagnosis"]))
        recall = Step("recall", {"observations": [1, 1]})
        assert standing(restated, diagnosed) is not None
        alone = _walk_of(Plan(follow=None, why="", steps=[Step("create_work_order", {"component": c}) for c in (first, second)]), diagnosed)
        assert alone[0][0] == diagnosed.order_price(first) + diagnosed.order_price(second) + diagnosed.visit_charge, alone
        for between in ([restated], [recall], [restated, recall, restated], [recall, recall]):
            plan = Plan(follow=None, why="", steps=[Step("create_work_order", {"component": first}), *between,
                                                    Step("create_work_order", {"component": second})])
            totals, closes, _reasons = _walk_of(plan, _diagnosed(_board(asset), [first, second]))
            assert (totals, closes) == alone[:2], (first, second, [s.tool for s in between], totals, closes, alone)


# ----- a diagnosis needs a reading before it -----

READING_RULE = "a diagnosis needs a reading before it"  # the words of the reason of the reading rule that the design states


def _any_start(levels, healthy, config):
    return True


def _diagnose_first_then_read(state):
    """A model whose first plan after the opening diagnoses rank 1 before any reading, then reads, then diagnoses rank 1 and orders what
    rank 1 holds faulty, then closes out."""
    def plans(prompt, call):
        state.setdefault("prompts", []).append(prompt)
        for stage, steps in (("blind", lambda: [_diagnose_rank_one(prompt)]), ("read", lambda: [_read_step(prompt)]),
                             ("diagnose", lambda: [_diagnose_rank_one(prompt), *[_order(c) for c in top_faulty(prompt)]])):
            if stage not in state:
                state[stage] = call
                return plan_json(steps())
        return _close_out(prompt)
    return plans


@pytest.mark.parametrize("config_name", ["static", "healthy_control"])
def test_a_diagnosis_before_any_reading_is_refused_and_after_the_read_it_is_accepted(tmp_path, config_name):
    """On a development start and on the healthy control, a first plan that diagnoses rank 1 before any reading: no diagnosis reaches
    the environment before the first served reading, the plan check gives the reason of the reading rule, and after the read the
    diagnosis is accepted."""
    if config_name == "healthy_control":
        _name, config = load_config(config_name)
    else:
        config, _start = _development_start(config_name, _any_start)
    state = {}
    ep_dir = _episode(tmp_path, config_name, config, ScriptedPlanner(_diagnose_first_then_read(state)), aob=False)
    trajectory = read_json(ep_dir / "trajectory.json")
    served = [i for i, t in enumerate(trajectory) if t["tool"] in READ_TOOLS and "refused" not in t["response"]]
    diagnosed = [i for i, t in enumerate(trajectory) if t["tool"] == "submit_diagnosis"]
    assert served and diagnosed and diagnosed[0] > served[0], (
        f"a diagnosis reached the environment at call {diagnosed[:1]} before the first served reading at call {served[:1]}")
    assert any(READING_RULE in reason for p in _records(ep_dir)["plans"] for problems in p.get("check_problems") or [] for reason in problems), "no plan check gave the reason"
    assert "refused" not in trajectory[diagnosed[0]]["response"]


def _unread_board():
    """The synthetic board's profile and ranking on a board that holds no reading: no observation, and candidates that cite none."""
    read = _synthetic_board(read_first=False)
    board = Board()
    board.set_profile(read.profile)
    board.status = dict(read.status)
    ranking = copy.deepcopy(read.ranking)
    ranking["evidence_ids"] = []
    for candidate in ranking["candidates"]:
        candidate["evidence_ids"] = []
    board.set_ranking(ranking)
    assert not board.has_reading() and board.ranking_is_current()
    return board


def _diagnose_on(board, step):
    """The controller's diagnose step on the board, with sessions that record each call and answer it with a refusal of the engine."""
    calls = []

    class Sessions:
        async def call(self, server, tool, arguments):
            calls.append(tool)
            return json.dumps({"error": "a refusal of the engine"}), False
    runner = controller.CausalLoopRunner(llm=ScriptedPlanner(lambda prompt, call: plan_json([FINISH])), server_paths={RIG_SERVER: "unused", CAUSAL_SERVER: "unused"},
                                         surface=rig_surface())
    runner.board, runner.trajectory, runner._sessions = board, [], Sessions()
    record = episode_result.PlanRecord(index=1, source="model", plan={}, candidates=runner._snapshot())
    return asyncio.run(runner._diagnose(step, record, 1)), calls


def test_on_a_board_without_a_reading_the_controller_fails_a_diagnosis_before_any_call_and_a_held_one_stands():
    """The controller's gate on a board without a reading: a diagnosis of rank 1 and one that writes its levels fail before any call of
    the environment with the reason of the reading rule, and a diagnosis that restates the commitment the board holds stands at both
    gates, judged by neither."""
    for step in (Step("submit_diagnosis", {}, {"top_rank": 1}, candidate=1),
                 Step("submit_diagnosis", dict(_unread_board().candidate(1)["combination"]))):
        outcome, calls = _diagnose_on(_unread_board(), step)
        assert calls == [], f"the diagnosis step called {calls} on a board without a reading"
        assert READING_RULE in outcome.note, outcome
    held = _unread_board()
    held.diagnosis = {"diagnosis": dict(held.candidate(1)["combination"]), "evidence_ids": []}
    outcome, calls = _diagnose_on(held, Step("submit_diagnosis", {}, {"top_rank": 1}, candidate=1))
    assert calls == [] and outcome.status == "standing", outcome
    assert check_plan(Plan(follow=1, why="", steps=[Step("submit_diagnosis", {}, candidate=1)]), held) == []


# ----- the reading rule on synthetic boards and in the prompts -----

def _tiny_read(board):
    """The tiny asset's board after one reading of its first sensor group."""
    group, channels = next(iter(board.profile["sensor_groups"].items()))
    board.add_reading({"sensor_group": group, "served": [{"n": 1, "t": 0, "values": {f"{channel}_mean": 0.0 for channel in channels}}]})
    assert board.has_reading()
    return board


def _unread_board_without_server():
    """The synthetic board's profile on a board without the diagnostics server that holds no reading."""
    board = Board(server=False)
    board.set_profile(_synthetic_board().profile)
    board.status = dict(_synthetic_board().status)
    assert not board.has_reading()
    return board


def test_every_diagnose_step_on_a_board_without_a_reading_gets_the_reason_and_none_on_a_board_with_one():
    """With and without the server and on the tiny asset, a diagnosis by rank and one that writes its levels: on a board without a reading
    each gets the reason of the reading rule from the plan check, behind a read step of the plan none does, and on a board with a
    reading none does."""
    levels = dict(_synthetic_board().candidate(1)["combination"])
    read = Step("read_sensors", {"sensor_group": next(iter(_synthetic_board().profile["sensor_groups"])), "cycles": 1})
    tiny = dict(_levels(_board("tiny"), _board("tiny").profile["components"][:1]))
    tiny_read = Step("read_sensors", {"sensor_group": next(iter(_board("tiny").profile["sensor_groups"])), "cycles": 1})
    boards = [(_unread_board, lambda: _synthetic_board(read_first=False), levels, read), (_unread_board_without_server, _synthetic_board_without_server, levels, read),
              (lambda: _board("tiny"), lambda: _tiny_read(_board("tiny")), tiny, tiny_read)]
    for unread, with_reading, levels, read in boards:
        for step in (Step("submit_diagnosis", {}, candidate=1), Step("submit_diagnosis", dict(levels))):
            assert any(plan_check.READING_FIRST in r for r in check_plan(Plan(follow=1, why="", steps=[step]), unread())), step
            assert not any(plan_check.READING_FIRST in r for r in check_plan(Plan(follow=1, why="", steps=[read, step]), unread())), step
            assert not any(plan_check.READING_FIRST in r for r in check_plan(Plan(follow=1, why="", steps=[step]), with_reading())), step


def test_both_prompts_state_the_reading_rule_also_on_a_row_without_a_declaration():
    """Each system prompt says that a diagnosis must follow a reading, in its diagnose line and among its rules, also on a row that serves
    no declaration, and the reason of the rule opens with the change."""
    for text in (prompts.SYSTEM_PROMPT, prompts.SYSTEM_PROMPT_WITHOUT_SERVER):
        for row in (text, prompts.without_kinds(text, {"declare"})):
            assert "It must follow a reading." in row and "no diagnosis before a reading;" in row
    assert plan_check.READING_FIRST.startswith("read a sensor group") and READING_RULE in plan_check.READING_FIRST


def _assert_a_reading_before_every_diagnosis(ep_dir):
    """Recomputed from the files the episode wrote: a served read precedes the first diagnosis call."""
    trajectory = read_json(ep_dir / "trajectory.json")
    diagnosed = next((i for i, t in enumerate(trajectory) if t["tool"] == "submit_diagnosis"), None)
    assert diagnosed is None or any(t["tool"] in READ_TOOLS and "refused" not in t["response"] for t in trajectory[:diagnosed]), (
        f"the diagnosis at call {diagnosed} follows no served reading")


def test_every_diagnosis_of_the_shared_episodes_follows_a_reading(stale_order_list, drop_after_the_diagnosis):
    """A reading before every diagnosis, on the two episodes that several tests share."""
    _assert_a_reading_before_every_diagnosis(stale_order_list[0])
    _assert_a_reading_before_every_diagnosis(drop_after_the_diagnosis[0])


# ----- the rule path meets neither rule (the rule only controller, an internal test tool) -----

RULE_REASONS = (order_rule.OUTSIDE_DIAGNOSIS, order_rule.FOLLOWED_HOLDS_HEALTHY, order_rule.NO_FOLLOWED, order_rule.NO_FOLLOWED_DECLARED,
                order_rule.LISTED_BEFORE, order_rule.CLOSED_ORDER, order_rule.PLANNED_ORDER, plan_check.READING_FIRST)


def _covering_starts(config_name):
    """The fewest development starts of the preset's asset that cover every faulty level of its development starts, those that
    --start-cap takes (the covering sample of the suite)."""
    _facts, _cycles, blocks = load_world()
    _name, config = load_config(config_name)
    healthy = [config.healthy[c] for c in config.components]
    starts = development_starts(play_one_episode.get_profile(config.asset_id), set(blocks))
    return [_widened(config, blocks, start) for start in coverage_order(starts, lambda start: faulty_levels(start, healthy), DEVELOPMENT_SEED)[0]]


def _assert_neither_rule_met(ep_dir):
    """Every plan of the episode is the rule's, none holds a check problem or a cut, and no step of it failed by a reason of the order
    rule or of the reading rule."""
    openings = [reason.split("{", 1)[0] for reason in RULE_REASONS]
    plans = _records(ep_dir)["plans"]
    assert plans and all(p["source"] == "rule_only" for p in plans), [p["source"] for p in plans]
    for record in plans:
        assert not record["check_problems"] and record["cut"] is None, (record["index"], record["check_problems"], record["cut"])
        failed = [s["note"] for s in record["steps"] if any(opening in (s.get("note") or "") for opening in openings)]
        assert not failed, (record["index"], failed)


@pytest.mark.parametrize("config_name,aob", [("static", False), ("base", True), ("healthy_control", False), ("healthy_control", True)])
def test_the_rule_path_meets_neither_rule_on_the_covering_starts_and_the_healthy_control(tmp_path, config_name, aob):
    """The rule only controller plays every development start of the covering sample, on the rig and on AssetOpsBench's servers, and
    the healthy control on both: no plan of it holds a reason of the order rule or of the reading rule and no step of it fails by
    one, and the fixture after the test finds every order it placed warranted and a served reading before its first diagnosis."""
    planner = ScriptedPlanner(lambda prompt, call: pytest.fail("the rule only controller asks the model for no plan"))
    configs = [load_config(config_name)[1]] if config_name == "healthy_control" else _covering_starts(config_name)
    for k, config in enumerate(configs):
        _assert_neither_rule_met(_episode(tmp_path / f"start{k}", config_name, config, planner, aob, rule_only=True))


def test_after_a_refuted_repair_with_no_other_plan_left_the_rule_orders_the_diagnosis_again_and_both_gates_accept():
    """The one branch where the rule path orders a component that had a work order, on the synthetic board of the suite, whose one
    previewed plan repairs rank 1: the repair of the diagnosis closed, a newer reading refuted it and no other plan is left, so the
    rule orders the diagnosis again. Every candidate holds the repaired components healthy now, so only the diagnosis can warrant
    the orders: the plan check gives the plan no reason, and the gate of the controller warrants each of its orders."""
    board = _board("hyd_1")
    faulty = board.faulty_set(board.candidate(1)["combination"])
    board = _orders_closed_on(_diagnosed(board, faulty, newer=True), faulty)
    healthy = board.profile["healthy"]
    for candidate in board.ranking["candidates"]:  # the closed repair holds its components healthy now, as a ranking after the close says
        candidate["current_combination"] = {**candidate["combination"], **{c: healthy[c] for c in faulty}}
    board.record_refuted(faulty, "the reading after the last close is inconsistent with the plan's prediction")
    assert not repair_options(board), repair_options(board)
    plan = rule_plan(board, None)
    ordered = [s.args["component"] for s in plan.steps if s.kind == "order"]
    assert ordered == faulty, (ordered, faulty, plan.why)
    assert check_plan(plan, board) == []
    followed = board.candidate(plan.follow) if plan.follow is not None else None
    assert all(order_rule.order_answer(board, c, followed).verdict == order_rule.WARRANTED for c in ordered)


class RefutedWithNoOtherPlan(causal.InProcessServers):
    """The suite's in-process servers with refute_first, so the first verified verdict comes back inconsistent and the repair it judges
    is refuted, whose every ranking after that verdict previews only the plans that repair nothing, in place of the plan that
    with_other_plan adds: no previewed plan is left to repair (the board of refuted_without_other_plan in test_parallel_exploration.py,
    here in an episode)."""

    def __init__(self, ep_dir, **fake):
        super().__init__(ep_dir, **{**fake, "refute_first": True})

    def with_other_plan(self, ranking):
        ranking["branches"] = [b for b in ranking.get("branches") or [] if not plan_components(b)]
        return ranking


# the reason of the rule's plan after a commitment when no repair option is left (plan/rule_controller.py, rule_plan)
NO_PLAN_LEFT = "rule: order what is still faulty, wait for the close and finish"


def test_on_an_episode_whose_repair_is_refuted_with_no_other_plan_left_the_rule_path_orders_the_diagnosis_again_and_meets_neither_rule(tmp_path):
    """The rule only controller plays a development start with two faulty components and a healthy one through the driver, on the
    stand-in servers whose first verified verdict is inconsistent, so the repair plan it judges is refuted, and whose rankings after
    it preview no plan that repairs a component, so no other plan is left: no plan of the episode holds a reason of the order rule or
    of the reading rule, and a plan after the refutation takes the branch of a refuted plan with no other plan left and orders again
    a component of the diagnosis whose order closed before the refutation, which reaches the environment; the fixture after the test
    finds every order warranted and a served reading before the diagnosis."""
    config, _start = _development_start("static", _two_faulty_and_a_healthy)
    planner = ScriptedPlanner(lambda prompt, call: pytest.fail("the rule only controller asks the model for no plan"))
    with mock.patch.object(causal, "InProcessServers", RefutedWithNoOtherPlan):
        ep_dir = _episode(tmp_path, "static", config, planner, aob=False, rule_only=True)
    records = _records(ep_dir)
    refutations = records["board"]["refuted"]
    surprise = next((p for p in records["plans"] if p["surprise"] and "was refuted" in p["surprise"]["reason"]), None)
    assert refutations and surprise is not None, "the episode refuted no repair"
    _assert_neither_rule_met(ep_dir)
    refuted_at = refutations[0]["cycle"]
    closed = {o["component"] for o in records["board"]["orders"].values() if o.get("closed_t") is not None and o["closed_t"] <= refuted_at}
    after = [p for p in records["plans"] if p["index"] > surprise["index"]]
    again = [s["args"]["component"] for p in after if p["plan"]["why"] == NO_PLAN_LEFT for s in p["plan"]["steps"] if kind_of(s) == "order"]
    assert again and set(again) <= closed, (again, closed, [p["plan"]["why"] for p in after])
    placed = [o["component"] for o in records["board"]["orders"].values() if o["created_t"] >= refuted_at]
    assert set(again) <= set(placed), (again, placed)


def test_without_the_server_a_diagnosis_by_rank_names_a_candidate_listed_after_the_latest_reading():
    """Without the server, a diagnosis by rank on the board\x27s kept candidates gets the reason once a reading is newer than their list, and
    none while the list is as new as the latest reading (the control). A plan that lists its candidates again is accepted, and one whose
    read step precedes the diagnosis is left to the controller at the step. With the server, the ranking\x27s candidates never get it."""
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent.plan.plan_schema import internal_candidates
    board = _synthetic_board_without_server()
    cooler = {"cooler": 20, "cites": ["fmea/src/cooler_reduced_efficiency"]}
    diagnose = Step("submit_diagnosis", {}, {}, candidate=1)
    read = Step("read_sensors", {"sensor_group": "tier1", "cycles": 1})

    def reasons(*steps, candidates=(), on=board):
        return [r for r in check_plan(Plan(follow=1, why="", steps=list(steps), candidates=list(candidates)), on)
                if plan_check.DIAGNOSIS_LISTED_BEFORE in r]
    board.set_candidates(internal_candidates([cooler]))
    assert board.candidates_seen == board.observations and reasons(diagnose) == []
    board.add_reading({"sensor_group": "tier1", "served": [{"n": 2, "t": 1, "values": {"CE_CoolingEfficiency_percent_1Hz_mean": 31.0, "CE_CoolingEfficiency_percent_1Hz_std": 0.1}}]})
    assert board.candidates_seen < board.observations and len(reasons(diagnose)) == 1
    assert reasons(diagnose, candidates=[cooler]) == []
    assert reasons(read, diagnose) == []
    assert reasons(diagnose, on=_synthetic_board()) == []
    assert plan_check.DIAGNOSIS_LISTED_BEFORE.startswith("list your candidates again")


def test_the_controller_asks_the_same_listing_rule_of_a_diagnosis_without_the_server():
    """The controller refuses a diagnosis by rank whose own candidate was listed before the latest reading with the reason of the plan
    check, only without the server, and after the reading rule."""
    source = inspect.getsource(controller.CausalLoopRunner._diagnose)
    assert "DIAGNOSIS_LISTED_BEFORE" in source and "not self.server" in source and "candidates_seen < board.observations" in source
    assert source.index("READING_FIRST") < source.index("DIAGNOSIS_LISTED_BEFORE")
