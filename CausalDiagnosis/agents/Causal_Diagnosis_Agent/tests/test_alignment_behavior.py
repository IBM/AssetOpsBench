"""The behavior of the agent in the form of the frozen interfaces, each with its control: the first plan's mode by the rule of
change 5, the change summary as a tool of the plan that no wait asks for (change 2), the warrant of a
work order written by the controller (change 9) and the prediction of a whole repair plan as the warrant of an order only beside the
rest of its plan, a diagnosis that writes the levels itself, a recall without a series, the failure modes of one component per call
on the rows of AssetOpsBench's servers (change 3), and the expectation of a wait as the declared events that should not arrive
during it."""
import asyncio
import json
from unittest import mock

import pytest

from CausalDiagnosis.agents.Causal_Diagnosis_Agent.plan import Step, check_plan, readers, reply_parser
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.plan.plan_schema import HANDLER_OF_TOOL, OWN_STEPS, SURFACE_KINDS
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.situation_board import branch_prediction_id
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tests.conftest import rig_surface
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tests.test_causal_diagnosis_agent import (
    ADVISED, CAUSAL_SERVER, ESTIMATE, RIG_SERVER, VERIFYING_READ, ScriptedPlanner, _aob_run, _modes_board, _play, _play_without_server,
    _synthetic_board, _tools, act_now, act_now_on_assetopsbench, act_now_steps, advised_read, bands_plans, controller, episode_result,
    mode_from_the_records, plan_json, reads_then_acts)
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tests.test_standing_steps import PLANS_KEYS
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.tests import fixture_declarations as fx
from CausalDiagnosis.datasets.hyd_1.hyd_1_tables import COMPONENTS, HEALTHY
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP import episode_state as episode
from CausalDiagnosis.utils.json_files import read_json


def _dir(tmp_path, name):
    folder = tmp_path / name
    folder.mkdir()
    return folder


def test_the_mode_of_the_first_plan_follows_the_rule_of_the_first_step_past_the_opening(tmp_path):
    _ep, test_first, _b = _play(_dir(tmp_path, "reads"), ScriptedPlanner(reads_then_acts), {})
    assert test_first["first_plan_mode"] == "test_first"
    # control: a first decision that diagnoses first records the tool of that step, not test_first
    _ep, acting, _b = _play(_dir(tmp_path, "acts"), ScriptedPlanner(lambda prompt, call: plan_json(act_now_steps(prompt))), {})
    assert acting["first_plan_mode"] == "submit_diagnosis"


def _reads_first(acting):
    """A planner whose first decision reads the verifying group for one cycle and whose later plans are those of acting."""
    return lambda prompt, call: plan_json([dict(VERIFYING_READ)]) if call == 1 else acting(prompt, call)


def _past_the_advice(acting):
    """acting on a board whose advised reads it does not see, so that its first decision diagnoses."""
    return lambda prompt, call: acting(ADVISED.sub("", prompt), call)


def _before_any_reading(plans):
    """The bands planner that does not see that nothing was read yet, so that its first decision diagnoses."""
    return lambda prompt, call, truth: plans(prompt.replace("No reading yet.", ""), call, truth)


def _without_the_server(folder, row_name, plans):
    """One episode without the diagnostics server: on the rig's action server in process, or on AssetOpsBench's servers of the
    row, where the hidden start comes from the recorded engine."""
    if row_name == "rig":
        return _play_without_server(folder, plans)[:2]
    from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.recorded_history_env import RecordedRigEnv

    def truth():
        state = episode.load_state(folder / "seed000003" / "episode.json")
        return dict(zip(COMPONENTS, episode.replay({**state, "actions": [], "think_cycles": []}, env_class=RecordedRigEnv).hidden))
    return _aob_run(folder, row_name, ScriptedPlanner(lambda prompt, call: plans(prompt, call, truth)), {}, seed=3, server=False)[:2]


def _with_the_server(folder, row_name, acting):
    if row_name == "rig":
        return _play(folder, ScriptedPlanner(acting), {})[:2]
    return _aob_run(folder, row_name, ScriptedPlanner(acting), {})[:2]


# the row, whether the diagnostics server is registered, and the planners of a first decision that reads and of one that diagnoses
DRIVER_CASES = {
    "rig-server": ("rig", True, _reads_first(act_now), _past_the_advice(act_now)),
    "rig-no-server": ("rig", False, bands_plans(), _before_any_reading(bands_plans())),
    "aob-base-server": ("base", True, _reads_first(act_now_on_assetopsbench), _past_the_advice(act_now_on_assetopsbench)),
    "aob-real-time-server": ("real_time", True, _reads_first(act_now_on_assetopsbench), _past_the_advice(act_now_on_assetopsbench)),
    "aob-real-time-no-server": ("real_time", False, bands_plans(wait=0), _before_any_reading(bands_plans(wait=0))),
}


@pytest.mark.parametrize("case", list(DRIVER_CASES))
def test_through_the_driver_the_records_name_tools_and_first_plan_mode_follows_from_them_and_the_table(tmp_path, case):
    """Design test 6 through the driver, on the rig and on AssetOpsBench's rows, with and without the diagnostics server:
    plans.json holds its keys and every step of every plan, each step record names a tool of the episode's table, and
    first_plan_mode, recomputed from plans.json and the tool table, equals the recorded value. On the rows whose opening reads the
    time or the extent of the record, a step of that kind comes before the first decision, and the rule skips it as a read of the
    opening (control: a rule that skips only the reads of the facts and of knowledge would record that step's tool). Control: a
    first decision that diagnoses records submit_diagnosis and not test_first."""
    row_name, server, reads, diagnoses = DRIVER_CASES[case]
    tables = []
    built = controller.CausalLoopRunner._table

    def kept(runner, listing):  # the table the controller plans on, built once the sessions list their tools
        built(runner, listing)
        tables.append(runner.table)

    for name, planner, expected in (("reads", reads, "test_first"), ("diagnoses", diagnoses, "submit_diagnosis")):
        folder = _dir(tmp_path, name)
        tables.clear()
        with mock.patch.object(controller.CausalLoopRunner, "_table", kept):
            ep_dir, row = (_with_the_server if server else _without_the_server)(folder, row_name, planner)
        table, plans = tables[-1], read_json(ep_dir / "plans.json")
        assert row["error"] == "" and set(plans) == PLANS_KEYS and plans["server"] is server, (row["error"], set(plans) ^ PLANS_KEYS)
        steps = [s for p in plans["plans"] for s in p["plan"]["steps"]]
        assert steps and all(set(s) - {"candidate"} == {"tool", "args", "expect", "evidence"} for s in steps)
        records = [s for p in plans["plans"] for s in p["steps"]]
        assert records and all("kind" not in s and (s["tool"] in table.tools or s["tool"] in OWN_STEPS) for s in records)
        assert plans["mode_of_first_plan"] == row["first_plan_mode"] == mode_from_the_records(plans, table) == expected, case
        surface_reads = [n for n in table.tools if HANDLER_OF_TOOL.get(n) in SURFACE_KINDS]
        assert bool(surface_reads) is (row_name != "rig"), surface_reads
        if surface_reads:  # the premise: the opening reads the time or the extent before the first decision
            facts_and_knowledge = {HANDLER_OF_TOOL.get(n) for n, r in table.tools.items() if r.facts or r.role == "knowledge"}
            assert mode_from_the_records(plans, table, facts_and_knowledge) in surface_reads


def test_a_wait_asks_no_change_summary_and_a_planned_summary_step_calls_it(tmp_path):
    ep_dir, _row, _b = _play(_dir(tmp_path, "waits"), ScriptedPlanner(act_now), {})
    rig = _tools(ep_dir, RIG_SERVER)
    assert "wait_for_notification" in rig and "summarize_changes_since" not in rig
    notifications = read_json(ep_dir / "plans.json")["board"]["notifications"]
    assert [n["event"] for n in notifications].count("work_order_closed") == rig.count("create_work_order")

    def summary_after_wait(prompt, call):
        reply = act_now(prompt, call)
        steps = json.loads(reply)["steps"]
        if any(s["tool"] == "wait_for_notification" for s in steps):
            at = next(i for i, s in enumerate(steps) if s["tool"] == "wait_for_notification") + 1
            steps.insert(at, {"tool": "summarize_changes_since", "args": {"cycle": 0}})
        return plan_json(steps)

    # control: the plan names the summary after its wait, and the controller makes exactly that call
    ep_dir, _row, _b = _play(_dir(tmp_path, "planned"), ScriptedPlanner(summary_after_wait), {})
    assert _tools(ep_dir, RIG_SERVER).count("summarize_changes_since") >= 1
    stepped = [s for p in read_json(ep_dir / "plans.json")["plans"] for s in p["steps"] if s["tool"] == "summarize_changes_since"]
    assert stepped and all(s["status"] == "done" for s in stepped)


def test_the_controller_writes_the_warrant_of_the_followed_branch_and_asks_an_estimate_without_one(tmp_path):
    ep_dir, _row, _b = _play(_dir(tmp_path, "followed"), ScriptedPlanner(act_now), {})
    trajectory = read_json(ep_dir / "trajectory.json")
    cited = {t["tool_args"]["prediction_id"] for t in trajectory if t["tool"] == "create_work_order"}
    assert cited and all(c.startswith("pred/b") for c in cited) and "estimate_intervention_effect" not in _tools(ep_dir, CAUSAL_SERVER)

    def follow_none(prompt, call):
        reply = act_now(prompt, call)
        return json.dumps({**json.loads(reply), "follow": None})

    # control: a plan that follows no candidate leaves no branch to take the warrant from, so the controller asks an estimate first
    ep_dir, _row, _b = _play(_dir(tmp_path, "unfollowed"), ScriptedPlanner(follow_none), {})
    assert "estimate_intervention_effect" in _tools(ep_dir, CAUSAL_SERVER)


def test_the_prediction_of_a_repair_plan_is_the_warrant_of_an_order_only_beside_the_rest_of_the_plan():
    """A reading verifies the prediction of a repair plan that replaces several components only after all of its orders have closed,
    so it is the warrant of an order only when the orders of the plan, with those that already cite it, name every component of the
    repair plan; an order on part of it, or on a component outside it, gets an estimate of its own."""
    board = _synthetic_board(read_first=False)
    board.set_ranking({**board.ranking, "branches": [{"rank": 1, "faulty_set": ["pump", "valve"], "repair_plan": {
        "steps": [{"component": "pump", "prediction_id": "pred/b2"}, {"component": "valve", "prediction_id": "pred/b3"}], "plan_prediction_id": "pred/b4"},
        "predicted_outcome": {"recovery_if_acted": 0.7}}]})
    runner = controller.CausalLoopRunner(llm=None, server_paths={RIG_SERVER: "unused", CAUSAL_SERVER: "unused"}, surface=rig_surface())
    runner.board = board

    def warrant(*components, follow=1):
        steps = [{"tool": "create_work_order", "args": {"component": c}} for c in components]
        record = episode_result.PlanRecord(index=1, source="model", plan={"follow": follow, "steps": steps}, candidates=[])
        return runner._warrant(record, components[0])
    assert warrant("pump", "valve") == "pred/b4"
    assert warrant("pump") == ESTIMATE and warrant("cooler") == ESTIMATE and warrant("pump", "valve", follow=None) == ESTIMATE
    # control: the branch alone names the plan's prediction for the lone pump order, which no reading could verify, and once the
    # valve's order cites that prediction an order on the pump completes the plan and takes it
    assert branch_prediction_id(board.branch(1), "pump") == "pred/b4"
    board.add_order({"work_order": {"id": "wo-1", "component": "valve", "created_t": 1, "expected_close_t": 6, "status": "open"}}, "pred/b4")
    assert warrant("pump") == "pred/b4"


def test_a_diagnosis_that_writes_the_levels_submits_them_with_the_others_healthy(tmp_path):
    def levels_written(level):
        def plans(prompt, call):
            reply = advised_read(prompt)
            if reply:
                return reply
            steps = act_now_steps(prompt)
            diagnosis = next(s for s in steps if s["tool"] == "submit_diagnosis")
            diagnosis["args"] = {"pump": level}
            return plan_json([diagnosis, {"tool": "finish"}])
        return ScriptedPlanner(plans)

    ep_dir, _row, _b = _play(_dir(tmp_path, "listed"), levels_written(1), {})
    submitted = next(t for t in read_json(ep_dir / "trajectory.json") if t["tool"] == "submit_diagnosis")["tool_args"]
    assert submitted["pump"] == 1 and all(submitted[c] == HEALTHY[c] for c in HEALTHY if c != "pump")
    # control: a level that the profile does not list is refused, so no diagnosis stands
    ep_dir, _row, _b = _play(_dir(tmp_path, "unlisted"), levels_written(99), {})
    assert read_json(ep_dir / "plans.json")["board"]["diagnosis"] is None


def test_a_recall_without_a_series_reads_and_one_with_a_series_keeps_it():
    table = fx.rig_declaration().table(fx.listing("rig"))
    forms = readers.expectation_forms(table, ())
    read = lambda args: reply_parser.parse_usable_plan(json.dumps({"steps": [{"tool": "recall", "args": args}]}), table, forms, None)
    assert read({"observations": [1, 3]}).plan.steps[0].args == {"observations": [1, 3]}
    # control: a named series stays on the step
    assert read({"observations": [1, 3], "series": "tier1"}).plan.steps[0].args == {"observations": [1, 3], "series": "tier1"}


def _collapsed_board():
    """The synthetic board after three more readings of tier3 and the compaction that the ranking allows."""
    board = _synthetic_board(read_first=False, second=True)
    for n in range(2, 5):
        board.add_reading({"sensor_group": "tier3", "served": [{"n": n, "t": n - 1, "values": {"FS1_VolumeFlow_l_per_min_10Hz_mean": 30.0 + n}}]})
    board.status["time"] = 4
    board.set_ranking(board.ranking)
    board.compact()
    return board


def test_a_recall_without_a_series_brings_back_the_collapsed_rows_of_every_series_and_one_with_a_series_those_of_its_own():
    """Design test 8 through the reader, the plan check and the controller: a recall without a series passes the check and brings
    back the collapsed rows of its span of every series, with no tool call. Controls: the same span with a series brings back the
    rows of that series alone, and a recall without a series over a span with no collapsed row is refused."""
    table = fx.rig_declaration().table(fx.listing("rig"))
    forms = readers.expectation_forms(table, ())

    def recall(args):
        board = _collapsed_board()
        plan = reply_parser.parse_usable_plan(json.dumps({"steps": [{"tool": "recall", "args": args}]}), table, forms, None).plan
        runner = controller.CausalLoopRunner(llm=None, server_paths={CAUSAL_SERVER: "unused"}, surface=rig_surface())
        runner.board, runner.trajectory = board, []
        problems = [p for p in check_plan(plan, board) if "(recall)" in p]
        outcome = asyncio.run(runner._recall(plan.steps[0], None, 1))
        return problems, outcome, sorted(r["evidence_id"] for r in board.recalled), runner.trajectory

    collapsed = _collapsed_board().collapsed_rows
    first, last = min(r["n"] for r in collapsed), max(r["n"] for r in collapsed)
    rows_of = lambda series: sorted(r["evidence_id"] for r in collapsed if r["sensor_group"] in series and first <= r["n"] <= last)
    series = sorted({r["sensor_group"] for r in collapsed})
    assert len(series) >= 2, series  # the premise: the span holds collapsed rows of more than one series
    problems, outcome, recalled, calls = recall({"observations": [first, last]})
    assert problems == [] and outcome.status == "done" and calls == []
    assert recalled == rows_of(series) and outcome.observed == {"rows": len(recalled)}
    for named in series:  # control: a named series brings back its own rows alone, fewer than every series' rows
        problems, outcome, recalled, _calls = recall({"observations": [first, last], "series": named})
        assert problems == [] and recalled == rows_of([named]) and 0 < len(recalled) < len(rows_of(series)), named
    # control: no series has a collapsed row past the span, so a recall without a series there is refused and brings nothing back
    problems, outcome, recalled, _calls = recall({"observations": [last + 1, last + 1]})
    assert len(problems) == 1 and "of any name" in problems[0] and "nothing would come back" in problems[0]
    assert outcome.status != "done" and recalled == []


def test_on_the_rows_of_assetopsbench_a_failure_modes_step_names_one_component():
    table = fx.aob_declaration("base").table(fx.listing("aob_base"))
    forms = readers.expectation_forms(table, ())
    read = lambda args: reply_parser.parse_usable_plan(json.dumps({"steps": [{"tool": "get_failure_modes", "args": args}]}), table, forms, None)
    assert read({"component": ""}).unusable.step == 1 and read({}).unusable.step == 1
    assert read({"component": "pump"}).plan.steps[0].args == {"component": "pump"}
    # control: on the rig's own server the row states each, so an empty component stands for every component
    rig = fx.rig_declaration().table(fx.listing("rig"))
    empty = reply_parser.parse_usable_plan(json.dumps({"steps": [{"tool": "get_failure_modes", "args": {"component": ""}}]}), rig,
                                           readers.expectation_forms(rig, ()), None)
    assert empty.unusable is None and empty.plan.steps[0].args == {"component": ""}


@pytest.mark.parametrize("expected, surprise", [(["alarm"], True), (["failure"], False)], ids=["alarm", "control"])
def test_an_alarm_during_a_wait_is_a_surprise_where_the_wait_expects_no_alarm(expected, surprise):
    """The expectation of a wait is the list of the declared events that should not arrive during it: an alarm on a channel that
    was never outside its normal range, arriving during a wait whose list names the alarm, stops the plan as a surprise. The
    control: the same alarm during a wait whose list names another declared event alone leaves the wait done."""
    board = _modes_board(False)
    loop_runner = controller.CausalLoopRunner(llm=ScriptedPlanner(act_now), server_paths={RIG_SERVER: "unused"}, surface=rig_surface())
    loop_runner.board = board

    async def act(kind, **fields):  # the rig's wait: the clock runs to the timeout, and the answer carries the alarm
        board.status["time"] = board.time + fields["timeout"]
        board.add_notifications([{"event": "alarm", "channel": "PS1_Pressure_bar_100Hz", "t": board.time}])
        return {}

    async def verify_ready():
        return [], []
    loop_runner._act, loop_runner._verify_ready = act, verify_ready
    record = asyncio.run(loop_runner._wait(Step("wait_for_notification", {"timeout": 1}, {"no_event": expected}, []), None, 1))
    assert record.observed["new_alarms"] == ["PS1_Pressure_bar_100Hz"] and (record.status == "surprise") is surprise, record
