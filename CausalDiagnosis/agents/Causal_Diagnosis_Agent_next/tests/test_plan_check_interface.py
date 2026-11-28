"""The frozen plan check beyond its signatures (CausalDiagnosis/docs/general-agent-plan.md, section The check): the eight
fields of WalkState with their defaults, the result types CheckedStep and CheckResult, and step_problems and check_plan over
inspect_plan, on a monkeypatched inspect_plan and on the check itself on every fixture declaration."""
import dataclasses

import pytest

from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.agent_options import Options
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan import plan_check
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.plan_check import CheckedStep, CheckResult, WalkState
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.plan_schema import Plan, Step
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.tests.fakes import Ledger
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.tests import fixture_declarations as fixtures
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.working_memory.board import Board

ADDED = {"ledger": None, "modules": (), "forms": {}, "candidates": [], "commitment": None, "observed": False, "preview": None,
         "cost": None}


def _plan(table):
    tool = next(iter(table.tools))
    return Plan(None, "one step", [Step(tool, {}, {}, [])], [], "")


def test_a_walk_state_built_from_its_five_fields_holds_the_eight_defaults():
    """A caller that names the five fields table, board, walk, earlier and plan builds the state, and each of the other eight
    fields takes its default, the containers new for each state; the state is frozen."""
    state, other = WalkState("table", "board", "walk", (), "plan"), WalkState("table", "board", "walk", (), "plan")
    assert (state.table, state.board, state.walk, state.earlier, state.plan) == ("table", "board", "walk", (), "plan")
    assert {name: getattr(state, name) for name in ADDED} == ADDED
    assert state.forms is not other.forms and state.candidates is not other.candidates
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.cost = "changed"


def _checked_plans(table):
    """Plans that give the check of a table both kinds of reason: none at all, a step that names no tool, a rank above the
    candidates shown, which is a reason of the plan as a whole, and a step of the table on a ledger with no step left."""
    tool = next(iter(table.tools))
    return [(Plan(None, "", [], [], ""), {}), (Plan(None, "unknown", [Step("no_such_tool", {}, {}, [])], [], ""), {}),
            (Plan(1, "follow", [Step(tool, {}, {}, [])], [], ""), {}), (_plan(table), {"steps_left": 0})]


@pytest.mark.parametrize("name", sorted(fixtures.declarations()))
def test_step_problems_and_check_plan_give_exactly_the_reasons_of_inspect_plan_on_every_fixture_declaration(name):
    """On the table of every fixture declaration step_problems gives exactly the reasons of inspect_plan, each with its step
    number or None, and check_plan their texts, a step reason opened by "step k (t): ". The plans give reasons of the plan as a
    whole and step reasons, so the control holds: a wrapper that drops the reasons of the plan as a whole differs."""
    declaration, listing = fixtures.declarations()[name]
    table = declaration.table(listing)
    kinds, dropped = set(), []
    for plan, limits in _checked_plans(table):
        ledger = Ledger(**limits)
        board = Board(table, ledger, "Inspect.", Options())
        problems = plan_check.inspect_plan(plan, board, ledger, table, ()).problems
        assert plan_check.step_problems(plan, board, ledger, table, ()) == problems
        assert plan_check.check_plan(plan, board, ledger, table, ()) == [reason for _index, reason in problems]
        assert all(reason.startswith(f"step {index} ({plan.steps[index - 1].tool}): ") for index, reason in problems
                   if index is not None)
        kinds.update(index is None for index, _reason in problems)
        dropped.append([(index, reason) for index, reason in problems if index is not None] != problems)
    assert kinds == {True, False} and any(dropped)


def test_step_problems_and_check_plan_read_the_reasons_of_inspect_plan(monkeypatch):
    """step_problems hands on the reasons of inspect_plan as they are and check_plan their texts, and both pass their five
    arguments to inspect_plan unchanged."""
    seen = []
    result = CheckResult(steps=[CheckedStep(1, "first")],
                         problems=[(None, "the plan needs a finish"), (2, "step 2 (read): no such series")])

    def inspect(*arguments):
        seen.append(arguments)
        return result
    monkeypatch.setattr(plan_check, "inspect_plan", inspect)
    arguments = ("plan", "board", "ledger", "table", ("module",))
    assert plan_check.step_problems(*arguments) == [(None, "the plan needs a finish"), (2, "step 2 (read): no such series")]
    assert plan_check.check_plan(*arguments) == ["the plan needs a finish", "step 2 (read): no such series"]
    assert seen == [arguments, arguments]


def test_the_accepted_prefix_is_the_checked_steps_without_reasons_and_none_after_a_plan_reason():
    first, second, third = CheckedStep(1, "a"), CheckedStep(2, "b"), CheckedStep(3, "c", problems=("no such series",))
    assert CheckResult([first, second, third], [(3, "step 3 (c): no such series")]).executable() == [first, second]
    assert CheckResult([first], [(None, "the plan needs a finish")]).executable() == []
    assert CheckResult().executable() == [] and CheckResult().steps is not CheckResult().steps
