"""The check of a plan (CausalDiagnosis/docs/general-agent-plan.md, section The check): the walk of the plan on a copy of the
ledger, which reads the table with its row keys, the rule cards in force through the plan_rule of their kinds, the limits in the
status of the ledger and the schema of every tool. inspect_plan gives the checked steps and the reasons, which step_problems and
check_plan read."""
import copy
from dataclasses import dataclass, field, replace

from . import rules
from .expectations import expectation_forms
from .plan_schema import PlanError, Step
from .preparation import candidates_of, expand_step, prepare_step
from .readers import copy_json


@dataclass(frozen=True)
class WalkState:
    """What a rule reads at a step: the table, the board, the copy of the ledger as the steps before this one left it (a Walk),
    those steps as a tuple, and the plan; then what the check works out once for every rule: the ledger of the episode, the
    modules, the expectation forms, the candidates, the commitment that holds, whether an observation was made, and the preview
    and the StepCost of the step on a copy of the walk."""

    table: object
    board: object
    walk: object
    earlier: tuple
    plan: object
    ledger: object = None
    modules: tuple = ()
    forms: dict = field(default_factory=dict)
    candidates: list = field(default_factory=list)
    commitment: dict | None = None
    observed: bool = False
    preview: object = None
    cost: object = None


@dataclass
class CheckedStep:
    """One step as the check left it: its number in the plan, the step with its omitted values written, its standing clause or
    None, its StepCost or None, the notes of its preparation and its reasons."""

    index: int
    step: object
    stood: object = None
    cost: object = None
    notes: tuple = ()
    problems: tuple = ()


@dataclass
class CheckResult:
    """The checked steps in their order and the reasons of the check, each (step number or None, reason), a step reason opened
    by "step k (t): "."""

    steps: list = field(default_factory=list)
    problems: list = field(default_factory=list)

    def executable(self):
        """The accepted prefix, the checked steps without reasons; none after a reason of the plan as a whole."""
        if any(index is None for index, _reason in self.problems):
            return []
        return [entry for entry in self.steps if not entry.problems]


def walk_state(plan, board, ledger, table, modules):
    """The WalkState at the first step of a plan, the same for the check of a plan and for the check of one call before it is
    made."""
    modules = tuple(modules)
    candidates = candidates_of(plan, board, modules)
    commitment = copy_json(board.commitment)
    if commitment:
        held, _notes = prepare_step(Step(commitment["tool"], commitment["args"], {}, []), table, board.facts, candidates)
        commitment = {"tool": held.tool, "args": held.args}
    observed = bool(board.observations) or bool(getattr(board, "collapsed_rows", ()))
    return WalkState(table, board, ledger.walk(), (), plan, ledger, modules, expectation_forms(table, modules), candidates,
                     commitment, observed)


def _previewed(state, step):
    """The state of a step with its preview and StepCost on a copy of the walk, computed once, after the rules that a preview
    needs; an own step has no row and so no preview."""
    row = state.table.tools.get(step.tool)
    if row is None:
        return state
    preview = copy.deepcopy(state.walk)
    return replace(state, preview=preview, cost=preview.step(row, step.args))


def _opened(index, plan, reason):
    return f"step {index} ({plan.steps[index - 1].tool}): {reason}"


def inspect_plan(plan, board, ledger, table, modules):
    """The CheckResult of a plan: its steps checked in order on the walk of a copy of the ledger, up to the first step with a
    reason. It calls no tool and changes nothing it reads, so the plan, the board and the ledger stay as they were."""
    state = walk_state(plan, board, ledger, table, modules)
    result = CheckResult()
    if not plan.steps:
        result.problems.append((None, "the plan needs at least one step"))
        return result
    for rule in (rules.candidate_rank, rules.candidate_values):
        result.problems.extend((None, reason) for reason in rule(None, None, state))
    if result.problems:
        return result
    earlier = []
    for index, original in enumerate(plan.steps, 1):
        try:
            prepared, notes = prepare_step(original, table, board.facts, state.candidates)
            expanded = expand_step(prepared, table, board.facts)
        except PlanError as error:
            result.problems.append((index, _opened(index, plan, str(error))))
            result.steps.append(CheckedStep(index, original, problems=(str(error),)))
            return result
        for step in expanded:
            state = replace(state, earlier=tuple(earlier), preview=None, cost=None)
            reasons = []
            for rule in (rules.known_tool, rules.arguments, rules.expectation, rules.candidate_rank):
                reasons.extend(rule(step, index, state))
            if not reasons:
                state = _previewed(state, step)
            stood = None if reasons else rules.standing(step, index, state)
            if not reasons and stood is None:
                for rule in (rules.facts_first, rules.order, rules.single_commitment, rules.end_last,
                             rules.open_repair, rules.cites_observation, rules.recall_rows):
                    reasons.extend(rule(step, index, state))
                if not reasons and step.tool != "recall":
                    for rule in (rules.precondition, rules.end_guard):
                        reasons.extend(rule(step, index, state))
                    for module in state.modules:
                        reasons.extend(module.step_problems(step, index, state))
            reasons = tuple(dict.fromkeys(reasons))
            result.steps.append(CheckedStep(index, step, stood, state.cost, notes, reasons))
            if reasons:
                result.problems.extend((index, _opened(index, plan, reason)) for reason in reasons)
                return result
            if stood is None and step.tool != "recall":
                for rule in (rules.budget, rules.time_limit, rules.step_limit):
                    result.problems.extend((None, reason) for reason in rule(step, index, state))
                if result.problems:
                    return result
                row = table.tools[step.tool]
                state = replace(state, walk=state.preview,
                                commitment={"tool": step.tool, "args": copy_json(step.args)} if row.commits else state.commitment,
                                observed=state.observed or bool((row.role == "observe" or row.answer in ("text", "records"))
                                                                and state.cost.calls))
            earlier.append(step)
    return result


def step_problems(plan, board, ledger, table, modules):
    """The reasons of the check, each (step number or None, reason); a reason with step None belongs to the plan as a whole."""
    return inspect_plan(plan, board, ledger, table, modules).problems


def check_plan(plan, board, ledger, table, modules):
    """The reasons of step_problems as text, a step reason opened by "step k (t): "; an empty list for a plan that passes."""
    return [reason for _index, reason in step_problems(plan, board, ledger, table, modules)]
