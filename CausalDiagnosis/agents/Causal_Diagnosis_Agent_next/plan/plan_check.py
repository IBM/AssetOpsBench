"""The check of a plan (CausalDiagnosis/docs/general-agent-plan.md, section The check): the walk of the plan on a copy of the
ledger, which reads the table with its row keys, the rule cards in force through the plan_rule of their kinds, the limits in the
status of the ledger and the schema of every tool. inspect_plan gives the checked steps and the reasons, which step_problems and
check_plan read. Stubs of the freeze; the check builds walk_state and inspect_plan."""
from dataclasses import dataclass, field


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
    raise NotImplementedError


def inspect_plan(plan, board, ledger, table, modules):
    """The CheckResult of a plan: its steps checked in order on the walk of a copy of the ledger, up to the first step with a
    reason. It calls no tool and changes nothing it reads, so the plan, the board and the ledger stay as they were."""
    raise NotImplementedError


def step_problems(plan, board, ledger, table, modules):
    """The reasons of the check, each (step number or None, reason); a reason with step None belongs to the plan as a whole."""
    return inspect_plan(plan, board, ledger, table, modules).problems


def check_plan(plan, board, ledger, table, modules):
    """The reasons of step_problems as text, a step reason opened by "step k (t): "; an empty list for a plan that passes."""
    return [reason for _index, reason in step_problems(plan, board, ledger, table, modules)]
