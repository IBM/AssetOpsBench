"""Public-state checks and answer forms on a made-up declaration of unrelated tools whose public rules this file states; the
execution tests of the loop land with the loop."""

import copy
import unittest

from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.agent_options import Options
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.plan_check import inspect_plan
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.plan_schema import Plan, Step
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.working_memory.board import Board
from CausalDiagnosis.agents.utils.answer_forms import observations
from CausalDiagnosis.agents.utils.declaration import Declaration, ToolRow, Vocabulary
from CausalDiagnosis.utils.public_rules.plan_rules import KindRules, Ledger, Needs, StepCost, Walk


class PackageRules(KindRules):
    def ledger(self, facts, flags, cards, task):
        if flags or cards:
            raise ValueError("the packages declare no binding flags or rule cards")
        return PackageLedger()


class PackageLedger(Ledger):
    """A public ledger that holds whether an observation was recorded and whether the episode is over."""

    def __init__(self):
        self.observed = False
        self.over = False

    def record(self, row, args, answer):
        self.over = self.over or answer.get("status", {}).get("over") is True
        if "refused" not in answer and "result" in answer and row.role == "observe":
            self.observed = self.observed or bool(answer.get("observations"))

    def status(self):
        return dict(time=None, time_limit=None, budget_left=None, steps_left=None, over=self.over)

    def limits(self):
        return ()

    def walk(self):
        return PackageWalk(copy.deepcopy(self))

    def open_targets(self):
        return {}

    def paid(self, series):
        return ()

    def pending(self):
        return []

    def verifies(self, row, args, targets):
        return False

    def verdict(self, pending, observations):
        return None

    def targets(self, candidate):
        return ()

    def verifying_call(self, targets):
        return None

    def ranges(self):
        return {}

    def sections(self, vocabulary):
        return []


class PackageWalk(Walk):
    def __init__(self, ledger):
        self.ledger, self.calls = ledger, 0

    def step(self, row, args):
        reasons = ("the episode is over",) if self.ledger.over else ()
        if row.requires_observation and not self.ledger.observed:
            reasons += ("inspect the package before filing the report",)
        self.calls += 1
        if row.role == "observe":
            self.ledger.observed = True
        return StepCost(0, 0, 1, False, reasons)

    def end(self):
        return () if self.ledger.observed else ("inspect the package before filing the report",)

    def needs(self, repairs):
        return Needs(0, 0, 0)

    def totals(self):
        return 0, 0, self.calls


def unrelated():
    rows = [ToolRow("read_manifest", "packages", "knowledge", facts=True),
            ToolRow("inspect_package", "packages", "observe", after=("read_manifest",)),
            ToolRow("file_report", "packages", "task", write="answer", commits=True, ends=True, after=("inspect_package",),
                    requires_observation=True, candidate=("report",))]
    return Declaration("packages", "maintenance_qa", None, Vocabulary("package", "package"), {row.name: row for row in rows},
                       {}, {}, (), {}, (), PackageRules(), None)


class Sessions:
    def __init__(self):
        self.tools = {"packages": [{"name": name, "description": "A package tool", "inputSchema": {
            "type": "object", "properties": {"report": {"type": "object"}} if name == "file_report" else {},
            "required": ["report"] if name == "file_report" else []}} for name in unrelated().rows]}


class ExecutionTests(unittest.TestCase):
    def test_check_projects_observation_but_changes_no_live_state(self):
        sessions, dec = Sessions(), unrelated()
        table = dec.table(sessions.tools)
        ledger = dec.rules.ledger(None, {}, (), "Inspect")
        board = Board(table, ledger, "Inspect", Options())
        before = copy.deepcopy(board.to_json(()))
        plan = Plan(None, "Inspect", [Step(name, args, {}, []) for name, args in [
            ("read_manifest", {}), ("inspect_package", {}), ("file_report", {"report": {}})]], [], "")
        checked = inspect_plan(plan, board, ledger, table, ())
        self.assertFalse(checked.problems)
        self.assertEqual(board.to_json(()), before)
        self.assertFalse(ledger.observed)
        self.assertEqual(len(checked.executable()), 3)

    def test_forms_keep_natural_text_and_numeric_range_evidence_distinct(self):
        rows, note = observations("records", [{"n": 1, "t": 0, "values": {"mass": 4}}], {"mass": (1, 3)})
        self.assertIsNone(note)
        self.assertEqual(rows[0]["id"], "obs/1/mass")
        self.assertFalse(rows[0]["inside_band"])
        self.assertIsNotNone(observations("records", [{"n": True, "t": 0, "values": {}}], {})[1])
        self.assertEqual(observations("text", "package ready", {})[0], [{"text": "package ready"}])
