"""Execute upload policies against artificial framework inputs and environments."""

import ast
import fnmatch
import os
import re
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
FIXTURE = "CausalDiagnosis/frameworks/sample/agents/tests/data/fixture.json"  # a test fixture in a data folder deeper below a framework


def upload_policy():
    """Load the unchanged traversal without importing the hydraulic driver.

    The upload module's imports reach the full experiment stack. These functions
    depend only on standard-library modules and the injected table exclusion set.
    """
    path = ROOT / "CausalDiagnosis/experiments/run_verification/upload_manifest.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    constants = {"SKIPPED_DIRS", "SKIPPED_PATHS", "SKIPPED_NAMES", "LOCAL_FILES", "DATA_FILES"}
    nodes = [node for node in tree.body if
             isinstance(node, ast.FunctionDef) and node.name in {"skipped", "shipped"}
             or isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in constants for target in node.targets)]
    namespace = {"Path": Path, "os": os, "re": re, "fnmatch": fnmatch,
                 "GENERATED_TABLES": set(), "UPLOAD_MANIFEST": "UPLOAD_MANIFEST.txt"}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class BoundaryTests(unittest.TestCase):
    def test_framework_data_and_runtime_are_excluded_but_source_and_pins_ship(self):
        policy = upload_policy()
        source = "CausalDiagnosis/frameworks/sample/runner.py"
        data = "CausalDiagnosis/frameworks/sample/data/"
        fixture = FIXTURE
        asset_pin = "CausalDiagnosis/datasets/sample/data/CHECKSUMS.txt"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (source, fixture, data + "facts.jsonl", data + "runtime/lib/module.py", data + "CHECKSUMS.txt", asset_pin):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("artificial content", encoding="utf-8")
            self.assertEqual(policy["shipped"](root), sorted([source, fixture, data + "CHECKSUMS.txt", asset_pin]))

    def test_framework_inputs_are_excluded_from_code_identity_and_named_as_generated(self):
        """The data folder directly under a framework folder leaves the file lists of a run, and a data folder deeper below it,
        such as the fixtures of a test, keeps its list."""
        from CausalDiagnosis.experiments.run_verification.run_identity_file_lists import excluded, lists_of
        from CausalDiagnosis.utils.paths import GENERATED

        self.assertTrue(excluded("CausalDiagnosis/frameworks/sample/data/runtime/lib/module.py"))
        self.assertFalse(excluded(FIXTURE))
        self.assertEqual(lists_of(FIXTURE), ("checks",))
        self.assertIn("CausalDiagnosis/frameworks/*/data/*", GENERATED)


if __name__ == "__main__":
    unittest.main()
