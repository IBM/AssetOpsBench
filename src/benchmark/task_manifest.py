"""SHA-256 cache records for the opt-in sequential batch runner."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from benchmark.scenario_suite_runner import MethodConfig

# Root-level scoring inputs consumed by evaluation.loader._load_scenario_dir.
_RUBRIC_FILES = {
    "groundtruth.txt",
    "groundtruth_eval.json",
    "rubric.json",
    "reference_answer.json",
    "scenario_meta.json",
}
SCORER_DEFAULT = "static_json"


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fingerprint(parts: list) -> str:
    encoded = json.dumps(parts, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def fingerprints(
    scenario: Path,
    method: MethodConfig,
    scorer_default: str = SCORER_DEFAULT,
) -> tuple[str, str | None]:
    """Hash file names and contents independently of the scenario's location."""
    inputs = [method.agent_name, method.command, method.model_id, method.extra_args]
    if method.workspace_root is not None:
        inputs.append([str(method.workspace_root.resolve()), method.reset_workspace])
    rubric = []
    names = (
        p.relative_to(scenario).as_posix() for p in scenario.rglob("*") if p.is_file()
    )
    for name in sorted(names):
        parts = rubric if name in _RUBRIC_FILES else inputs
        parts.append([name, file_sha256(scenario / name)])
    rubric_hash = _fingerprint([scorer_default, rubric]) if rubric else None
    return _fingerprint(inputs), rubric_hash


# Non-.json suffix so manual `evaluate --trajectories <dir>` (rglob("*.json")) skips it.
MANIFEST_FILENAME = "task_manifest.manifest"


class TaskManifest:
    def __init__(self, trajectory_dir: Path):
        self.path = trajectory_dir / MANIFEST_FILENAME
        self.entries = {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if (
                not isinstance(data, dict)
                or data.get("schema_version") != 1
                or not isinstance(data.get("scenarios"), dict)
            ):
                raise ValueError("unsupported or invalid task manifest")
            self.entries = data["scenarios"]
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            print(
                f"warning: treating {self.path} as unverified: {exc}", file=sys.stderr
            )

    def save(self) -> None:
        data = {"schema_version": 1, "scenarios": self.entries}
        with TemporaryDirectory(dir=self.path.parent) as staging:
            temp = Path(staging) / "manifest.tmp"
            temp.write_text(
                json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            temp.replace(self.path)

    def cache_miss(self, scenario_id: str, trace: Path, input_hash: str) -> str | None:
        entry = self.entries.get(scenario_id)
        if not isinstance(entry, dict):
            return "manifest entry missing or invalid"
        rubric = entry.get("rubric_sha256", "")
        if (
            entry.get("trajectory_file") != trace.name
            or not isinstance(entry.get("recorded_at"), str)
            or (rubric is not None and not re.fullmatch("[0-9a-f]{64}", str(rubric)))
        ):
            return "invalid manifest entry"
        if entry.get("input_sha256") != input_hash:
            return "task inputs or method settings changed"
        if entry.get("trajectory_sha256") != file_sha256(trace):
            return "trajectory modified or unverified"
        return None

    def record(
        self, scenario_id: str, trace: Path, input_hash: str, rubric: str | None
    ) -> None:
        self.entries[scenario_id] = {
            "input_sha256": input_hash,
            "rubric_sha256": rubric,
            "trajectory_file": trace.name,
            "trajectory_sha256": file_sha256(trace),
            "recorded_at": datetime.now(UTC).isoformat(),
        }
        self.save()


@contextmanager
def fresh_trajectory(trace: Path):
    """Publish only this attempt's output, even if an older trace exists."""
    with TemporaryDirectory(dir=trace.parent) as staging:
        yield Path(staging)
        (Path(staging) / trace.name).replace(trace)


@contextmanager
def evaluation_traces(traces: set[Path], directory: Path):
    """Expose verified traces to the evaluator's recursive *.json scan."""
    with TemporaryDirectory(dir=directory) as staging:
        for trace in traces:
            target = Path(staging) / trace.name
            try:
                target.hardlink_to(trace)
            except OSError:
                shutil.copyfile(trace, target)
        yield Path(staging)
