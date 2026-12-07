"""Sensor-drift identifiability and abstention check (SDTS run 430059, issue #709).

The bundle in ``src/benchmark/sensor_drift_430059`` is checked as published on #709:
its files must match ``SHA256SUMS.txt``, and its standalone checker must reproduce
``expected_results.json`` exactly. The checker uses the Python standard library only.
"""

import json
import subprocess
import sys
from pathlib import Path

BUNDLE = Path(__file__).resolve().parents[1] / "sensor_drift_430059"
CHECKER = BUNDLE / "check_430059.py"


def _run_checker(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CHECKER), *args],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_checker_reproduces_expected_results():
    proc = _run_checker()
    assert proc.returncode == 0, proc.stderr
    expected = (BUNDLE / "expected_results.json").read_text(encoding="utf-8")
    assert proc.stdout == expected
    assert json.loads(proc.stdout)["verdict"] == "PASS"


def test_bundle_files_match_manifest():
    proc = _run_checker("--manifest", str(BUNDLE / "SHA256SUMS.txt"))
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    manifest = {}
    for line in (BUNDLE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        manifest[name] = digest
    assert result["manifest_verified_files"] == manifest
    expected = json.loads(
        (BUNDLE / "expected_results.json").read_text(encoding="utf-8")
    )
    expected["manifest_verified_files"] = manifest
    assert result == expected
