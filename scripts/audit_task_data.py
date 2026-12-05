#!/usr/bin/env python3
"""Audit AssetOpsBench task JSONL files for known label-quality defects.

The task data is published on Hugging Face (``ibm-research/AssetOpsBench``)
rather than in this repository, so these defects cannot be patched here. This
script detects them so they are reported, and can be excluded or fixed upstream:

* ``reference_equals_query_window`` (issue #678): a ``rule_monitoring`` record
  whose reference anomaly interval is identical to the query window in its
  utterance, so it can be answered without reading any sensor data.
* ``spec_names_other_dataset`` (issue #663): a record whose utterance asks about
  one dataset but whose ``characteristic_form`` specifies a C-MAPSS dataset.
* ``rul_without_run_to_failure`` (issue #663): remaining-useful-life requested
  from a dataset published only as a fault-classification benchmark.

Usage:
    audit_task_data.py FILE [FILE ...] [--json] [--no-fail]

Exit code 0 = clean (or --no-fail), 1 = findings, 2 = unreadable input.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z")
_CMAPSS = re.compile(r"C-?MAPSS", re.IGNORECASE)
_RUL = re.compile(r"\bRUL\b|remaining useful life|predict_rul", re.IGNORECASE)

# Public releases with no run-to-failure trajectories, hence no RUL labels.
_CLASSIFICATION_ONLY = ("CWRU", "Paderborn", "MFPT")
# Other bearing datasets that can be named in an utterance.
_OTHER_DATASETS = _CLASSIFICATION_ONLY + ("IMS", "HUST", "XJTU", "FEMTO", "PRONOSTIA")


def _mentions(name: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE) is not None


def _window(text: str) -> tuple[str, str] | None:
    """First and last timestamp in ``text``, or None if fewer than two."""
    stamps = _TIMESTAMP.findall(text)
    return (stamps[0], stamps[-1]) if len(stamps) >= 2 else None


def audit_record(record: dict[str, Any]) -> list[str]:
    """Return the defect codes found in one task record."""
    text = str(record.get("text", ""))
    spec = str(record.get("characteristic_form", ""))
    findings: list[str] = []

    query, reference = _window(text), _window(spec)
    if query is not None and query == reference:
        findings.append("reference_equals_query_window")

    named = [d for d in _OTHER_DATASETS if _mentions(d, text)]
    if named and not _CMAPSS.search(text) and re.search(r"CMAPSS_FD\d", spec):
        findings.append("spec_names_other_dataset")

    if _RUL.search(text + " " + spec):
        if any(_mentions(d, text + " " + spec) for d in _CLASSIFICATION_ONLY):
            findings.append("rul_without_run_to_failure")

    return findings


def audit_file(path: Path) -> Iterator[tuple[str, str]]:
    """Yield ``(record_id, code)`` for every finding in a JSONL file."""
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            record_id = str(record.get("id", f"line {number}"))
            for code in audit_record(record):
                yield record_id, code


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--no-fail", action="store_true", help="always exit 0")
    args = parser.parse_args(list(argv) if argv is not None else None)

    report: dict[str, list[dict[str, str]]] = {}
    try:
        for path in args.files:
            report[str(path)] = [
                {"id": rid, "code": code} for rid, code in audit_file(path)
            ]
    except (OSError, json.JSONDecodeError) as exc:
        print(f"audit_task_data: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for path, findings in report.items():
            print(f"{path}: {len(findings)} finding(s)")
            for item in findings:
                print(f"  {item['id']}: {item['code']}")

    has_findings = any(report.values())
    return 1 if has_findings and not args.no_fail else 0


if __name__ == "__main__":
    sys.exit(main())
