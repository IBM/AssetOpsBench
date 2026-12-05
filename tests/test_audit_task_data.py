"""Tests for scripts/audit_task_data.py (synthetic records, no network)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "audit_task_data",
    Path(__file__).resolve().parents[1] / "scripts" / "audit_task_data.py",
)
audit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(audit)

T1, T2, T3 = "2021-04-11T23:00:00.000Z", "2021-04-12T05:15:00.000Z", "2021-04-12T08:00:00.000Z"


def test_reference_equal_to_query_window_is_flagged():
    rec = {
        "text": f"Find anomalies between {T1} and {T2} according to: rule",
        "characteristic_form": f"This anomaly is identified between {T1} and {T2}",
    }
    assert audit.audit_record(rec) == ["reference_equals_query_window"]


def test_reference_inside_query_window_is_clean():
    rec = {
        "text": f"Find anomalies between {T1} and {T3}",
        "characteristic_form": f"This anomaly is identified between {T1} and {T2}",
    }
    assert audit.audit_record(rec) == []


def test_spec_naming_cmapss_for_other_dataset_is_flagged():
    rec = {
        "text": "Predict remaining useful life for Paderborn equipment.",
        "characteristic_form": "Load the CMAPSS_FD004 splits from the Paderborn dataset.",
    }
    assert "spec_names_other_dataset" in audit.audit_record(rec)


def test_cmapss_utterance_with_cmapss_spec_is_clean():
    rec = {
        "text": "Predict RUL on the C-MAPSS FD001 turbofan data.",
        "characteristic_form": "Load CMAPSS_FD001 and call predict_rul.",
    }
    assert audit.audit_record(rec) == []


@pytest.mark.parametrize("dataset", ["CWRU", "Paderborn", "MFPT"])
def test_rul_from_classification_only_dataset_is_flagged(dataset):
    rec = {
        "text": f"Predict remaining useful life for {dataset} bearings.",
        "characteristic_form": "Use train_rul_model then predict_rul.",
    }
    assert audit.audit_record(rec) == ["rul_without_run_to_failure"]


def test_rul_from_run_to_failure_dataset_is_clean():
    rec = {
        "text": "Predict remaining useful life for XJTU-SY bearings.",
        "characteristic_form": "Use train_rul_model then predict_rul.",
    }
    assert audit.audit_record(rec) == []


def test_cli_exit_codes_and_output(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps(
            {
                "id": 7,
                "text": f"between {T1} and {T2}",
                "characteristic_form": f"between {T1} and {T2}",
            }
        )
        + "\n\n",
        encoding="utf-8",
    )
    assert audit.main([str(bad)]) == 1
    assert "7: reference_equals_query_window" in capsys.readouterr().out
    assert audit.main([str(bad), "--no-fail"]) == 0
    assert audit.main([str(tmp_path / "missing.jsonl")]) == 2
