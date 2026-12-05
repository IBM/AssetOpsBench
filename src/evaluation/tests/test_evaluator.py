"""Tests for the Evaluator class — the orchestration layer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation import scorers as registry
from evaluation.evaluator import Evaluator
from evaluation.models import Scenario, ScorerResult
from evaluation.report import render_summary


def _stub_scorer(scenario: Scenario, answer: str, trajectory_text: str) -> ScorerResult:
    return ScorerResult(scorer="stub-evaluator", passed=True, score=1.0)


def test_evaluator_routes_to_default_scorer(tmp_path: Path, make_persisted_record):
    rec = make_persisted_record(run_id="run-1", scenario_id=1)
    (tmp_path / "run-1.json").write_text(json.dumps(rec), encoding="utf-8")

    scenarios_path = tmp_path / "scenarios.json"
    scenarios_path.write_text(
        json.dumps([{"id": 1, "text": "Q", "type": "iot"}]),
        encoding="utf-8",
    )

    registry.register("stub-evaluator", _stub_scorer)

    report = Evaluator(default_scorer="stub-evaluator").evaluate(
        trajectories_path=tmp_path,
        scenarios_paths=[scenarios_path],
    )

    assert report.totals["passed"] == 1
    assert report.results[0].score.scorer == "stub-evaluator"


def test_evaluator_filters_to_selected_scenario_ids(
    tmp_path: Path, make_persisted_record
):
    for scenario_id in (301, 302):
        record = make_persisted_record(
            run_id=f"run-{scenario_id}",
            scenario_id=scenario_id,
        )
        (tmp_path / f"run-{scenario_id}.json").write_text(
            json.dumps(record), encoding="utf-8"
        )

    scenarios_path = tmp_path / "scenarios.json"
    scenarios_path.write_text(
        json.dumps(
            [
                {"id": 301, "text": "Q301", "type": "fcc"},
                {"id": 302, "text": "Q302", "type": "fcc"},
            ]
        ),
        encoding="utf-8",
    )

    registry.register("stub-evaluator", _stub_scorer)
    report = Evaluator(default_scorer="stub-evaluator").evaluate(
        trajectories_path=tmp_path,
        scenarios_paths=[scenarios_path],
        scenario_ids={"302"},
    )

    assert report.totals["scenarios"] == 1
    assert [result.scenario_id for result in report.results] == ["302"]
    summary = report.score_summary["plan-execute_watsonx/ibm/granite"]
    assert summary["scored_results"] == 1


def test_evaluator_strips_think_blocks_before_scoring(
    tmp_path: Path, make_persisted_record
):
    seen: dict[str, str] = {}

    def capture_scorer(
        scenario: Scenario, answer: str, trajectory_text: str
    ) -> ScorerResult:
        seen["answer"] = answer
        return ScorerResult(scorer="capture-evaluator", passed=True, score=1.0)

    rec = make_persisted_record(
        run_id="run-1",
        scenario_id=1,
        answer=(
            "<think>I should inspect the work orders.</think>\n\n"
            "<think>There are no kit entries.</think>\n\n"
            "0"
        ),
    )
    (tmp_path / "run-1.json").write_text(json.dumps(rec), encoding="utf-8")

    scenarios_path = tmp_path / "scenarios.json"
    scenarios_path.write_text(
        json.dumps([{"id": 1, "text": "Q", "type": "wo"}]),
        encoding="utf-8",
    )

    registry.register("capture-evaluator", capture_scorer)

    report = Evaluator(default_scorer="capture-evaluator").evaluate(
        trajectories_path=tmp_path,
        scenarios_paths=[scenarios_path],
    )

    assert seen["answer"] == "0"
    assert report.results[0].answer == "0"


def _fail_scorer(scenario: Scenario, answer: str, trajectory_text: str) -> ScorerResult:
    return ScorerResult(scorer="fail-default", passed=False, score=0.0)


def test_evaluator_per_scenario_override_wins(tmp_path: Path, make_persisted_record):
    rec = make_persisted_record(run_id="run-1", scenario_id=1, answer="answer text")
    (tmp_path / "run-1.json").write_text(json.dumps(rec), encoding="utf-8")

    scenarios_path = tmp_path / "scenarios.json"
    scenarios_path.write_text(
        json.dumps(
            [
                {
                    "id": 1,
                    "text": "Q",
                    "type": "tsfm",
                    "scoring_method": "stub-evaluator",
                }
            ]
        ),
        encoding="utf-8",
    )

    registry.register("stub-evaluator", _stub_scorer)
    registry.register("fail-default", _fail_scorer)

    report = Evaluator(default_scorer="fail-default").evaluate(
        trajectories_path=tmp_path,
        scenarios_paths=[scenarios_path],
    )

    assert report.totals["passed"] == 1
    assert report.results[0].score.scorer == "stub-evaluator"


def test_evaluator_rejects_self_judging_model(tmp_path: Path, make_persisted_record):
    trajectories_dir = tmp_path / "trajectories"
    trajectories_dir.mkdir()

    rec = make_persisted_record(
        run_id="run-1",
        scenario_id=1,
        model="litellm_proxy/aws/claude-opus-4-6",
    )
    (trajectories_dir / "run-1.json").write_text(json.dumps(rec), encoding="utf-8")

    scenarios_path = tmp_path / "scenarios.json"
    scenarios_path.write_text(
        json.dumps([{"id": 1, "text": "Q", "type": "iot"}]),
        encoding="utf-8",
    )

    registry.register("llm_judge", _stub_scorer)

    try:
        Evaluator(
            default_scorer="llm_judge",
            judge_model="litellm_proxy/aws/claude-opus-4-6",
        ).evaluate(
            trajectories_path=trajectories_dir,
            scenarios_paths=[scenarios_path],
        )
    except ValueError as exc:
        assert "self-judging is not allowed" in str(exc)
    else:
        raise AssertionError("expected ValueError for self-judging")


def test_evaluator_rejects_self_judging_with_normalized_model_ids(
    tmp_path: Path, make_persisted_record
):
    trajectories_dir = tmp_path / "trajectories"
    trajectories_dir.mkdir()

    rec = make_persisted_record(
        run_id="run-1",
        scenario_id=1,
        model="litellm_proxy/aws/claude-opus-4-6",
    )
    (trajectories_dir / "run-1.json").write_text(json.dumps(rec), encoding="utf-8")

    scenarios_path = tmp_path / "scenarios.json"
    scenarios_path.write_text(
        json.dumps([{"id": 1, "text": "Q", "type": "iot"}]),
        encoding="utf-8",
    )

    registry.register("llm_judge", _stub_scorer)

    try:
        Evaluator(
            default_scorer="llm_judge",
            judge_model="aws/claude-opus-4-6",
        ).evaluate(
            trajectories_path=trajectories_dir,
            scenarios_paths=[scenarios_path],
        )
    except ValueError as exc:
        assert "self-judging is not allowed" in str(exc)
    else:
        raise AssertionError("expected ValueError for self-judging")


def test_evaluator_allows_non_llm_judge_even_with_matching_model(
    tmp_path: Path, make_persisted_record
):
    rec = make_persisted_record(
        run_id="run-1",
        scenario_id=1,
        model="litellm_proxy/aws/claude-opus-4-6",
    )
    (tmp_path / "run-1.json").write_text(json.dumps(rec), encoding="utf-8")

    scenarios_path = tmp_path / "scenarios.json"
    scenarios_path.write_text(
        json.dumps([{"id": 1, "text": "Q", "type": "iot"}]),
        encoding="utf-8",
    )

    registry.register("stub-evaluator", _stub_scorer)

    report = Evaluator(
        default_scorer="stub-evaluator",
        judge_model="aws/claude-opus-4-6",
    ).evaluate(
        trajectories_path=tmp_path,
        scenarios_paths=[scenarios_path],
    )

    assert report.totals["passed"] == 1


def test_evaluator_reports_scenario_coverage(tmp_path: Path, make_persisted_record):
    # Two runs of scenario 1, one of unselected 2, one of unknown 99; 3 is missing.
    for run_id, scenario_id in (("a", 1), ("b", 1), ("c", 2), ("d", 99)):
        rec = make_persisted_record(run_id=run_id, scenario_id=scenario_id)
        (tmp_path / f"{run_id}.json").write_text(json.dumps(rec), encoding="utf-8")

    scenarios_path = tmp_path / "scenarios.json"
    scenarios_path.write_text(
        json.dumps([{"id": i, "text": f"Q{i}", "type": "iot"} for i in (1, 2, 3)]),
        encoding="utf-8",
    )

    registry.register("stub-evaluator", _stub_scorer)
    report = Evaluator(default_scorer="stub-evaluator").evaluate(
        trajectories_path=tmp_path,
        scenarios_paths=[scenarios_path],
        scenario_ids={"1", "3"},
    )

    assert report.totals["scenarios"] == 2  # run-level semantics unchanged
    assert report.totals["pass_rate"] == 1.0
    assert report.coverage == {
        "selected_scenarios": 2,
        "matched_scenarios": 1,
        "missing_scenario_ids": ["3"],
        "scenario_coverage_rate": 0.5,
        "trajectories_loaded": 4,
        "trajectories_matched": 2,
        "trajectories_filtered": 1,
        "trajectories_unknown": 1,
    }
    summary = render_summary(report)
    assert "Coverage: 1/2 scenarios (50.0%)" in summary
    assert "Missing scenarios: 3" in summary
