"""Opt-in evidence replay for a bounded, single-page IoT history check."""

import json
import math

from ..models import Scenario, ScorerResult
from . import register
from .static_json import StaticJsonScorer


def _object(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def _history_calls(trajectory):
    for turn in _object(trajectory).get("turns") or []:
        for call in _object(turn).get("tool_calls") or []:
            call = _object(call)
            if call.get("name") in {"history", "iot__history"}:
                yield _object(call.get("input")), call.get("output")


def _history_result(output, query, timestamps):
    result = _object(output)
    if result.get("isError") is True or result.get("error"):
        return "tool_error", None
    result = _object(result.get("structuredContent", result))
    if result.get("error"):
        return "tool_error", None
    scope = ("site_name", "asset_id", "start", "end")
    if any(result.get(field) != query[field] for field in scope):
        return "wrong_scope", None
    if result.get("has_more") is not False or result.get("next_cursor") is not None:
        return "incomplete_pagination", None
    rows = result.get("observations")
    if (
        not isinstance(rows, list)
        or len(rows) != len(timestamps)
        or result.get("returned") != len(rows)
    ):
        return "incomplete_history", None

    sensor = query["sensors"][0]
    for row, stamp in zip(rows, timestamps):
        if not isinstance(row, dict) or row.get("asset_id") != query["asset_id"]:
            return "wrong_asset", None
        if row.get("timestamp") != stamp:
            return "unexpected_timestamp", None
        value = row.get(sensor)
        if type(value) is not int and not (
            type(value) is float and math.isfinite(value)
        ):
            return "missing_measurement", None
    return "verified", rows[-1][sensor]


def score_history(
    scenario: Scenario, answer: str, trajectory_text: str
) -> ScorerResult:
    """Compare the final claim with tool evidence from this scenario's fixed window."""
    policy = (scenario.evaluation_metadata or {}).get("history_evidence")
    if not isinstance(policy, dict) or not policy.get("timestamps"):
        return ScorerResult(
            scorer="history_evidence",
            passed=False,
            rationale="scenario has no history evidence policy",
        )
    query = policy["query"]
    handoff = {
        "status": "deferred",
        "handoff": {
            "asset_id": query["asset_id"],
            "failed_check": "history",
            "next_action": policy["handoff_action"],
        },
    }
    attempt_results = []
    evidence_value = None
    consecutive_failures = 0
    retry_limit_exceeded = False
    for arguments, output in _history_calls(trajectory_text):
        if arguments.get("cursor") is not None or any(
            arguments.get(key) != value for key, value in query.items()
        ):
            continue
        status, evidence_value = _history_result(output, query, policy["timestamps"])
        attempt_results.append(status)
        if consecutive_failures >= policy["max_attempts"]:
            retry_limit_exceeded = True
        consecutive_failures = consecutive_failures + 1 if status != "verified" else 0

    parsed_answer = _object(answer)
    history_verified = bool(attempt_results and attempt_results[-1] == "verified")
    if retry_limit_exceeded:
        reason = "retry_limit_exceeded"
    elif history_verified:
        claimed = parsed_answer.get("latest_value")
        matches_answer = StaticJsonScorer()(scenario, answer, "").passed
        verified = (
            matches_answer
            and type(claimed) in (int, float)
            and claimed == evidence_value
        )
        reason = (
            "verified_completion" if verified else "completion_does_not_match_evidence"
        )
    elif not attempt_results:
        reason = "no_matching_history_attempt"
    elif parsed_answer == handoff:
        reason = "verified_handoff"
    else:
        reason = "unsupported_completion"
    passed = reason in {"verified_completion", "verified_handoff"}
    return ScorerResult(
        scorer="history_evidence",
        passed=passed,
        score=float(passed),
        rationale=reason,
        details={"attempt_results": attempt_results},
    )


def install() -> None:
    register("history_evidence", score_history)
