"""Offline tests for the synthetic electrical report MCP tool."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from servers.db_errors import DATA_UNAVAILABLE
from servers.electrical import main

REPO_ROOT = Path(__file__).resolve().parents[4]
REPORT_FIXTURE = (
    REPO_ROOT / "src/couchdb/scenarios_data/scenario_67/electrical_test/reports.json"
)


class FakeReportsDB:
    """Read-only CouchDB stand-in; intentionally implements no write methods."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self.docs = docs
        self.calls: list[dict[str, Any]] = []

    def find(
        self,
        selector: dict[str, Any],
        fields: list[str] | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        self.calls.append({"selector": selector, "fields": fields, "limit": limit})
        matches = [
            doc
            for doc in self.docs
            if all(doc.get(key) == value for key, value in selector.items())
        ]
        return {"docs": matches[:limit]}


def _fixture_document() -> dict[str, Any]:
    return json.loads(REPORT_FIXTURE.read_text(encoding="utf-8"))[0]


def test_synthetic_report_returns_phase_comparisons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = {
        **_fixture_document(),
        "_id": "electrical_test:ELT-SYN-014-001",
        "_rev": "1-test",
        "dataset": "electrical_test",
        "type": "electrical_test_report",
    }
    fake_db = FakeReportsDB([doc])
    monkeypatch.setattr(main, "electrical_test_db", fake_db)

    result = main.get_electrical_test_report(" TX-SYN-014 ")

    assert isinstance(result, main.ElectricalTestReportsResult)
    assert result.asset_id == "TX-SYN-014"
    assert result.total == 1
    report = result.reports[0]
    assert report.report_id == "ELT-SYN-014-001"
    assert report.synthetic is True
    assert report.test_context == "outage"
    assert report.same_tap is True
    assert report.test_temperature_c == 75.0
    assert report.baseline_temperature_c == 75.0
    assert report.fixture_relative_limit_pct == 3.0
    assert [phase.phase for phase in report.phases] == ["A", "B", "C"]
    assert [reading.deviation_percent for reading in report.phases[0].readings] == [0.1]
    assert [reading.deviation_percent for reading in report.phases[1].readings] == [
        -0.1
    ]
    assert [reading.deviation_percent for reading in report.phases[2].readings] == [
        8.59,
        8.47,
    ]
    assert [reading.within_fixture_limit for reading in report.phases[2].readings] == [
        False,
        False,
    ]
    assert "do not establish a fault" in report.interpretation_note
    assert "_id" not in report.model_dump()
    assert fake_db.calls == [
        {
            "selector": {
                "type": "electrical_test_report",
                "asset_id": "TX-SYN-014",
                "synthetic": True,
            },
            "fields": main.REPORT_FIELDS,
            "limit": main.REPORT_QUERY_LIMIT,
        }
    ]


def test_report_query_is_read_only_and_mcp_tool_is_annotated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_db = FakeReportsDB([_fixture_document() | {"type": "electrical_test_report"}])
    monkeypatch.setattr(main, "electrical_test_db", fake_db)

    import asyncio

    async def check_tool() -> None:
        tools = {tool.name: tool for tool in await main.mcp.list_tools()}
        tool = tools["get_electrical_test_report"]
        assert tool.annotations.readOnlyHint is True
        assert tool.annotations.destructiveHint is False
        assert tool.annotations.idempotentHint is True

        response = await main.mcp.call_tool(
            "get_electrical_test_report", {"asset_id": "TX-SYN-014"}
        )
        contents = response[0] if isinstance(response, tuple) else response
        if isinstance(contents, dict):
            payload = contents
        else:
            payload = json.loads(contents[0].text)
        assert payload["total"] == 1
        assert payload["reports"][0]["report_id"] == "ELT-SYN-014-001"

    asyncio.run(check_tool())


def test_empty_asset_id_is_rejected_without_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_db = FakeReportsDB([])
    monkeypatch.setattr(main, "electrical_test_db", fake_db)

    result = main.get_electrical_test_report("  ")

    assert isinstance(result, main.ErrorResult)
    assert result.error == "asset_id is required"
    assert fake_db.calls == []


def test_missing_asset_returns_empty_result(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_db = FakeReportsDB([])
    monkeypatch.setattr(main, "electrical_test_db", fake_db)

    result = main.get_electrical_test_report("TX-SYN-999")

    assert isinstance(result, main.ElectricalTestReportsResult)
    assert result.total == 0
    assert result.reports == []


def test_non_synthetic_records_are_not_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    non_synthetic = _fixture_document() | {"synthetic": False}
    fake_db = FakeReportsDB([non_synthetic])
    monkeypatch.setattr(main, "electrical_test_db", fake_db)

    result = main.get_electrical_test_report("TX-SYN-014")

    assert isinstance(result, main.ElectricalTestReportsResult)
    assert result.total == 0


def test_database_failure_returns_sanitized_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenDB:
        def find(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("connection failed at internal-host")

    monkeypatch.setattr(main, "electrical_test_db", BrokenDB())

    result = main.get_electrical_test_report("TX-SYN-014")

    assert isinstance(result, main.ErrorResult)
    assert result.error == DATA_UNAVAILABLE
    assert "internal-host" not in result.error


def test_fixture_uses_synthetic_data_and_fixture_specific_tolerance() -> None:
    doc = _fixture_document()

    assert doc["synthetic"] is True
    assert doc["asset_id"] == "TX-SYN-014"
    assert doc["fixture_relative_limit_pct"] == 3.0
    assert "not a universal standard" in doc["interpretation_note"]
    assert [entry["readings_mohm"] for entry in doc["phase_measurements"]] == [
        [82.08],
        [82.22],
        [89.15, 89.05],
    ]


def test_nonpositive_baseline_is_rejected() -> None:
    doc = _fixture_document()
    doc["phase_measurements"][0]["baseline_mohm"] = 0

    with pytest.raises(
        ValueError, match="Stored electrical-test report has invalid data"
    ):
        main._as_report(doc)


def test_non_finite_reading_is_rejected() -> None:
    doc = _fixture_document()
    doc["phase_measurements"][0]["readings_mohm"][0] = float("nan")

    with pytest.raises(
        ValueError, match="Stored electrical-test report has invalid data"
    ):
        main._as_report(doc)


@pytest.mark.parametrize("reading", [0, -1])
def test_nonpositive_reading_is_rejected(reading: float) -> None:
    doc = _fixture_document()
    doc["phase_measurements"][0]["readings_mohm"][0] = reading

    with pytest.raises(
        ValueError, match="Stored electrical-test report has invalid data"
    ):
        main._as_report(doc)


def test_non_finite_deviation_is_rejected() -> None:
    doc = _fixture_document()
    doc["phase_measurements"][0]["baseline_mohm"] = 1e-308
    doc["phase_measurements"][0]["readings_mohm"][0] = 1e308

    with pytest.raises(
        ValueError, match="Stored electrical-test report has invalid data"
    ):
        main._as_report(doc)
