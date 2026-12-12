"""Read-only MCP tools for synthetic electrical test reports.

The server returns stored benchmark observations and per-reading comparisons with
an explicitly fixture-specific criterion. It does not diagnose a fault or cause.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any

import couchdb3
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel

from servers.db_errors import DATA_UNAVAILABLE

load_dotenv()

_log_level = getattr(
    logging, os.environ.get("LOG_LEVEL", "WARNING").upper(), logging.WARNING
)
logging.basicConfig(level=_log_level)
logger = logging.getLogger("electrical-mcp-server")

COUCHDB_URL = os.environ.get("COUCHDB_URL", "http://localhost:5984")
COUCHDB_USERNAME = os.environ.get("COUCHDB_USERNAME", "admin")
COUCHDB_PASSWORD = os.environ.get("COUCHDB_PASSWORD", "password")
ELECTRICAL_TEST_DBNAME = os.environ.get("ELECTRICAL_TEST_DBNAME", "electrical_test")
REPORT_QUERY_LIMIT = 100
REPORT_FIELDS = [
    "report_id",
    "asset_id",
    "synthetic",
    "test_name",
    "test_context",
    "baseline_temperature_c",
    "test_temperature_c",
    "same_tap",
    "unit",
    "fixture_relative_limit_pct",
    "phase_measurements",
    "interpretation_note",
]

try:
    electrical_test_db = couchdb3.Database(
        ELECTRICAL_TEST_DBNAME,
        url=COUCHDB_URL,
        user=COUCHDB_USERNAME,
        password=COUCHDB_PASSWORD,
    )
except Exception as exc:  # noqa: BLE001  # pragma: no cover - construction normally stays lazy
    logger.error("Could not initialize electrical-test database client: %s", exc)
    electrical_test_db = None

mcp = FastMCP(
    "electrical",
    instructions=(
        "Read synthetic electrical test reports from the electrical_test CouchDB "
        "collection. Reports contain source measurements and fixture-specific "
        "comparisons; they do not establish a fault or its cause."
    ),
)


class ErrorResult(BaseModel):
    error: str


class ReadingComparison(BaseModel):
    reading_mohm: float
    deviation_percent: float
    within_fixture_limit: bool


class PhaseComparison(BaseModel):
    phase: str
    baseline_mohm: float
    readings: list[ReadingComparison]


class ElectricalTestReport(BaseModel):
    report_id: str
    asset_id: str
    synthetic: bool
    test_name: str
    test_context: str | None = None
    baseline_temperature_c: float
    test_temperature_c: float
    same_tap: bool
    unit: str
    fixture_relative_limit_pct: float
    phases: list[PhaseComparison]
    interpretation_note: str


class ElectricalTestReportsResult(BaseModel):
    asset_id: str
    total: int
    reports: list[ElectricalTestReport]
    message: str


def _as_report(doc: dict[str, Any]) -> ElectricalTestReport:
    """Validate a stored report and add transparent per-reading arithmetic."""
    try:
        if doc["synthetic"] is not True:
            raise ValueError("electrical-test reports must be explicitly synthetic")
        if not isinstance(doc["same_tap"], bool):
            raise TypeError("same_tap must be a boolean")

        limit_pct = float(doc["fixture_relative_limit_pct"])
        if not math.isfinite(limit_pct) or limit_pct < 0:
            raise ValueError("fixture-relative limit must be finite and nonnegative")

        baseline_temperature = float(doc["baseline_temperature_c"])
        test_temperature = float(doc["test_temperature_c"])
        if not math.isfinite(baseline_temperature) or not math.isfinite(
            test_temperature
        ):
            raise ValueError("test temperatures must be finite")

        phases: list[PhaseComparison] = []
        for phase_doc in doc["phase_measurements"]:
            baseline = float(phase_doc["baseline_mohm"])
            if not math.isfinite(baseline) or baseline <= 0:
                raise ValueError("phase baseline must be finite and greater than zero")

            comparisons: list[ReadingComparison] = []
            for raw_reading in phase_doc["readings_mohm"]:
                reading = float(raw_reading)
                if not math.isfinite(reading) or reading <= 0:
                    raise ValueError(
                        "phase readings must be finite and greater than zero"
                    )
                deviation = (reading - baseline) / baseline * 100
                if not math.isfinite(deviation):
                    raise ValueError("relative deviation must be finite")
                comparisons.append(
                    ReadingComparison(
                        reading_mohm=reading,
                        deviation_percent=round(deviation, 2),
                        within_fixture_limit=abs(deviation) <= limit_pct,
                    )
                )

            if not comparisons:
                raise ValueError("each phase must contain at least one reading")
            phases.append(
                PhaseComparison(
                    phase=str(phase_doc["phase"]),
                    baseline_mohm=baseline,
                    readings=comparisons,
                )
            )

        if not phases:
            raise ValueError("report must contain at least one phase")

        return ElectricalTestReport(
            report_id=str(doc["report_id"]),
            asset_id=str(doc["asset_id"]),
            synthetic=bool(doc["synthetic"]),
            test_name=str(doc["test_name"]),
            test_context=(
                str(doc["test_context"])
                if doc.get("test_context") is not None
                else None
            ),
            baseline_temperature_c=baseline_temperature,
            test_temperature_c=test_temperature,
            same_tap=doc["same_tap"],
            unit=str(doc["unit"]),
            fixture_relative_limit_pct=limit_pct,
            phases=phases,
            interpretation_note=str(doc["interpretation_note"]),
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("Stored electrical-test report has invalid data.") from exc


@mcp.tool(
    title="Get Electrical Test Reports",
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def get_electrical_test_report(
    asset_id: str,
) -> ElectricalTestReportsResult | ErrorResult:
    """Read up to 100 synthetic electrical-test reports for one exact asset ID.

    Each report preserves its stored readings and adds the relative deviation
    from each phase's baseline. The tolerance is fixture-specific; this tool
    makes no fault or cause determination.
    """
    normalized_asset_id = asset_id.strip() if isinstance(asset_id, str) else ""
    if not normalized_asset_id:
        return ErrorResult(error="asset_id is required")
    if electrical_test_db is None:
        return ErrorResult(error=DATA_UNAVAILABLE)

    try:
        response = electrical_test_db.find(
            {
                "type": "electrical_test_report",
                "asset_id": normalized_asset_id,
                "synthetic": True,
            },
            fields=REPORT_FIELDS,
            limit=REPORT_QUERY_LIMIT,
        )
        docs = response.get("docs", [])
    except Exception as exc:  # noqa: BLE001 - backend client exceptions vary by transport
        logger.error("Unable to query electrical-test reports: %s", exc)
        return ErrorResult(error=DATA_UNAVAILABLE)

    docs = sorted(docs, key=lambda doc: str(doc.get("report_id", "")))
    try:
        reports = [_as_report(doc) for doc in docs]
    except ValueError as exc:
        logger.error(
            "Invalid electrical-test report for asset %s: %s",
            normalized_asset_id,
            exc,
        )
        return ErrorResult(error=str(exc))

    return ElectricalTestReportsResult(
        asset_id=normalized_asset_id,
        total=len(reports),
        reports=reports,
        message=f"Found {len(reports)} electrical test report(s) for {normalized_asset_id}.",
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
