import json
from pathlib import Path

from couchdb import loader


def test_failure_code_collection_parses_shared_csv() -> None:
    cfg = loader.collection_config("failure_code")
    base_dir = Path(loader.__file__).parent / "scenarios_data" / "default"

    docs = loader._collect_docs(
        "failure_code",
        "shared/failure_code/failure_code_sample.csv",
        cfg,
        base_dir=str(base_dir),
    )

    assert cfg["format"] == "csv"
    assert len(docs) == 10
    assert docs[0]["code"] == "FC001"
    assert docs[4]["description"] == "excessive vibration, shaking, or instability"


def test_default_manifest_uses_failure_code_collection_key() -> None:
    manifest_path = (
        Path(loader.__file__).parent / "scenarios_data" / "default" / "manifest.json"
    )

    with manifest_path.open() as f:
        manifest = json.load(f)

    assert "failure_code" in manifest
    assert "failurecode" not in manifest
    assert manifest["catalog"] == [
        "shared/catalog/assets.csv",
        "shared/catalog/failure_modes.csv",
        "shared/catalog/sensors.csv",
    ]
    assert manifest["failure_mode"] == "shared/fmea/failure_modes_sample.json"


def test_failure_mode_collection_parses_shared_json() -> None:
    cfg = loader.collection_config("failure_mode")
    base_dir = Path(loader.__file__).parent / "scenarios_data" / "default"

    docs = loader._collect_docs(
        "failure_mode",
        "shared/fmea/failure_modes_sample.json",
        cfg,
        base_dir=str(base_dir),
    )

    assert cfg["format"] == "json"
    assert cfg["primary_key"] == ["asset_class"]
    assert len(docs) == 1
    assert docs[0]["asset_class"] == "pump"
    assert docs[0]["failure_modes"] == ["seal leakage", "impeller wear"]


def test_scenarios_68_and_69_load_allowlisted_synthetic_workorders() -> None:
    couchdb_dir = Path(loader.__file__).parent
    allowlisted = set(
        (couchdb_dir / ".allowed_datafiles").read_text(encoding="utf-8").splitlines()
    )
    workorder_cfg = loader.collection_config("workorder")

    for scenario_id in ("68", "69"):
        scenario_dir = couchdb_dir / "scenarios_data" / f"scenario_{scenario_id}"
        manifest = json.loads(
            (scenario_dir / "manifest.json").read_text(encoding="utf-8")
        )
        base_path = f"src/couchdb/scenarios_data/scenario_{scenario_id}"
        assert {
            f"{base_path}/manifest.json",
            f"{base_path}/work_order/workorders.csv",
        } <= allowlisted

        workorders = loader._collect_docs(
            "workorder",
            manifest["workorder"],
            workorder_cfg,
            base_dir=str(scenario_dir),
        )

        assert len(workorders) == 2
        assert {row["wonum"] for row in workorders} == {
            f"{scenario_id}001",
            f"{scenario_id}002",
        }
        assert {row["assetnum"] for row in workorders} == {
            f"PMP-SYN-{scenario_id.zfill(3)}"
        }
        assert {row["status"] for row in workorders} == {"WAPPR"}
        assert {row["type"] for row in workorders} == {"workorder"}


def test_scenario_67_manifest_loads_synthetic_electrical_and_workorder_fixtures() -> (
    None
):
    scenario_dir = Path(loader.__file__).parent / "scenarios_data" / "scenario_67"
    manifest = json.loads((scenario_dir / "manifest.json").read_text(encoding="utf-8"))
    allowlisted = set(
        (Path(loader.__file__).parent / ".allowed_datafiles")
        .read_text(encoding="utf-8")
        .splitlines()
    )

    assert {
        "src/couchdb/scenarios_data/scenario_67/manifest.json",
        "src/couchdb/scenarios_data/scenario_67/electrical_test/reports.json",
        "src/couchdb/scenarios_data/scenario_67/work_order/workorders.csv",
    } <= allowlisted

    electrical_cfg = loader.collection_config("electrical_test")
    electrical_docs = loader._collect_docs(
        "electrical_test",
        manifest["electrical_test"],
        electrical_cfg,
        base_dir=str(scenario_dir),
    )
    report = loader._normalise(
        electrical_docs[0], "electrical_test", electrical_cfg, transform=None
    )

    assert electrical_cfg["format"] == "json"
    assert electrical_cfg["primary_key"] == ["report_id"]
    assert ["type", "asset_id", "synthetic"] in electrical_cfg["indexes"]
    assert report["_id"] == "electrical_test:ELT-SYN-014-001"
    assert report["type"] == "electrical_test_report"
    assert report["dataset"] == "electrical_test"
    assert report["synthetic"] is True
    assert len(report["phase_measurements"]) == 3

    workorder_cfg = loader.collection_config("workorder")
    workorders = loader._collect_docs(
        "workorder",
        manifest["workorder"],
        workorder_cfg,
        base_dir=str(scenario_dir),
    )

    assert len(workorders) == 1
    assert workorders[0]["assetnum"] == "TX-SYN-014"
    assert workorders[0]["status"] == "WAPPR"
    assert workorders[0]["worktype"] == "PM"
    assert "winding-resistance test" in workorders[0]["description"]
