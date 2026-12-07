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


def test_scenario_3_groundtruth_matches_non_null_sensor_series() -> None:
    scenario_dir = Path(loader.__file__).parent / "scenarios_data" / "scenario_3"
    groundtruth = json.loads(
        (scenario_dir / "groundtruth.txt").read_text(encoding="utf-8")
    )

    iot_docs = loader._collect_docs(
        "iot",
        "shared/iot/chiller_6.json",
        loader.collection_config("iot"),
        base_dir=str(scenario_dir),
    )

    sensor = groundtruth["sensor"]
    series_timestamps = sorted(
        doc["timestamp"]
        for doc in iot_docs
        if doc.get("asset_id") == groundtruth["asset"] and doc.get(sensor) is not None
    )

    assert len(series_timestamps) == groundtruth["observations"]
    assert series_timestamps[0] == groundtruth["start"]
    assert series_timestamps[-1] == groundtruth["end"]
