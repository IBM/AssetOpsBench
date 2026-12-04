import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from couchdb import loader
from couchdb.init_data import _resolve_manifest


def test_chiller_work_order_evidence_windows() -> None:
    manifest, directory = _resolve_manifest(91001)
    answer = json.loads((Path(directory) / "groundtruth.txt").read_text())
    docs = {
        key: loader._collect_docs(key, source, loader.collection_config(key), directory)
        for key, source in manifest.items()
    }

    (order,) = [
        row
        for row in docs["workorder"]
        if row["siteid"] == "MAIN"
        and row["status"] == "WAPPR"
        and "chiller" in row["description"].casefold()
    ]
    (asset,) = [row for row in docs["asset"] if row["location"] == order["location"]]
    (sensor,) = [
        name
        for name in asset["sensors"]
        if name.casefold() in order["description"].casefold()
    ]
    times = []
    for row in docs["iot"]:
        if row["asset_id"] == asset["assetnum"] and row.get(sensor) is not None:
            time = datetime.fromisoformat(row["timestamp"])
            times.append(time if time.tzinfo else time.replace(tzinfo=UTC))

    assert answer["work_order"] == order["wonum"]
    assert answer["sensor"] == sensor
    cutoffs = {
        "at_report": datetime.fromisoformat(order["reportdate"]),
        "at_follow_up": datetime(2020, 6, 2, tzinfo=UTC),
    }
    for review, cutoff in cutoffs.items():
        count = sum(cutoff - timedelta(days=1) < t <= cutoff for t in times)
        assert answer[review] == {"readings": count, "evidence_available": count > 0}
