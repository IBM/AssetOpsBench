"""Use agent-eval-pipeline to stage and archive offline AssetOpsBench traces."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pack_gate
import run_blind_eval

from evaluation import Evaluator


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def replay(output: Path) -> dict:
    example = Path(__file__).resolve().parent
    pack = example / "pack"
    freeze_path = example / "freeze.json"
    if pack_gate.verify_freeze_pack(pack, freeze_path):
        raise ValueError("The frozen replay pack was modified.")
    freeze = read_json(freeze_path)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    trajectories = output / "trajectories"
    trajectories.mkdir()
    allowed_inputs = {"task/task.md", "reference_files/history_request.json"}
    records = {
        row["run_id"]: row
        for row in map(
            json.loads, (pack / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }

    archives = output / "runs" / "replay"

    def playback(*, workdir, model, **_):
        visible = {
            p.relative_to(workdir).as_posix() for p in workdir.rglob("*") if p.is_file()
        }
        if visible != allowed_inputs:
            raise ValueError(f"Unexpected staged files: {visible}")
        saved = records[model]
        # Capture the synthetic tool record outside the model workspace.
        evidence = {key: value for key, value in saved.items() if key != "answer"}
        write_json(archives / model / "trajectory.json", evidence)
        (workdir / "output" / "answer.json").write_text(
            saved["answer"], encoding="utf-8"
        )
        return {"returncode": 0, "model": model, "token_usage": {}}

    with (
        TemporaryDirectory(prefix="aob-blind-replay-") as stage,
        patch.object(run_blind_eval.openai_compat_agent, "run_agent_session", playback),
    ):
        for label, saved in records.items():
            meta = run_blind_eval.run_one_model(
                {"label": label, "engine": "openai_compat", "model": label},
                pack,
                freeze,
                "replay",
                output / "runs",
                Path(stage),
                10,
                1,
            )
            if meta["returncode"] != 0:
                raise RuntimeError(f"Replay failed for {label}: {meta['error']}")
            archive = archives / label
            record = read_json(archive / "trajectory.json")
            record["answer"] = (archive / "workspace/output/answer.json").read_text(
                encoding="utf-8"
            )
            if record != saved:
                raise ValueError(f"Archive differs from fixture: {label}")
            write_json(trajectories / f"{label}.json", record)

    if pack_gate.verify_freeze_pack(pack, freeze_path):
        raise ValueError("The frozen replay pack was modified during the replay.")
    inputs = {
        "trajectories_path": trajectories,
        "scenarios_paths": [pack / "ground_truth/scenario.json"],
    }
    baseline = Evaluator(default_scorer="static_json").evaluate(**inputs)
    updated = Evaluator(default_scorer="history_evidence").evaluate(**inputs)
    original = {row.run_id: row.score.passed for row in baseline.results}
    report = {
        row.run_id: {
            "pipeline_and_original_grader": original[row.run_id],
            "pipeline_and_telemetry_grader": row.score.passed,
            "reason": row.score.rationale,
            "attempts": row.score.details["attempt_results"],
        }
        for row in updated.results
    }
    write_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.output), indent=2))
