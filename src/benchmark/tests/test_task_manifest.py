import hashlib
import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark import scenario_suite_runner as runner
from benchmark.task_manifest import MANIFEST_FILENAME, fingerprints


@pytest.fixture
def batch(tmp_path, monkeypatch):
    scenario = tmp_path / "scenario_11"
    scenario.mkdir()
    (scenario / "question.txt").write_text("Question?")
    (scenario / "groundtruth.txt").write_text("First answer")
    ids = tmp_path / "ids.txt"
    ids.write_text("11")
    output = tmp_path / "traces" / "direct_llm" / "test-model"
    manifest = output / MANIFEST_FILENAME
    trace = output / "direct_llm_11.json"
    agents = []
    evaluations = []
    scorers = []

    def subprocess_run(cmd, **kwargs):
        if "direct-llm-agent" in cmd:
            agents.append(cmd[-1])
            destination = Path(kwargs["env"]["AGENT_TRAJECTORY_DIR"])
            run_id = cmd[cmd.index("--run-id") + 1]
            (destination / f"{run_id}.json").write_text(json.dumps({"answer": cmd[-1]}))
        if "evaluate" in cmd:
            directory = Path(cmd[cmd.index("--trajectories") + 1])
            scorers.append(cmd[cmd.index("--scorer-default") + 1])
            evaluations.append(
                {p.name: p.read_bytes() for p in directory.rglob("*.json")}
            )

    monkeypatch.setattr(runner.subprocess, "run", subprocess_run)

    def run(*flags):
        argv = [
            "scenario_suite_runner",
            "--scenario-root",
            str(tmp_path),
            "--scenario-ids",
            str(ids),
            "--trajectory-root",
            str(tmp_path / "traces"),
            "--reports-root",
            str(tmp_path / "reports"),
            "--model-id",
            "test-model",
            *flags,
        ]
        monkeypatch.setattr(sys, "argv", argv)
        runner.main()

    return SimpleNamespace(
        run=run,
        scenario=scenario,
        manifest=manifest,
        trace=trace,
        agents=agents,
        evaluations=evaluations,
        scorers=scorers,
        entry=lambda: json.loads(manifest.read_bytes())["scenarios"]["11"],
    )


def test_default_skip_uses_existence_only(batch):
    batch.run()
    batch.trace.write_text("changed")
    (batch.scenario / "question.txt").unlink()
    batch.run("--skip-existing")
    assert len(batch.agents) == 1
    assert not batch.manifest.exists()


def test_manifest_round_trip(batch):
    batch.run("--task-manifest")
    original = batch.manifest.read_bytes()
    entry = batch.entry()
    assert json.loads(original)["schema_version"] == 1
    assert entry["trajectory_file"] == batch.trace.name
    assert (
        entry["trajectory_sha256"]
        == hashlib.sha256(batch.trace.read_bytes()).hexdigest()
    )
    assert datetime.fromisoformat(entry["recorded_at"]).tzinfo is not None
    for key in ("input_sha256", "rubric_sha256"):
        assert len(bytes.fromhex(entry[key])) == 32
    batch.run("--task-manifest", "--skip-existing")
    assert len(batch.agents) == 1
    assert batch.manifest.read_bytes() == original
    assert batch.evaluations == [{batch.trace.name: batch.trace.read_bytes()}] * 2


@pytest.mark.parametrize("name", ["question.txt", "nested/data.csv"])
def test_input_change_reruns_agent(batch, name):
    batch.run("--task-manifest")
    original = batch.entry()
    data = batch.scenario / name
    data.parent.mkdir(exist_ok=True)
    data.write_text("changed")
    batch.run("--task-manifest", "--skip-existing")
    assert len(batch.agents) == 2
    assert batch.entry()["input_sha256"] != original["input_sha256"]


@pytest.mark.parametrize(
    "name", ["groundtruth.txt", "rubric.json", "groundtruth_eval.json"]
)
def test_rubric_only_change_waits_for_evaluation(batch, name, monkeypatch, capsys):
    batch.run("--task-manifest")
    original = batch.entry()
    (batch.scenario / name).write_text('"updated"')
    flags = ("--task-manifest", "--skip-existing")
    batch.run(*flags, "--no-evaluate")
    assert batch.entry() == original
    assert len(batch.evaluations) == 1
    assert "keeping trace for re-scoring" in capsys.readouterr().out
    with monkeypatch.context() as patch:

        def fail(**kwargs):
            raise RuntimeError("evaluation failed")

        patch.setattr(runner, "run_evaluation", fail)
        with pytest.raises(RuntimeError, match="evaluation failed"):
            batch.run(*flags)
    assert batch.entry() == original
    batch.run(*flags)
    updated = batch.entry()
    assert updated["rubric_sha256"] != original["rubric_sha256"]
    assert updated == {**original, "rubric_sha256": updated["rubric_sha256"]}
    assert len(batch.agents) == 1
    assert batch.evaluations == [{batch.trace.name: batch.trace.read_bytes()}] * 2


@pytest.mark.parametrize(
    "damage", ["trace", "missing", "entry", "invalid JSON", "unknown version"]
)
def test_unverified_cache_reruns(batch, damage):
    batch.run("--task-manifest")
    metadata = json.loads(batch.manifest.read_bytes())
    if damage == "trace":
        batch.trace.write_text("modified")
    elif damage == "invalid JSON":
        batch.manifest.write_text("[")
    else:
        if damage == "missing":
            metadata["scenarios"].clear()
        elif damage == "entry":
            del metadata["scenarios"]["11"]["rubric_sha256"]
        else:
            metadata["schema_version"] = 2
        batch.manifest.write_text(json.dumps(metadata))
    batch.run("--task-manifest", "--skip-existing")
    assert len(batch.agents) == 2
    assert (
        batch.entry()["trajectory_sha256"]
        == hashlib.sha256(batch.trace.read_bytes()).hexdigest()
    )


def test_dry_run_is_read_only(batch):
    flags = ("--task-manifest", "--skip-existing")
    batch.run(*flags, "--dry-run")
    assert not batch.manifest.parent.exists()
    batch.run(*flags)
    original = batch.manifest.read_bytes()
    (batch.scenario / "groundtruth.txt").unlink()
    batch.run(*flags, "--dry-run")
    (batch.scenario / "question.txt").write_text("new task")
    batch.run(*flags, "--dry-run")
    assert batch.manifest.read_bytes() == original
    assert len(batch.agents) == 1


@pytest.mark.parametrize("partial_output", [False, True])
def test_failed_rerun_never_certifies_old_or_partial_output(
    batch, monkeypatch, partial_output
):
    batch.run("--task-manifest")
    original = batch.entry()
    trace = batch.trace.read_bytes()
    (batch.scenario / "question.txt").write_text("new task")

    def failed_agent(trajectory_dir, **kwargs):
        if partial_output:
            (trajectory_dir / batch.trace.name).write_text("partial")
            raise RuntimeError("agent failed")
        # A successful subprocess can still fail to persist its output.

    monkeypatch.setattr(runner, "run_agent_for_scenario", failed_agent)
    batch.run("--task-manifest", "--skip-existing", "--continue-on-error")
    assert batch.entry() == original
    assert batch.trace.read_bytes() == trace
    assert batch.evaluations[-1] == {}


def test_fingerprints_independent_of_creation_order(tmp_path):
    method = runner.MethodConfig("runner", "command", "model")
    hashes = []
    for index, names in enumerate([["a", "b"], ["b", "a"]]):
        directory = tmp_path / str(index)
        directory.mkdir()
        for name in names:
            (directory / name).write_text(name)
        hashes.append(fingerprints(directory, method))
    assert hashes[0] == hashes[1]
    assert hashes[0][1] is None
    for change in (
        {"extra_args": ("--flag",)},
        {"model_id": "other"},
        {"agent_name": "other"},
    ):
        assert fingerprints(directory, replace(method, **change))[0] != hashes[0][0]


def test_model_ids_sharing_output_directory_invalidate_cache(batch):
    batch.run("--task-manifest")
    original = batch.entry()["input_sha256"]
    batch.run("--task-manifest", "--skip-existing", "--model-id", "test/model")
    assert len(batch.agents) == 2
    assert batch.entry()["input_sha256"] != original


def test_first_failure_continues_and_records_only_success(batch, monkeypatch):
    root = batch.scenario.parent
    (root / "ids.txt").write_text("11\n12")
    second = root / "scenario_12"
    second.mkdir()
    (second / "question.txt").write_text("Second question")
    original_agent = runner.run_agent_for_scenario

    def agent(**kwargs):
        if kwargs["scenario_id"] == "11":
            raise RuntimeError("agent failed")
        original_agent(**kwargs)

    monkeypatch.setattr(runner, "run_agent_for_scenario", agent)
    batch.run("--task-manifest", "--continue-on-error")
    entries = json.loads(batch.manifest.read_bytes())["scenarios"]
    assert set(entries) == {"12"}
    assert entries["12"]["rubric_sha256"] is None
    assert set(batch.evaluations[-1]) == {"direct_llm_12.json"}


def test_scorer_default_change_rescores_without_rerunning_agent(batch, capsys):
    batch.run("--task-manifest")
    original = batch.entry()
    batch.run(
        "--task-manifest",
        "--skip-existing",
        "--scorer-default",
        "history_evidence",
    )
    updated = batch.entry()
    assert len(batch.agents) == 1
    assert batch.scorers == ["static_json", "history_evidence"]
    assert updated["input_sha256"] == original["input_sha256"]
    assert updated["rubric_sha256"] != original["rubric_sha256"]
    assert "keeping trace for re-scoring" in capsys.readouterr().out


def test_manifest_is_invisible_to_recursive_json_trajectory_scan(batch):
    batch.run("--task-manifest")
    assert batch.manifest.exists()
    trace_root = batch.trace.parents[2]
    assert [p.name for p in batch.trace.parent.rglob("*.json")] == [batch.trace.name]
    assert [p.name for p in trace_root.rglob("*.json")] == [batch.trace.name]
