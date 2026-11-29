"""The fit, grade and calibration command lines on another asset than the default (CausalDiagnosis/docs/adding-a-dataset.md, step 4),
here the tiny asset of the asset layer: each command takes --asset-id, reads the recordings that the profile names and
writes only the files it is given, and a command of another asset refuses the files of the default asset. No value of a
fit, a grade or the report is checked."""
import json
from pathlib import Path

import pytest

from CausalDiagnosis.datasets.dataset_loader.evidence_source import block_cap, segment_length
from CausalDiagnosis.datasets.tests.conftest import tiny, tiny_data, write_recordings  # noqa: F401
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.offline import calibration_report as calibration, fit_models as fit, diagnosability_grade as grade
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.asset_view import asset_view, development_blocks, recorded_blocks


@pytest.fixture
def tiny_cycles(tmp_path, tiny, monkeypatch):
    """The tiny recordings, named by the environment variable of the tiny profile as a porting user names theirs."""
    path = write_recordings(tmp_path / "tiny_cycles.jsonl", tiny)
    monkeypatch.setenv(tiny.records["data_env"], str(path))
    return path


def test_the_three_command_lines_fit_grade_and_report_the_tiny_asset(tmp_path, tiny, tiny_cycles):
    models, grades, reports = tmp_path / "models.json", tmp_path / "grades.json", tmp_path / "reports"
    fit.main(["--asset-id", tiny.asset_id, "--resamples", "20", "--out", str(models)])
    assert json.loads(models.read_text(encoding="utf-8"))["space"]["components"] == list(tiny.components)
    grade.main(["--asset-id", tiny.asset_id, "--models", str(models), "--rollouts", "1", "--samples", "8", "--out", str(grades)])
    table = next(iter(json.loads(grades.read_text(encoding="utf-8"))["tables"].values()))
    assert len(table["grades"]) == len(tiny.combinations())
    calibration.main(["--asset-id", tiny.asset_id, "--models", str(models), "--readings", "2", "--rollouts", "1", "--out", str(reports)])
    report, = reports.glob("calibration_*.md")
    view = asset_view(tiny.asset_id)
    development = calibration.starts_of(view, recorded_blocks(view, tiny_cycles)[0], "development")
    assert f"the {len(development)} combinations of the start set development" in report.read_text(encoding="utf-8")


@pytest.mark.parametrize("command, given, kept", [
    (fit.main, [], "--out"),
    (grade.main, ["--out", "grades.json"], "--models"),
    (calibration.main, ["--models", "models.json"], "--out"),
], ids=("fit", "grade", "calibration"))
def test_another_asset_refuses_the_files_of_the_default_asset(tiny, capsys, command, given, kept):
    with pytest.raises(SystemExit):
        command(["--asset-id", tiny.asset_id, *given])
    assert f"needs its own {kept}," in capsys.readouterr().err


# the file options of each command line that keep a default file, with that file as the module holds it at the call
FILE_OPTIONS = {fit.main: {"--out": lambda: fit.MODELS_PATH},
                grade.main: {"--models": lambda: fit.MODELS_PATH, "--out": lambda: grade.GRADES_PATH},
                calibration.main: {"--models": lambda: fit.MODELS_PATH, "--out": lambda: calibration.RESULTS_DIR}}
NAMED_DEFAULTS = [(command, option) for command, options in FILE_OPTIONS.items() for option in options]


def through_its_parent(path):
    """The same file named through the parent of its folder, a path that equals the default file once resolved."""
    path = Path(path)
    return path.parent / ".." / path.parent.name / path.name


# the first step of each command line after the refusal of its file options, which a refused command never reaches
WORK = {fit.main: (fit, "write_models"), grade.main: (grade, "default_rules"), calibration.main: (calibration, "run")}


class PastTheRefusal(Exception):
    """A command of another asset that went on past the refusal of its file options, toward the default file."""


@pytest.mark.parametrize("named", [None, Path, through_its_parent], ids=("omitted", "as_it_is", "through_its_parent"))
@pytest.mark.parametrize("command, option", NAMED_DEFAULTS, ids=[f"{command.__module__.rsplit('.', 1)[1]}{option}" for command, option in NAMED_DEFAULTS])
def test_another_asset_refuses_a_default_file_it_names_as_one_it_omits(tiny, tmp_path, capsys, monkeypatch, command, option, named):
    """A command of another asset that names the default file of an option, as it is or through another path, is refused as the
    command that omits the option is (named None), while every other file option names a file of the test. A command that is
    not refused stops at its first step with PastTheRefusal, so it never reads or writes the default file."""
    module, step = WORK[command]

    def past(*args, **kwargs):
        raise PastTheRefusal(f"{module.__name__} went on to {step} with {option} {'omitted' if named is None else 'named'}")
    monkeypatch.setattr(module, step, past)
    others = [part for other in FILE_OPTIONS[command] if other != option for part in (other, str(tmp_path / other.strip("-")))]
    given = [] if named is None else [option, str(named(FILE_OPTIONS[command][option]()))]
    with pytest.raises(SystemExit):
        command(["--asset-id", tiny.asset_id, *others, *given])
    assert f"needs its own {option}," in capsys.readouterr().err


def test_the_window_of_the_fits_is_the_segment_of_the_shortest_recorded_block_a_test_block_included(tiny, tiny_cycles, monkeypatch):
    """The cap of the fits comes from every recorded block, as the source of the environment serves them, and not from the
    development blocks that choose the form: a test combination whose block is cut to six stable recordings, shorter than
    every development block, gives the choice of the form the window of three and the choice of the grouping that window and
    served segments of three. The fit stops when the grouping is asked, since the window is all that this test reads."""
    view = asset_view(tiny.asset_id)
    blocks, records = recorded_blocks(view, tiny_cycles)
    development = set(development_blocks(view, blocks))
    cut = min(h for h in blocks if h not in development)
    shorter = {**blocks, cut: blocks[cut][:6]}
    assert block_cap({h: shorter[h] for h in development}) > 6 and block_cap(shorter) == 6
    seen, model_forms = {}, fit.model_forms

    class Asked(Exception):
        pass

    def forms(space, blocks, development, fold_of, window):
        seen["form"] = window
        return model_forms(space, blocks, development, fold_of, window)

    def groupings(recorded, forms, development, view, segments, multiple):
        seen["grouping"] = (recorded.window, {len(segment) for segment in segments})
        raise Asked

    monkeypatch.setattr(fit, "recorded_blocks", lambda view, facts_path=None: (shorter, records))
    monkeypatch.setattr(fit, "model_forms", forms)
    monkeypatch.setattr(fit, "select_groupings", groupings)
    with pytest.raises(Asked):
        fit.fit(tiny_cycles, resamples=20, asset_id=tiny.asset_id)
    window = segment_length(block_cap(shorter))
    assert window == 3 and seen == {"form": window, "grouping": (window, {window})}


def test_without_readings_a_rollout_of_the_calibration_report_reads_one_segment_of_the_shortest_block(tmp_path, tiny, tiny_cycles, monkeypatch):
    """Without --readings a rollout of the calibration report reads at most the recordings of one segment of the shortest
    recorded block, here a test combination cut to six stable recordings, so three, while the development blocks that the
    report draws from hold more."""
    view = asset_view(tiny.asset_id)
    blocks, records = recorded_blocks(view, tiny_cycles)
    development = set(development_blocks(view, blocks))
    cut = min(h for h in blocks if h not in development)
    shorter = {**blocks, cut: blocks[cut][:6]}
    assert block_cap({h: shorter[h] for h in development}) > 6 and segment_length(block_cap(shorter)) == 3
    models, reports = tmp_path / "models.json", tmp_path / "reports"
    fit.main(["--asset-id", tiny.asset_id, "--resamples", "20", "--out", str(models)])
    monkeypatch.setattr(calibration, "recorded_blocks", lambda view, facts_path=None: (shorter, records))
    calibration.main(["--asset-id", tiny.asset_id, "--models", str(models), "--rollouts", "1", "--out", str(reports)])
    report, = reports.glob("calibration_*.md")
    assert f"up to {segment_length(block_cap(shorter))} distinct cycles per rollout" in report.read_text(encoding="utf-8")


def test_ensure_models_fits_the_asset_it_is_asked_for(tmp_path, tiny, tiny_cycles):
    """ensure_models fits the models file of the asset it is told, on the data file that the profile of that asset names, and
    leaves the file as it is once it is current, so that a port keeps a models file of its own."""
    path = tmp_path / "models.json"
    fit.ensure_models(path, asset_id=tiny.asset_id)
    first = path.read_bytes()
    stored = json.loads(first)
    assert stored["space"]["components"] == list(tiny.components) and stored["facts_sha256"] == fit.facts_sha256(tiny_cycles)
    fit.ensure_models(path, asset_id=tiny.asset_id)
    assert path.read_bytes() == first


def test_the_calibration_report_reads_the_development_starts_unless_asked_for_all(tmp_path, tiny, tiny_cycles, monkeypatch):
    """The calibration report scores the development blocks of the asset by default and every recorded combination with
    --starts all, so a report rests on no combination of the test set unless it is asked to."""
    view = asset_view(tiny.asset_id)
    blocks, _records = recorded_blocks(view, tiny_cycles)
    development = set(development_blocks(view, blocks))
    assert development and set(blocks) - development
    assert calibration.starts_of(view, blocks, "development") == [h for h in view.combinations if h in development]
    assert calibration.starts_of(view, blocks, "all") == [h for h in view.combinations if h in blocks]
    models = tmp_path / "models.json"
    fit.main(["--asset-id", tiny.asset_id, "--resamples", "20", "--out", str(models)])
    scored, evaluate = [], calibration.evaluate
    monkeypatch.setattr(calibration, "evaluate", lambda *args, starts=None, **options: scored.append(starts) or evaluate(*args, starts=starts, **options))
    for starts in ([], ["--starts", "all"]):
        out = tmp_path / ("all" if starts else "default")
        calibration.main(["--asset-id", tiny.asset_id, "--models", str(models), *starts, "--readings", "2", "--rollouts", "1", "--out", str(out)])
    assert scored == [development, set(blocks)]
