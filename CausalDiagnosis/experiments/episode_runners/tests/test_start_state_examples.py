"""The worked examples of a start state in the texts of the tree name no combination of the test set of the rig: the help of
--start-state, the docstrings that show a start, the lines of the page of the cluster jobs that show the option and every Markdown
page that an upload ships."""
import inspect
import re
from pathlib import Path

import pytest

from CausalDiagnosis.datasets.dataset_loader.profile_registry import get_profile
from CausalDiagnosis.datasets.hyd_1.hyd_1_tables import default_facts_path
from CausalDiagnosis.datasets.splits.development_split import starts_of_test_set
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.episode_config import DEFAULT_ASSET
from CausalDiagnosis.episode_viewer.walkthrough import formatting
from CausalDiagnosis.experiments.episode_runners import run_episodes
from CausalDiagnosis.experiments.episode_runners.run_configuration import load_world
from CausalDiagnosis.experiments.run_verification.upload_manifest import shipped
from CausalDiagnosis.utils.paths import CLUSTER_JOBS, ROOT

if not Path(default_facts_path()).exists():
    pytest.skip("no data file in this clone, as ASSETS_WITHOUT_DATA=1 states", allow_module_level=True)


def _help_of_the_option():
    return run_episodes.build_parser()._option_string_actions["--start-state"].help


def _lines_naming_the_option(page):
    return "\n".join(line for line in page.read_text(encoding="utf-8").splitlines() if "--start-state" in line)


# the texts that show a start, by name: the help of the option, the page of the cluster jobs and the docstrings of the two forms of
# the levels of a combination that the walkthrough prints and of the reader of the option
SOURCES = {
    "the help of --start-state": _help_of_the_option,
    "the page of the cluster jobs": lambda: _lines_naming_the_option(CLUSTER_JOBS / "README.md"),
    "start_state_of": lambda: inspect.getdoc(run_episodes.planned_episodes.start_state_of),
    "short_levels": lambda: inspect.getdoc(formatting.short_levels),
    "long_levels": lambda: inspect.getdoc(formatting.long_levels),
}


@pytest.fixture(scope="module")
def rig():
    """(the combinations of the test set, the components in the order that a combination lists its levels)."""
    _facts, _cycles, blocks = load_world()
    profile = get_profile(DEFAULT_ASSET)
    return starts_of_test_set(profile, set(blocks)), list(profile.components)


def _spellings(combination, components):
    """The five ways that the texts of the tree write a combination: its levels joined by /, as a tuple, by component, and as the
    entries of a JSON or Python dict by component, with double or single quotes."""
    levels = [str(level) for level in combination]
    return ["/".join(levels), "(" + ", ".join(levels) + ")", ", ".join(f"{c} {level}" for c, level in zip(components, levels)),
            ", ".join(f'"{c}": {level}' for c, level in zip(components, levels)),
            ", ".join(f"'{c}': {level}" for c, level in zip(components, levels))]


def _named(text, starts, components):
    """The combinations of starts that the text writes in one of those ways, whole and not as the part of a longer number or word."""
    return [c for c in starts if any(re.search(rf"(?<![\w/]){re.escape(s)}(?![\w/])", text) for s in _spellings(c, components))]


@pytest.mark.parametrize("source", SOURCES)
def test_a_text_that_shows_a_start_names_no_combination_of_the_test_set(source, rig):
    starts, components = rig
    text = SOURCES[source]()
    assert text and text.strip(), f"{source} was not read"
    assert _named(text, starts, components) == []


def test_the_scan_finds_every_way_that_a_text_writes_a_combination_of_the_test_set(rig):
    starts, components = rig
    for spelling in _spellings(starts[0], components):
        assert _named(f"for example {spelling}.", starts, components) == [starts[0]], spelling


def test_no_page_that_an_upload_ships_names_a_combination_of_the_test_set(rig):
    starts, components = rig
    pages = [name for name in shipped(ROOT) if name.endswith(".md")]
    assert pages, "no Markdown page was read"
    named = {name: found for name in pages if (found := _named((ROOT / name).read_text(encoding="utf-8"), starts, components))}
    assert named == {}
