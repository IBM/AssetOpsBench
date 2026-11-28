"""Shared code names no dataset (CausalDiagnosis/docs/general-agent-tasks.md, tasks 4 and 5): the asset ids, the component names
and the channel names of every asset under CausalDiagnosis/datasets/, read from the asset files, stand as a word in no source
file of the packages plan and working_memory of the general agent outside their tests. The words come from the asset files, so
the next asset is covered without an edit."""
import json
import re
from pathlib import Path

from CausalDiagnosis.datasets.dataset_loader.dataset_packages import ASSET_FILE
from CausalDiagnosis.utils.paths import DATASETS

PACKAGE = Path(__file__).resolve().parents[1]
FOLDERS = ("plan", "working_memory")


def asset_files():
    """The asset file of every asset folder of CausalDiagnosis/datasets, read from the folder itself, so that a made-up asset
    that another test mounts on the search path of the package joins no word."""
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(DATASETS.glob(f"*/{ASSET_FILE}"))]


def dataset_words():
    """{asset id, component, channel} of every asset file under CausalDiagnosis/datasets."""
    words = set()
    for data in asset_files():
        words |= {data["asset_id"], *data["components"], *data["channels"]}
    return words


def sources():
    """The source files of the two packages, their tests left out."""
    return [path for folder in FOLDERS for path in sorted((PACKAGE / folder).rglob("*.py"))
            if "tests" not in path.relative_to(PACKAGE).parts]


def hits(paths, words):
    """(file, line, word) of every whole word of words in the files, in any letter case."""
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(words, key=len, reverse=True))) + r")(?!\w)", re.IGNORECASE)
    return [(path.name, number, match.group(0)) for path in paths
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) for match in pattern.finditer(line)]


def test_no_source_file_of_the_plan_and_working_memory_packages_names_an_asset_a_component_or_a_channel(tmp_path):
    """No source file of the two packages holds an asset id, a component name or a channel name of an asset as a word. The
    control: a component name planted in a comment of a copy of one of the files is found, with its file and line."""
    words, files = dataset_words(), sources()
    assert words and files
    assert hits(files, words) == []
    component = asset_files()[0]["components"][0]
    planted = tmp_path / files[0].name
    text = files[0].read_text(encoding="utf-8")
    planted.write_text(f"{text}# {component}\n", encoding="utf-8")
    assert hits([planted], words) == [(planted.name, len(text.splitlines()) + 1, component)]
