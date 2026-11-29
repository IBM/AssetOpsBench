"""The source of every training number: each leaf key of the registered training file of every asset,
configs/training/<asset_id>/rft.json, stands in a row of the tables of the section "Training in the environment" of
CausalDiagnosis/docs/experiments.md, and that row holds one verdict. The keys are read from the files, so a key added to a file
without its row fails here, and so does a row removed from the page or a row without its verdict."""
import json
import re

from CausalDiagnosis.experiments.table_definitions.training_variants import CONFIG_NAME, TRAINING_DIR
from CausalDiagnosis.utils.paths import ROOT

PAGE = ROOT / "CausalDiagnosis" / "docs" / "experiments.md"
SECTION = "## Training in the environment"
# the verdicts that the section defines for a row, and the mark of a key that holds no number
VERDICTS = ("SOURCE", "OTHER ROLE", "DEFAULT", "OWN", "not a number")


def leaf_keys(config, prefix=""):
    """The dotted names of the leaves of a registered file, in its order, a nested block named by its key and a dot."""
    for key, value in config.items():
        if isinstance(value, dict):
            yield from leaf_keys(value, f"{prefix}{key}.")
        else:
            yield prefix + key


def verdict_rows(page_text):
    """{line number: cells} of every table row of the section that holds a verdict as one of its cells."""
    lines = page_text.splitlines()
    start = lines.index(SECTION)
    end = next((n for n in range(start + 1, len(lines)) if lines[n].startswith("## ")), len(lines))
    rows = {}
    for n in range(start, end):
        cells = [cell.strip() for cell in lines[n].strip().strip("|").split("|")] if lines[n].startswith("|") else []
        if any(cell in VERDICTS for cell in cells):
            rows[n] = cells
    return rows


def row_keys(cells):
    """The keys that a row names: the names in backticks of its first cell."""
    return re.findall(r"`([^`]+)`", cells[0])


def missing(config, page_text):
    """The leaf keys of a registered file that no row of the section names beside a verdict, in the order of the file."""
    named = {key for cells in verdict_rows(page_text).values() for key in row_keys(cells)}
    return [key for key in leaf_keys(config) if key not in named]


def registered_files():
    """{asset folder: its registered training file} of every asset under configs/training/."""
    return {path.parent.name: path for path in sorted(TRAINING_DIR.glob(f"*/{CONFIG_NAME}"))}


def _config(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _page():
    return PAGE.read_text(encoding="utf-8")


def _unnamed_key(page_text, config):
    """A key name that the page and the file do not hold."""
    taken = page_text + json.dumps(config)
    return next(name for name in (f"unlisted_{n}" for n in range(1000)) if name not in taken)


def _blocks(config, prefix=""):
    """(dotted prefix, block) of the file itself and of every nested block, where a key can be added."""
    yield prefix, config
    for key, value in config.items():
        if isinstance(value, dict):
            yield from _blocks(value, f"{prefix}{key}.")


def test_every_leaf_key_of_every_registered_training_file_has_a_row_with_its_verdict():
    files = registered_files()
    assert files  # the check reads at least one registered file
    page = _page()
    assert {asset: missing(_config(path), page) for asset, path in files.items()} == {asset: [] for asset in files}


def test_a_copy_of_a_registered_file_with_one_more_key_fails_the_same_check(tmp_path):
    page = _page()
    for asset, path in registered_files().items():
        config = _config(path)
        name = _unnamed_key(page, config)
        for prefix, _block in list(_blocks(config)):
            copy = _config(path)
            target = copy
            for part in filter(None, prefix.split(".")):
                target = target[part]
            target[name] = 0
            copied = tmp_path / asset / CONFIG_NAME
            copied.parent.mkdir(exist_ok=True)
            copied.write_text(json.dumps(copy), encoding="utf-8")
            assert missing(_config(copied), page) == [prefix + name], (asset, prefix)


def test_a_row_removed_or_left_without_its_verdict_leaves_the_keys_of_that_row_missing():
    page = _page()
    lines = page.splitlines()
    rows = verdict_rows(page)
    for asset, path in registered_files().items():
        config = _config(path)
        for key in leaf_keys(config):
            naming = {n: cells for n, cells in rows.items() if key in row_keys(cells)}
            named_with_it = {other for cells in naming.values() for other in row_keys(cells)}
            removed = "\n".join(line for n, line in enumerate(lines) if n not in naming)
            unjudged = "\n".join("| " + " | ".join("" if cell in VERDICTS else cell for cell in naming[n]) + " |" if n in naming else line
                                  for n, line in enumerate(lines))
            for changed in (removed, unjudged):
                gone = missing(config, changed)
                assert key in gone and set(gone) <= named_with_it, (asset, key, gone)
