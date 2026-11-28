"""The raw download of the episode explorer: the files of one episode folder in full, for a person who wants the JSON itself.

episode_files is the one decision of what a download may carry, and the bundle, the download of one file and the exported page all
read it. No route reads a symbolic link, a name that starts with a dot, a name the run ledger leaves out (the private launch file,
a lock file, bytecode, a file of Finder) or a launcher of a tool server (*_server.py), which names the hidden start, with the hidden
option or without. A file that the page shows (data.is_public_episode_file) goes to every download. Every other file, the folder
hidden/ among them, goes only to an explorer started with the hidden option, since a file that no list names stays on the hidden
side, as data.py keeps it. The server sends every file as it lies on disk. The page that export writes, which a person may pass on,
holds the download with every machine path and the machine name shortened in every file, the hidden side included, as the Files tab
shortens its copy of the files it shows (data.shorten_paths).

bundle_text is one JSON text, {"run": ..., "episode": ..., "files": {path relative to the episode folder: value}}, the paths in
sorted order. The value of a .json file is its JSON, the value of a .jsonl file the list of its parsed lines, and the value of any
other file its text. A .gz file stands as the file it holds. A file that does not read as its name says (a .json file that a killed
run cut short, a line that is no JSON, a NaN) stands as its text, and a file that is no UTF-8 text stands as {"base64": ...}, so a
download neither fails on one file nor leaves one out.
"""
import base64
import gzip
import json
import math
import os
from pathlib import Path

from CausalDiagnosis.experiments.run_verification import run_ledger as ledger

from .data import HIDDEN_RUN_FILES, PUBLIC_RUN_FILES, inside, is_public_episode_file, shorten_paths

LAUNCHER_SUFFIX = "_server.py"


def never_read(relative):
    """Whether a path relative to an episode folder is one that no route of the explorer reads, with the hidden option or without."""
    return ledger.ignored(relative) or relative.name.endswith(LAUNCHER_SUFFIX) or any(part.startswith(".") for part in relative.parts)


def is_shown(relative, run_dir, folder):
    """Whether a path relative to an episode folder is a file that the page shows, which is a file of the folder itself and not of a
    folder below it."""
    return len(relative.parts) == 1 and is_public_episode_file(relative.name, run_dir, folder)


def episode_files(run_dir, folder, hidden):
    """{path relative to the episode folder: file on disk} of every file a download of that episode may carry, in path order."""
    found = {}
    for here, folders, names in os.walk(folder):
        here = Path(here)
        folders[:] = [name for name in folders if not (here / name).is_symlink()]  # a link to a folder is never entered
        for name in names:
            path = here / name
            relative = path.relative_to(folder)
            if path.is_symlink() or not path.is_file() or never_read(relative):
                continue
            if hidden or is_shown(relative, run_dir, folder):
                found[relative.as_posix()] = path
    return dict(sorted(found.items()))


def run_files(run_dir, hidden):
    """{name: file on disk} of the files of the run folder that the download of one file may carry: run.json and summary.md, and
    with the hidden option scores.csv and ledger.json."""
    names = (PUBLIC_RUN_FILES | HIDDEN_RUN_FILES) if hidden else PUBLIC_RUN_FILES
    return {name: run_dir / name for name in sorted(names) if inside(run_dir / name, run_dir)}


def file_of(run_dir, folder, where, relative, hidden):
    """The file on disk that the download of ep/<relative> or run/<relative> names, None where the download may not carry one."""
    files = episode_files(run_dir, folder, hidden) if where == "ep" else run_files(run_dir, hidden) if where == "run" else {}
    return files.get(relative)


def _no_constant(constant):
    raise ValueError(constant)  # NaN and Infinity are no JSON, and a download that held one would not parse elsewhere


def _finite(number):
    value = float(number)
    if not math.isfinite(value):
        raise ValueError(number)  # a number past the range of a double
    return value


def _parsed(text, name):
    """The JSON that a .json or .jsonl file holds, or its text where it is not."""
    strict = {"parse_constant": _no_constant, "parse_float": _finite}
    try:
        if name.endswith(".json"):
            return json.loads(text, **strict)
        if name.endswith(".jsonl"):
            return [json.loads(line, **strict) for line in text.split("\n") if line.strip()]
    except ValueError:
        pass
    return text


def value_of(path, shorten_for=None):
    """The value that stands for a file in the bundle. With a run folder as shorten_for, every machine path and the machine name in
    the text of the file are shortened as the page shortens its copy (data.shorten_paths)."""
    raw, name = path.read_bytes(), path.name
    if name.endswith(".gz"):
        try:
            raw, name = gzip.decompress(raw), name[:-3]
        except (OSError, EOFError):  # no gzip file, so its bytes stand as they are
            pass
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {"base64": base64.b64encode(raw).decode("ascii")}
    return _parsed(text if shorten_for is None else shorten_paths(text, shorten_for), name)


def bundle_text(run_dir, folder, hidden, shorten=False):
    """The download of one episode as one JSON text, built from the episode folder itself. With shorten, every file loses the machine
    paths and the machine name, as in the page that export writes."""
    files = {relative: value_of(path, run_dir if shorten else None) for relative, path in episode_files(run_dir, folder, hidden).items()}
    return json.dumps({"run": run_dir.name, "episode": folder.name, "files": files}, indent=1)
