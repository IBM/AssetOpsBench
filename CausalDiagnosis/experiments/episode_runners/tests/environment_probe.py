"""A stand-in for a tool server in the tests of the launchers (utils/numeric_configuration.py). It notes, the moment it is
imported, whether numpy had loaded before it, then loads numpy as a server does, and reads what its process computes under: the
variables of numpy and OpenBLAS in its environment and the SIMD features that numpy's dispatch found, as numpy's own
configuration states them. As the module of a server that a launcher of an episode imports, its main writes the reading beside
the state file that the launcher names and serves nothing. Run as a script, as a launcher of the reproduction runs a server
script, it prints the reading; it imports nothing of the tree, as a released server never imports the package.
from_the_start() reads it in a process whose environment holds the settings from its start, and numpy_first() writes the
control of the order into a launcher."""
import json
import os
import subprocess
import sys
from pathlib import Path

NUMPY_BEFORE = "numpy" in sys.modules  # True when a line of the launcher above the import of this module loaded numpy
import numpy  # noqa: E402  loaded only now, so that its dispatch reads the environment that the launcher set

SEEN = "environment_seen.json"
READING = {"numpy_before": NUMPY_BEFORE,
           "environment": {name: value for name, value in os.environ.items() if name.startswith(("OPENBLAS_", "NPY_"))},
           # numpy leaves the list out of its configuration when its dispatch finds no feature
           "found": numpy.show_config(mode="dicts").get("SIMD Extensions", {}).get("found", [])}


def main(state_path, started=None, **options):
    Path(state_path).with_name(SEEN).write_text(json.dumps(READING), encoding="utf-8")


def from_the_start(environment):
    """The reading of this stand-in in a process of its own whose environment holds environment from its start, before numpy
    loads, the reference that a server's reading is compared with."""
    done = subprocess.run([sys.executable, "-I", __file__], env=environment, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout)


def numpy_first(launcher):
    """The control of the order: the launcher's text with an import of numpy above its one line that sets the environment."""
    text = Path(launcher).read_text(encoding="utf-8")
    assert text.count("\nos.environ.update(") == 1, text
    Path(launcher).write_text(text.replace("\nos.environ.update(", "\nimport numpy  # noqa: E402\nos.environ.update("), encoding="utf-8")


if __name__ == "__main__":
    print(json.dumps(READING))
