"""The import guard of the package: a process with the package folder on its path stops at the first import, and one
process that imports every module of the package holds no file of the fork under two names. A launcher module is left out: it is the
template copied beside the state file of an episode, and importing it starts the server of that episode. The import root assigns
the numeric configuration of the tree before anything of the package can load numpy, in a process with an empty environment, and a
process that loaded numpy first imports the package all the same and is told that the configuration is not in effect."""
import json
import os
import subprocess
import sys

from CausalDiagnosis.experiments.table_definitions.tests.test_code_lists import _fork_files
from CausalDiagnosis.utils.paths import PACKAGE, ROOT, SRC

EVERY_MODULE = (
    "import collections, importlib, json, os, pkgutil, sys\n"
    "import CausalDiagnosis\n"
    "for info in pkgutil.walk_packages(CausalDiagnosis.__path__, 'CausalDiagnosis.'):\n"
    "    if '.tests' not in info.name and not info.name.endswith('.launcher'):\n"
    "        importlib.import_module(info.name)\n"
    "root = os.path.dirname(os.path.dirname(os.path.realpath(CausalDiagnosis.__file__))) + os.sep\n"
    "names = collections.defaultdict(list)\n"
    "for name, module in list(sys.modules.items()):\n"
    "    path = getattr(module, '__file__', None)\n"
    "    if path and os.path.realpath(path).startswith(root):\n"
    "        names[os.path.relpath(os.path.realpath(path), root)].append(name)\n"
    "print(json.dumps({path: sorted(found) for path, found in sorted(names.items()) if len(found) > 1}))\n"
)


def _env(*entries):
    return {**os.environ, "PYTHONPATH": os.pathsep.join(str(entry) for entry in entries), "PYTHONDONTWRITEBYTECODE": "1"}


def test_a_process_with_the_package_folder_on_its_path_stops_at_the_first_import(tmp_path):
    done = subprocess.run([sys.executable, "-c", "import CausalDiagnosis"], cwd=tmp_path, env=_env(PACKAGE, ROOT, SRC),
                          capture_output=True, text=True, timeout=120)
    assert done.returncode != 0 and "stands on the import path" in done.stderr


def test_no_module_of_the_package_is_loaded_under_two_names(tmp_path):
    """Every file under the root that the process loaded under two names fails, except a file of the interpreter's own
    environment outside the listed roots (the rule of the code lists), which a package of that environment may register under
    a second name of its own."""
    assert _fork_files(["CausalDiagnosis/utils/paths.py"]) == ["CausalDiagnosis/utils/paths.py"]
    done = subprocess.run([sys.executable, "-c", EVERY_MODULE], cwd=tmp_path, env=_env(ROOT, SRC),
                          capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-3000:]
    doubled = json.loads(done.stdout)
    assert {path: doubled[path] for path in _fork_files(sorted(doubled))} == {}


# a process of an empty environment that imports the package root on a machine of the architecture of its first argument, through
# the name that uname gives, so that both branches of the declaration run on any machine without loading numpy for them; the
# second argument names what the process loads before the root: nothing, numpy, or a stand-in module under the name numpy
ROOT_PROBE = (
    "import json, os, sys, types\n"
    "sys.path[:0] = sys.argv[3:5]\n"
    "real = os.uname()\n"
    "os.uname = lambda: os.uname_result((*real[:4], sys.argv[1]))\n"
    "if sys.argv[2] == 'numpy':\n"
    "    import numpy\n"
    "elif sys.argv[2] == 'stand-in':\n"
    "    sys.modules['numpy'] = types.ModuleType('numpy')\n"
    "import CausalDiagnosis\n"
    "loaded = 'numpy' in sys.modules\n"
    "from CausalDiagnosis.utils import numeric_configuration\n"
    "print(json.dumps({'numpy_after_root': loaded, 'in_effect': numeric_configuration.in_effect(),\n"
    "                  'environment': {name: os.environ.get(name) for name in numeric_configuration.NAMES}}))\n"
)
X86_64 = {"OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1", "NPY_ENABLE_CPU_FEATURES": "X86_V3"}  # the settings of x86-64


def _root_probe(machine, before, tmp_path):
    done = subprocess.run([sys.executable, "-I", "-c", ROOT_PROBE, machine, before, str(ROOT), str(SRC)], cwd=tmp_path, env={},
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout)


def test_the_root_assigns_the_numeric_configuration_before_anything_of_the_package_loads_numpy(tmp_path):
    """Right after the root has run, in a process of an empty environment, numpy is not loaded and the settings of x86-64 stand in
    the environment of the process, in effect; on arm64 nothing is set. A stand-in of numpy loaded before the root is the control:
    the root then reports the configuration as not in effect."""
    assert _root_probe("x86_64", "nothing", tmp_path) == {"numpy_after_root": False, "in_effect": True, "environment": X86_64}
    assert _root_probe("arm64", "nothing", tmp_path) == {"numpy_after_root": False, "in_effect": True,
                                                         "environment": dict.fromkeys(X86_64)}
    assert _root_probe("x86_64", "stand-in", tmp_path) == {"numpy_after_root": True, "in_effect": False, "environment": X86_64}


def test_a_process_that_loaded_numpy_first_imports_the_package_and_is_told_the_configuration_is_not_in_effect(tmp_path):
    """A test runner or a script that loads numpy before the package keeps working: the root raises nothing, assigns the settings for
    the processes it starts, and its record says that the numbers of this process do not follow them."""
    assert _root_probe("x86_64", "numpy", tmp_path) == {"numpy_after_root": True, "in_effect": False, "environment": X86_64}
    assert _root_probe("arm64", "numpy", tmp_path) == {"numpy_after_root": True, "in_effect": True,
                                                       "environment": dict.fromkeys(X86_64)}
