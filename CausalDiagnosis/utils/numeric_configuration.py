"""The numeric configuration of the tree: the settings of the numeric libraries, declared once here for any machine and any
asset, under which a process that imports the package before numpy loads and a server that a launcher file of
episode_launchers.py or server_launchers.py starts compute, so that on every x86-64 machine with AVX2 numpy and OpenBLAS take
the same code paths with one BLAS thread.

On x86-64, numpy and OpenBLAS pick their code paths by the processor when they load, kernels with AVX-512 on one processor and
with AVX2 on another, and OpenBLAS splits a product over as many threads as the process sees processors. Each of these choices
changes the order of the floating point sums and so the last digits of a result. The declaration holds all three to one choice
that every x86-64 processor with AVX2 runs, the x86-64-v3 level: the OpenBLAS kernel of that level, one BLAS thread, and the
dispatch of numpy held to that level. On any other architecture, such as the arm64 of a laptop, it sets nothing, and the
numbers are those of the code paths that the libraries choose there.

Both libraries read the settings once, when they load, so the settings stand in the environment of a process before numpy
loads: the import root of the package assigns them (assign), and the launcher files that episode_launchers.py and
server_launchers.py write put them into the environment of the server process (environment), since a server process starts
with an almost empty environment and some of those servers never import the package. The launcher of IndustryAssetEQA starts
its session process with an import of the package, so the root assigns them there. A process that loaded numpy before the
package cannot take them, and its record says so (in_effect). This module imports os and sys alone, since the import root
runs it before anything else."""
import os
import sys

# the settings on x86-64: the OpenBLAS kernel of the x86-64-v3 level, one BLAS thread, and the features that the dispatch of numpy
# may use, the x86-64-v3 level
X86_64 = {"OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1", "NPY_ENABLE_CPU_FEATURES": "X86_V3"}
NAMES = tuple(X86_64)
X86_64_MACHINES = ("x86_64", "amd64")  # the name of the architecture as uname gives it on Linux and macOS, and on the BSDs
_ASSIGNED = {}  # what assign() found in this process
CPUINFO = "/proc/cpuinfo"  # where Linux names the processor


def machine():
    """The architecture of this machine as the kernel names it."""
    return os.uname().machine


def declared(machine_name):
    """{variable: value} of the numeric configuration of a machine of the architecture machine_name: the settings of X86_64 on
    x86-64, none on any other architecture."""
    return dict(X86_64) if machine_name.lower() in X86_64_MACHINES else {}


def environment():
    """The settings of this machine, which a launcher writes into the environment of every server process that it starts."""
    return declared(machine())


def assign(environ=os.environ, modules=sys.modules):
    """Assigns the settings of this machine in the environment of this process over any value that a shell gave, and notes whether
    they are in effect: numpy had not loaded yet, or it loaded while the environment already held them. Called once, by the
    import root of the package."""
    settings = environment()
    _ASSIGNED["in_effect"] = "numpy" not in modules or all(environ.get(name) == value for name, value in settings.items())
    environ.update(settings)


def in_effect():
    """Whether the numbers of this process follow the numeric configuration of this machine, False when numpy loaded before the
    import root assigned it and the environment did not hold it already."""
    return _ASSIGNED.get("in_effect", False)


def processor():
    """The model name of the processor as /proc/cpuinfo gives it on Linux, None where the system keeps no such file, as macOS, or
    the file names no model, as on arm64."""
    try:
        with open(CPUINFO, encoding="utf-8", errors="replace") as info:
            name = next((line.partition(":")[2].strip() for line in info if line.startswith("model name")), "")
    except OSError:
        name = ""
    return name or None


def record():
    """The numeric configuration of this process as a run ledger and a digest label record it: the architecture, the settings that
    the declaration names for it, the three variables as the environment of the process holds them, whether they are in effect,
    the processor, and what numpy computes with as its own configuration states it, its version, the name and the version of its
    BLAS library and the SIMD features that its dispatch found. The name of the BLAS library shows whether the two OpenBLAS
    settings act at all. numpy's configuration leaves out every empty value, such as the list of the features that its dispatch
    found on a machine where it found none, so a value that numpy or the system leaves out is None and that list is empty, and the
    record is written on any machine. A variable that the environment does not hold is None. It loads numpy, so the root never
    calls it."""
    import copy
    import numpy

    config = copy.deepcopy(numpy.show_config(mode="dicts"))  # numpy hands out its own module-level dict
    blas = config.get("Build Dependencies", {}).get("blas", {})
    return {"machine": machine(), "declared": environment(), "held": {name: os.environ.get(name) for name in NAMES},
            "in_effect": in_effect(), "processor": processor(),
            "numpy": {"version": numpy.__version__,
                      "blas": {"name": blas.get("name"), "version": blas.get("version")},
                      "simd": config.get("SIMD Extensions", {}).get("found", [])}}
