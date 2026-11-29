"""CausalDiagnosis: an industrial environment for language-model agents with its datasets, tool servers, agents,
experiments and evaluation. Programs start as python -m CausalDiagnosis.<module> from the repository root. The package
refuses to load when its own folder stands on the import path, where its folders would shadow the packages of the same
names (agents, datasets, evaluation). It then assigns the numeric configuration of the tree (utils/numeric_configuration.py)
before any module of the package can load numpy, since numpy and its BLAS library read it only when they load."""
import os as _os
import sys as _sys

_HERE = _os.path.dirname(_os.path.realpath(__file__))
if any(_os.path.realpath(_entry or _os.getcwd()) == _HERE for _entry in _sys.path):
    raise ImportError(f"{_HERE} stands on the import path; start the program as python -m CausalDiagnosis.<module> "
                      "from the repository root")
from CausalDiagnosis.utils import numeric_configuration as _numeric_configuration  # noqa: E402  it imports os and sys alone

_numeric_configuration.assign()
