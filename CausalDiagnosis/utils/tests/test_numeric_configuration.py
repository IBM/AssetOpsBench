"""The numeric configuration of the tree (utils/numeric_configuration.py): the declaration as a function of the architecture, the
assignment that overwrites what a shell gave and notes whether numpy loaded first, the record that names what numpy computes with
from numpy's own configuration and records a value that numpy or the system leaves out as None and a list of SIMD features that
numpy leaves out as empty, and the code digest of every generated table, which covers the declaration."""
import copy
from pathlib import Path

import numpy
import pytest

from CausalDiagnosis.utils import numeric_configuration

THREE = {"OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1", "NPY_ENABLE_CPU_FEATURES": "X86_V3"}
# a configuration as numpy's show_config gives it, and where the record reads each of its values
CONFIG = {"Build Dependencies": {"blas": {"name": "a BLAS", "version": "1.0"}}, "SIMD Extensions": {"found": ["A FEATURE"]}}
READS = {"name": ("Build Dependencies", "blas", "name"), "version": ("Build Dependencies", "blas", "version"),
         "simd": ("SIMD Extensions", "found")}


def test_the_declaration_names_three_settings_on_x86_64_and_none_on_any_other_architecture():
    for name in ("x86_64", "amd64", "AMD64"):
        assert numeric_configuration.declared(name) == THREE, name
    for name in ("arm64", "aarch64", "ppc64le", "riscv64"):
        assert numeric_configuration.declared(name) == {}, name
    assert numeric_configuration.NAMES == tuple(THREE)


def test_the_assignment_overwrites_a_value_of_the_shell_and_is_in_effect_only_before_numpy_loads(monkeypatch):
    """The settings are assigned, not defaulted, so a thread count from a shell gives way; numpy that loaded before them keeps the
    paths it chose, unless the environment held the settings already when it loaded."""
    monkeypatch.setattr(numeric_configuration, "machine", lambda: "x86_64")
    monkeypatch.setitem(numeric_configuration._ASSIGNED, "in_effect", None)
    for environ, modules, in_effect in (({"OPENBLAS_NUM_THREADS": "8"}, {}, True), ({}, {"numpy": object()}, False),
                                        (dict(THREE), {"numpy": object()}, True)):
        numeric_configuration.assign(environ, modules)
        assert {name: environ[name] for name in THREE} == THREE and numeric_configuration.in_effect() is in_effect, (environ, modules)
    monkeypatch.setattr(numeric_configuration, "machine", lambda: "arm64")
    environ = {"OPENBLAS_NUM_THREADS": "8"}
    numeric_configuration.assign(environ, {"numpy": object()})
    assert environ == {"OPENBLAS_NUM_THREADS": "8"} and numeric_configuration.in_effect() is True


def test_the_record_names_what_numpy_computes_with_from_its_own_configuration(monkeypatch):
    """The record names the BLAS library from numpy's configuration, so that a reader sees when the two OpenBLAS settings act on
    nothing, and the three variables as the environment of the process holds them."""
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    record = numeric_configuration.record()
    config = numpy.show_config(mode="dicts")
    assert record["machine"] == numeric_configuration.machine() and record["declared"] == numeric_configuration.environment()
    assert record["held"]["OPENBLAS_NUM_THREADS"] == "3" and set(record["held"]) == set(THREE)
    assert record["in_effect"] is numeric_configuration.in_effect()
    blas = config.get("Build Dependencies", {}).get("blas", {})
    assert record["numpy"] == {"version": numpy.__version__,
                               "simd": config.get("SIMD Extensions", {}).get("found", []),
                               "blas": {"name": blas.get("name"), "version": blas.get("version")}}


def _numpy_values(record):
    return {"name": record["numpy"]["blas"]["name"], "version": record["numpy"]["blas"]["version"], "simd": record["numpy"]["simd"]}


# the parts of numpy's configuration that a test leaves out, each a tuple of paths: every part on its own, a part above the values
# that the record reads, and the BLAS entry with the list of SIMD features at once, as on a machine whose dispatch finds no feature
LEFT_OUT = [*((part,) for part in (("Build Dependencies",), ("Build Dependencies", "blas"), *READS.values(), ("SIMD Extensions",))),
            (READS["simd"], ("Build Dependencies", "blas"))]


@pytest.mark.parametrize("left_out", LEFT_OUT)
def test_a_value_that_numpy_leaves_out_of_its_configuration_is_recorded_as_none_and_a_list_of_features_as_empty(monkeypatch, left_out):
    """numpy's show_config leaves out every empty value, so on a machine whose dispatch finds no feature it holds no list of found
    features at all. Whichever value the record reads is missing, or a part above it, the record is written with None for a
    missing name or version, an empty list for missing features, and every other value as numpy gives it."""
    config = copy.deepcopy(CONFIG)
    for path in left_out:
        *above, key = path
        part = config
        for name in above:
            part = part[name]
        del part[key]
    monkeypatch.setattr(numpy, "show_config", lambda mode="stdout": config)
    expected = {"name": "a BLAS", "version": "1.0", "simd": ["A FEATURE"]}
    expected.update({value: [] if value == "simd" else None for value, path in READS.items()
                     if any(path[:len(part)] == part for part in left_out)})
    assert _numpy_values(numeric_configuration.record()) == expected


def test_the_processor_is_none_where_the_system_names_none(tmp_path, monkeypatch):
    """The model name of the processor comes from /proc/cpuinfo on Linux: a file that names no model, as on arm64, a model name
    without a value, and a system without the file, as macOS, give None."""
    info = tmp_path / "cpuinfo"
    monkeypatch.setattr(numeric_configuration, "CPUINFO", str(info), raising=False)
    info.write_text("processor\t: 0\nCPU implementer\t: 0x41\n", encoding="utf-8")
    assert numeric_configuration.processor() is None
    info.write_text("processor\t: 0\nmodel name\t:\n", encoding="utf-8")
    assert numeric_configuration.processor() is None
    info.unlink()
    assert numeric_configuration.processor() is None
    info.write_text("processor\t: 0\nmodel name\t: A Processor 1000\n", encoding="utf-8")
    assert numeric_configuration.processor() == "A Processor 1000"


def test_the_code_digest_of_every_generated_table_covers_the_declaration(tmp_path, monkeypatch):
    """A changed declaration moves the code digest of the label tables and that of the models and the grades, so a table computed
    under another numeric configuration is computed again on first use and by the tables job."""
    from CausalDiagnosis.environment.Causal_Diagnosis_Environment.episode_config import DEFAULT_ASSET
    from CausalDiagnosis.environment.reference_policies import diagnosability_label as labels
    from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.offline import fit_models as fit
    from CausalDiagnosis.utils import atomic_writes_and_locks as files

    def digests():
        files.files_digest.cache_clear()
        return labels.code_digest(DEFAULT_ASSET), fit.code_digest()

    before = digests()
    declaration = Path(numeric_configuration.__file__)
    other = tmp_path / declaration.name
    other.write_bytes(declaration.read_bytes().replace(b'"OPENBLAS_NUM_THREADS": "1"', b'"OPENBLAS_NUM_THREADS": "2"'))
    assert other.read_bytes() != declaration.read_bytes()
    monkeypatch.setattr(files, "NUMERIC_DECLARATION", other, raising=False)
    try:
        after = digests()
    finally:
        monkeypatch.undo()
        files.files_digest.cache_clear()
    assert after[0] != before[0] and after[1] != before[1]
    assert digests() == before
