"""The numeric configuration in the server processes of an episode (utils/numeric_configuration.py): the launcher that the driver
writes beside an episode sets the settings of the machine in the environment of its server before anything is imported, so that
a server computes under them whatever environment its client hands it. The architecture is given through the declaration's
seam, so that the branch of x86-64 runs on any machine; a stand-in module of a server reports the environment it holds, whether
numpy had loaded before it, and what numpy's dispatch then found (environment_probe)."""
import json
import subprocess
import sys

from CausalDiagnosis.experiments.episode_runners import episode_launchers, servers_of_a_run
from CausalDiagnosis.experiments.episode_runners.tests import environment_probe
from CausalDiagnosis.utils import numeric_configuration


def _launched(folder, server):
    """The reading of the stand-in in the process of the launcher of server in folder, started isolated in an empty environment,
    since the MCP client hands a server six variables of the shell and none of these."""
    launcher = folder / f"{server}_server.py"
    done = subprocess.run([sys.executable, "-I", str(launcher)], env={}, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads((folder / environment_probe.SEEN).read_text(encoding="utf-8"))


def test_a_server_that_a_launcher_starts_holds_the_numeric_configuration_of_the_machine(tmp_path, monkeypatch):
    """On x86-64 the server process holds the three settings although its client hands it none, on arm64 the launcher sets nothing,
    and every launcher of an episode, those of AssetOpsBench's metered servers among them, writes the same settings."""
    monkeypatch.setitem(episode_launchers.LAUNCHER_MODULES, servers_of_a_run.RIG_SERVER, environment_probe.__name__)
    servers = (*servers_of_a_run.registered_servers("rig", True), *servers_of_a_run.registered_servers("aob", True))
    for machine, declared in (("x86_64", numeric_configuration.X86_64), ("arm64", {})):
        monkeypatch.setattr(numeric_configuration, "machine", lambda machine=machine: machine)
        folder = tmp_path / machine
        folder.mkdir()
        paths = episode_launchers.write_launchers(folder, servers=tuple(dict.fromkeys(servers)), store={"kind": "memory"})
        assert set(paths) >= set(servers_of_a_run.METERED_SERVERS), machine
        assert all(f"os.environ.update({declared!r})" in path.read_text(encoding="utf-8") for path in paths.values()), machine
        # the server imports the package, whose root assigns the settings of the machine that runs the test as well
        environment = _launched(folder, servers_of_a_run.RIG_SERVER)["environment"]
        assert {name: environment.get(name) for name in declared} == declared, machine


def test_numpy_in_a_server_loads_after_its_launcher_sets_the_numeric_configuration(tmp_path, monkeypatch):
    """The order that the configuration needs, under the settings of x86-64: when the module of the server is imported, numpy has
    not loaded and the environment holds the settings, and the numpy that it then loads finds the SIMD features of a process that
    holds the settings from its start, as numpy's own dispatch states them. The control, the same launcher with an import of numpy
    above the line that sets them, loads numpy first, and its numpy finds the features of a process without them."""
    monkeypatch.setitem(episode_launchers.LAUNCHER_MODULES, servers_of_a_run.RIG_SERVER, environment_probe.__name__)
    monkeypatch.setattr(numeric_configuration, "machine", lambda: "x86_64")
    launcher = episode_launchers.write_launchers(tmp_path, servers=(servers_of_a_run.RIG_SERVER,), store={"kind": "memory"})[servers_of_a_run.RIG_SERVER]
    shipped = _launched(tmp_path, servers_of_a_run.RIG_SERVER)
    assert shipped["numpy_before"] is False
    assert {name: shipped["environment"].get(name) for name in numeric_configuration.X86_64} == numeric_configuration.X86_64
    assert shipped["found"] == environment_probe.from_the_start(numeric_configuration.X86_64)["found"]
    environment_probe.numpy_first(launcher)
    control = _launched(tmp_path, servers_of_a_run.RIG_SERVER)
    assert control["numpy_before"] is True
    assert control["found"] == environment_probe.from_the_start({})["found"]
