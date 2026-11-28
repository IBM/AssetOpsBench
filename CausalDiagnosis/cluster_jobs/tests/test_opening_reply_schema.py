"""The opening check of run_lines.sh that sends one request bound to each plan schema of the job (agent_runs.opening_plan_schemas):
an engine that answers one with an error stops the job with status 2 before its first line, an engine that takes them lets the job
play, and an engine that does not answer stops nothing, as for the timed call. Each plan schema that the controller of a row of the
CausalDiagnosis agent in a grid file sends lies in one of them. The engines here are made up, so these tests prove the exit statuses
and the requests that leave the job, and say nothing of what SGLang or vLLM do with those requests."""
import asyncio
import dataclasses
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from CausalDiagnosis.agents.Causal_Diagnosis_Agent import controller
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.agent_options import CausalLoopOptions
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.plan import reply_schema
from CausalDiagnosis.cluster_jobs.tests.test_cluster_jobs import STAND_IN_SCHEMAS, _lines, _lines_tree, _module_file
from CausalDiagnosis.experiments.episode_runners.run_episodes import agent_runs, runner_setup
from CausalDiagnosis.experiments.episode_runners.run_episodes import command_line
from CausalDiagnosis.experiments.episode_runners.servers_of_a_run import CAUSAL_SERVER, RIG_SERVER, registered_servers
from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers import aob_tool_contract as layer_contract
from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.metering_layer import DEFINITIONS_ONLY, Meter, meter_config
from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.main import build_server as diagnostics_server
from CausalDiagnosis.mcp_servers.Environment_Actions_MCP.main import build_server as build_rig_server
from CausalDiagnosis.utils.paths import GRIDS, PACKAGE, ROOT

RUN_LINES = PACKAGE / "cluster_jobs" / "3_run" / "run_lines.sh"
# the files of the fork that the check imports to build its requests, written into a stand-in tree as they are
SCHEMA_FILES = ("utils/json_digest.py", "agents/Causal_Diagnosis_Agent/plan/plan_schema.py", "agents/Causal_Diagnosis_Agent/plan/reply_schema.py")
DEAD_PORT = "http://127.0.0.1:1/v1"
# the grid files of the folder grids, without the local ones that git ignores
GRID_FILES = [path for path in sorted(GRIDS.glob("*.txt")) if not path.name.startswith("local_")]
# the CouchDB of a job as start_couchdb exports it, which every line with --store couchdb reads; nothing here connects to it
COUCHDB = {"COUCHDB_URL": "http://127.0.0.1:1", "COUCHDB_USERNAME": "stand-in", "COUCHDB_PASSWORD": "stand-in"}


class _Engine:
    """A made-up engine whose chat route answers every plain request and keeps every body it receives. A request that carries
    response_format gets the answer of an engine that cannot compile the schema (status 400) when refuses_schema is set and the
    engine has taken after such requests already, so that an engine can take the first and refuse a later one."""

    def __init__(self, refuses_schema, after=0):
        self.bodies = []
        self.taken = 0
        engine = self

        class Route(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                engine.bodies.append(body)
                bound = "response_format" in body
                refused = refuses_schema and bound and engine.taken >= after
                engine.taken += bound and not refused
                reply = json.dumps({"error": {"message": "unsupported schema"}} if refused else {"choices": [{"message": {"content": "ready"}}]})
                self.send_response(400 if refused else 200)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply.encode())

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Route)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"


@pytest.fixture
def engine():
    """Makes the engines of one test, and shuts them down at its end."""
    made = []
    yield lambda refuses_schema, after=0: made.append(_Engine(refuses_schema, after)) or made[-1]
    for each in made:
        each.server.shutdown()
        each.server.server_close()


def _played(path):
    """The lines of a grid file that run_grid.sbatch plays."""
    return [line for line in Path(path).read_text(encoding="utf-8").splitlines() if not line.startswith("#") and line.strip()]


def _fields(schemas):
    """The request fields that bind a plan reply to each schema."""
    return [reply_schema.response_format(reply_schema.PLAN, schema) for schema in schemas]


def _row(line):
    """A line as the driver reads it, with the agent plan_execute where it names none as run_grid.sbatch passes it: its arguments
    with the server set, its configuration and the servers of its run."""
    words = line.split()
    a = command_line.build_parser().parse_args(words + ([] if "--agent" in words else ["--agent", "plan_execute"]))
    config_name, config, _ = command_line.configure(a)
    a.servers = a.servers or runner_setup.default_servers(a.agent, config_name)
    return a, config, registered_servers(a.servers, config.diagnostics_server)


async def _listing(config, servers):
    """What the sessions of a row hand the controller once the servers have listed their tools: each server's own listing, a metered
    server through the layer of the row's configuration, as the server process lists it."""
    listed = {}
    for server in servers:
        if server == CAUSAL_SERVER:
            listed[server] = await diagnostics_server(None).list_tools()
        elif server == RIG_SERVER:
            listed[server] = await build_rig_server(DEFINITIONS_ONLY, config.asset_id, record=False, config=config).list_tools()
        else:
            listed[server] = await Meter(meter_config(layer_contract.row_of(config), config, None), None, None).listed_tools(server)
    return listed


def _sent_by(line):
    """The plan schema that the controller of a row of the CausalDiagnosis agent sends once its sessions have listed their tools, or
    None for a line of another agent and a row without the structured output, which sends none."""
    a, config, servers = _row(line)
    if a.agent != "causal":
        return None
    options = CausalLoopOptions(**runner_setup.causal_options(a))
    if not options.structured_output:
        return None
    runner = controller.CausalLoopRunner(None, {server: None for server in servers}, options,
                                         agent_runs.causal_surface(config.asset_id, runner_setup.store_settings(a)))
    runner._table(asyncio.run(_listing(config, servers)))
    return runner.plan_reply_schema


def _admits(wide, narrow, path="$"):
    """None where every value that the schema narrow admits is admitted by the schema wide, judged keyword by keyword on the keywords
    of the generator (reply_schema.KEYWORDS), else the path where it fails."""
    if wide == {} or wide == narrow:
        return None
    if "anyOf" in narrow:
        rest = {key: value for key, value in narrow.items() if key != "anyOf"}
        return next((bad for n, sub in enumerate(narrow["anyOf"]) if (bad := _admits(wide, {**rest, **sub}, f"{path}.anyOf[{n}]"))), None)
    if "anyOf" in wide:
        rest = {key: value for key, value in wide.items() if key != "anyOf"}
        return None if any(_admits({**rest, **sub}, narrow, path) is None for sub in wide["anyOf"]) else f"{path}.anyOf"
    unknown = set(wide) - set(reply_schema.KEYWORDS)
    if unknown:
        return f"{path}: {sorted(unknown)}"
    if "type" in wide and wide["type"] != narrow.get("type"):
        return f"{path}.type"
    if "const" in wide and narrow.get("const", narrow.get("enum", [None, None])) not in (wide["const"], [wide["const"]]):
        return f"{path}.const"
    if "enum" in wide and not all(value in wide["enum"] for value in narrow.get("enum", [narrow["const"]] if "const" in narrow else [None, *wide["enum"]])):
        return f"{path}.enum"
    for key, lower in (("minItems", True), ("maxItems", False), ("minLength", True), ("minimum", True), ("maximum", False)):
        if key in wide and (key not in narrow or (narrow[key] < wide[key] if lower else narrow[key] > wide[key])):
            return f"{path}.{key}"
    if not set(wide.get("required", ())) <= set(narrow.get("required", ())):
        return f"{path}.required"
    wide_properties, narrow_properties = wide.get("properties", {}), narrow.get("properties", {})
    if wide.get("additionalProperties") is False and (narrow.get("additionalProperties") is not False or not set(narrow_properties) <= set(wide_properties)):
        return f"{path}.additionalProperties"
    for name, sub in narrow_properties.items():
        if name in wide_properties and (bad := _admits(wide_properties[name], sub, f"{path}.{name}")):
            return bad
    if "items" in wide:
        return f"{path}.items" if "items" not in narrow else _admits(wide["items"], narrow["items"], f"{path}[]")
    return None


def _keywords(schema, path=()):
    """Every field and keyword that a schema writes, by its path, a variant of a step named by the constant of its tool."""
    found = set()
    for key, value in schema.items():
        found.add((*path, key))
        if key == "properties":
            for name, sub in value.items():
                found |= _keywords(sub, (*path, "properties", name))
        elif key in ("items", "additionalProperties") and isinstance(value, dict):
            found |= _keywords(value, (*path, key))
        elif key == "anyOf":
            for n, sub in enumerate(value):
                found |= _keywords(sub, (*path, "anyOf", ((sub.get("properties") or {}).get("tool") or {}).get("const", n)))
    return found


def _contains(check, schema):
    """Whether a schema of the check contains a schema that a row sends, in its values and in every field and keyword it writes."""
    return _admits(check, schema) is None and _keywords(schema) <= _keywords(check)


@functools.cache
def _rows():
    """(grid file, line, plan schema that the controller of the row sends) of every row of the agent that sends one, built once for
    the tests that read them, each of which sets the CouchDB of a job first."""
    return tuple((grid, line, schema) for grid in GRID_FILES for line in _played(grid) if (schema := _sent_by(line)) is not None)


def _check_code():
    """The code of the check as run_lines.sh holds it, the one heredoc of python whose request carries response_format."""
    script = RUN_LINES.read_text(encoding="utf-8")
    (code,) = [body for body in re.findall(r"python - \"\$\(endpoint_url[^\n]*<<'PY'[^\n]*\n(.*?)\nPY\n", script, re.S) if "response_format" in body]
    return code


def _run_check(url, grid):
    """The check as the job runs it with the tree's Python, with the arguments that run_lines.sh gives it: the base URL, the served
    name, FORK, which here is this tree, so that the check imports the real reply schema, the file of the lines of the job, here a
    grid file, and GRID_EXTRA, here empty; with the CouchDB that the job has started by then."""
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "src")]), **COUCHDB}
    return subprocess.run([sys.executable, "-", url, "m", str(ROOT), str(grid), ""], input=_check_code(), capture_output=True, text=True,
                          cwd=ROOT, env=env, timeout=300)


def _job(tmp_path, url, with_schema=True):
    """A stand-in tree for run_lines.sh whose endpoint file names url, with the files of the reply schema in it, or without the
    agent package when with_schema is off, so that the check of the job cannot build its requests. Returns the tree, the environment
    and the file that the runner writes when the job plays its lines."""
    tree, _runs, env = _lines_tree(tmp_path)
    if with_schema:
        for name in SCHEMA_FILES:
            _module_file(tree, "CausalDiagnosis." + name.removesuffix(".py").replace("/", "."), (PACKAGE / name).read_text(encoding="utf-8"))
    else:
        shutil.rmtree(tree / "CausalDiagnosis" / "agents", ignore_errors=True)
    endpoint = tmp_path / "endpoint.txt"
    endpoint.write_text(f"{url}\njob 55 node node7 model m served_name m\n", encoding="utf-8")
    return tree, {**env, "ENDPOINT_FILE": str(endpoint)}, Path(env["FAKE_LOG"]) / "played"


@pytest.mark.parametrize("grid", GRID_FILES, ids=lambda path: path.name)
def test_the_check_sends_the_plan_schemas_of_the_lines_as_the_response_format_and_an_engine_that_takes_them_passes(engine, monkeypatch, grid):
    for name, value in COUCHDB.items():
        monkeypatch.setenv(name, value)
    taking = engine(False)
    done = _run_check(taking.url, grid)
    assert done.returncode == 0 and "OPENING_REPLY_SCHEMA_OK" in done.stdout, done.stderr
    assert {body["model"] for body in taking.bodies} == {"m"}
    assert [body["response_format"] for body in taking.bodies] == _fields(agent_runs.opening_plan_schemas(_played(grid)))


def test_every_row_of_the_agent_in_a_grid_file_sends_a_plan_schema_that_a_request_of_its_job_contains(monkeypatch):
    """The widest form is a relation: the plan schema that the controller of a row of the CausalDiagnosis agent sends once its sessions
    have listed their tools lies in a schema that the opening check of a job of its grid file sends, in its values and in every field
    and keyword that it writes, the count of steps of a line with --causal-plan-length included."""
    for name, value in COUCHDB.items():
        monkeypatch.setenv(name, value)
    rows = _rows()
    assert rows
    sent = {grid: agent_runs.opening_plan_schemas(_played(grid)) for grid in GRID_FILES}
    for grid, line, schema in rows:
        assert any(_contains(check, schema) for check in sent[grid]), (grid.name, line)


@pytest.mark.parametrize("narrower", ["without the recall step", "at most one step", "on the listing of a row without the MCP"])
def test_a_check_narrower_than_the_widest_form_misses_a_row_of_the_grid(monkeypatch, narrower):
    """The relation above refuses a check that sends a narrower schema for the asset and the server set of a row, the recall step left
    out, the count of steps set to one, or the table of the listing of a row without the CausalDiagnosis MCP, so it is not met by any
    schema."""
    for name, value in COUCHDB.items():
        monkeypatch.setenv(name, value)
    checks, missed = {}, []
    for _grid, line, schema in _rows():
        a, config, _servers = _row(line)
        key = (config.asset_id, a.servers)
        if key not in checks:
            surface = agent_runs.causal_surface(config.asset_id, runner_setup.store_settings(a))
            servers = registered_servers(a.servers, True)
            if narrower == "without the recall step":
                checks[key] = controller.episode_plan_schema(surface, None, servers, CausalLoopOptions(plan_length=None, recall=False))[2]
            elif narrower == "at most one step":
                checks[key] = controller.episode_plan_schema(surface, None, servers, CausalLoopOptions(plan_length=1, recall=True))[2]
            else:
                bare = registered_servers(a.servers, False)
                listing = asyncio.run(_listing(dataclasses.replace(config, diagnostics_server=False), bare))
                checks[key] = controller.episode_plan_schema(surface, listing, bare, CausalLoopOptions(plan_length=None, recall=True))[2]
        missed.append(not _contains(checks[key], schema))
    assert any(missed)


def test_the_check_exits_with_status_2_and_names_the_status_when_the_engine_answers_the_bound_request_with_an_error(engine):
    refusing = engine(True)
    done = _run_check(refusing.url, GRID_FILES[0])
    assert done.returncode == 2 and "OPENING_REPLY_SCHEMA_REFUSED" in done.stderr and "400" in done.stderr, done.stderr
    assert ["response_format" in body for body in refusing.bodies] == [True]


def test_the_check_exits_with_status_2_and_names_the_schema_when_the_engine_refuses_a_request_after_taking_the_first(engine, monkeypatch):
    """A refusal stops the job at whichever request of the check meets it: on a grid file whose job sends more than one request, an
    engine that takes the first and refuses the second stops the check, which names the schema refused and not the one taken."""
    for name, value in COUCHDB.items():
        monkeypatch.setenv(name, value)
    several = [(grid, schemas) for grid in GRID_FILES if len(schemas := agent_runs.opening_plan_schemas(_played(grid))) > 1]
    assert several
    grid, schemas = several[0]
    refusing = engine(True, after=1)
    done = _run_check(refusing.url, grid)
    refused = [line for line in done.stderr.splitlines() if line.startswith("OPENING_REPLY_SCHEMA_REFUSED")]
    assert done.returncode == 2 and "OPENING_REPLY_SCHEMA_OK" not in done.stdout and len(refused) == 1, done.stderr
    assert reply_schema.digest(schemas[1]) in refused[0] and reply_schema.digest(schemas[0]) not in refused[0]
    assert [body["response_format"] for body in refusing.bodies] == _fields(schemas[:2])


def test_the_check_stops_nothing_when_no_engine_answers():
    done = _run_check(DEAD_PORT, GRID_FILES[0])
    assert done.returncode == 0 and "OPENING_REPLY_SCHEMA_UNANSWERED" in done.stdout, done.stderr


def test_a_job_whose_engine_refuses_the_bound_request_stops_with_status_2_and_plays_no_line(tmp_path, engine):
    refusing = engine(True)
    tree, env, played = _job(tmp_path, refusing.url)
    done = _lines(tree, env)
    assert done.returncode == 2 and "OPENING_REPLY_SCHEMA_REFUSED" in done.stderr and not played.exists(), done.stderr
    assert "OPENING_CALL answered" in done.stdout
    assert ["response_format" in body for body in refusing.bodies] == [False, True]


def test_a_job_whose_engine_takes_the_bound_request_plays_its_lines_after_the_timed_call(tmp_path, engine):
    taking = engine(False)
    tree, env, played = _job(tmp_path, taking.url)
    done = _lines(tree, env)
    assert done.returncode == 0 and "OPENING_CALL answered" in done.stdout and "OPENING_REPLY_SCHEMA_OK" in done.stdout, done.stderr
    assert played.exists()
    assert [body.get("response_format") for body in taking.bodies] == [None, *_fields(STAND_IN_SCHEMAS)]
    # the check reads the lines that the job plays and the extra words of the job, here none
    assert json.loads((played.parent / "opening_lines").read_text(encoding="utf-8")) == [played.read_text(encoding="utf-8").splitlines(), []]


def test_a_job_hands_the_check_the_extra_words_of_the_job(tmp_path, engine):
    """GRID_EXTRA reaches the check word by word, as run_grid.sbatch adds it after every line, so the check sends the schemas of the
    lines as the job plays them."""
    taking = engine(False)
    tree, env, played = _job(tmp_path, taking.url)
    extra = "--start-cap=2 --causal-plan-length 3"
    done = _lines(tree, {**env, "GRID_EXTRA": extra})
    assert done.returncode == 0 and "OPENING_REPLY_SCHEMA_OK" in done.stdout, done.stderr
    assert json.loads((played.parent / "opening_lines").read_text(encoding="utf-8")) == [played.read_text(encoding="utf-8").splitlines(), extra.split()]


def test_a_job_whose_engine_does_not_answer_plays_its_lines(tmp_path):
    tree, env, played = _job(tmp_path, DEAD_PORT)
    done = _lines(tree, env)
    assert done.returncode == 0 and "OPENING_CALL failed" in done.stdout and "OPENING_REPLY_SCHEMA_UNANSWERED" in done.stdout, done.stderr
    assert played.exists()


def test_a_job_that_cannot_build_the_bound_request_stops_with_status_2(tmp_path, engine):
    taking = engine(False)
    tree, env, played = _job(tmp_path, taking.url, with_schema=False)
    done = _lines(tree, env)
    assert done.returncode == 2 and "ModuleNotFoundError" in done.stderr and not played.exists(), done.stderr
    assert ["response_format" in body for body in taking.bodies] == [False]
