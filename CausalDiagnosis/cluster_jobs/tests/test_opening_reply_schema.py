"""The opening check of run_lines.sh that sends one request bound to the reply schema of the plan: an engine that answers it with an
error stops the job with status 2 before its first line, an engine that takes it lets the job play, and an engine that does not
answer stops nothing, as for the timed call. The engines here are made up, so these tests prove the exit statuses and the request
that leaves the job, and say nothing of what SGLang or vLLM do with that request."""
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

from CausalDiagnosis.agents.Causal_Diagnosis_Agent.plan import plan_schema, reply_schema
from CausalDiagnosis.cluster_jobs.tests.test_cluster_jobs import _lines, _lines_tree, _module_file
from CausalDiagnosis.utils.paths import PACKAGE, ROOT

RUN_LINES = PACKAGE / "cluster_jobs" / "3_run" / "run_lines.sh"
# the files of the fork that the check imports to build its request, written into a stand-in tree as they are
SCHEMA_FILES = ("utils/json_digest.py", "agents/Causal_Diagnosis_Agent/plan/plan_schema.py", "agents/Causal_Diagnosis_Agent/plan/reply_schema.py")
DEAD_PORT = "http://127.0.0.1:1/v1"


class _Engine:
    """A made-up engine whose chat route answers every plain request and keeps every body it receives. A request that carries
    response_format gets the answer of an engine that cannot compile the schema (status 400) when refuses_schema is set."""

    def __init__(self, refuses_schema):
        self.bodies = []
        engine = self

        class Route(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                engine.bodies.append(body)
                refused = refuses_schema and "response_format" in body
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
    yield lambda refuses_schema: made.append(_Engine(refuses_schema)) or made[-1]
    for each in made:
        each.server.shutdown()
        each.server.server_close()


def _widest_field():
    """The request field that the controller builds for the plan of a row that serves every tool and every read of the opening,
    with the recall on, which is the widest plan that a row sends."""
    kinds = reply_schema.served_kinds((), plan_schema.SURFACE_KINDS, True)
    return reply_schema.response_format(reply_schema.PLAN, reply_schema.plan_schema_of(kinds, reply_schema.served_modes(())))


def _check_code():
    """The code of the check as run_lines.sh holds it, the one heredoc of python whose request carries response_format."""
    script = RUN_LINES.read_text(encoding="utf-8")
    (code,) = [body for body in re.findall(r"python - \"\$\(endpoint_url[^\n]*<<'PY'[^\n]*\n(.*?)\nPY\n", script, re.S) if "response_format" in body]
    return code


def _run_check(url):
    """The check as the job runs it with the tree's Python, with the arguments that run_lines.sh gives it: the base URL, the served
    name and FORK, which here is this tree, so that the check imports the real reply schema."""
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "src")])}
    return subprocess.run([sys.executable, "-", url, "m", str(ROOT)], input=_check_code(), capture_output=True, text=True, cwd=ROOT, env=env,
                          timeout=300)


def _job(tmp_path, url, with_schema=True):
    """A stand-in tree for run_lines.sh whose endpoint file names url, with the files of the reply schema in it, or without the
    agent package when with_schema is off, so that the check of the job cannot build its request. Returns the tree, the environment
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


def test_the_check_sends_the_plan_schema_as_the_response_format_and_an_engine_that_takes_it_passes(engine):
    taking = engine(False)
    done = _run_check(taking.url)
    assert done.returncode == 0 and "OPENING_REPLY_SCHEMA_OK" in done.stdout, done.stderr
    (body,) = taking.bodies
    assert body["model"] == "m" and body["response_format"] == _widest_field()


def test_the_check_exits_with_status_2_and_names_the_status_when_the_engine_answers_the_bound_request_with_an_error(engine):
    refusing = engine(True)
    done = _run_check(refusing.url)
    assert done.returncode == 2 and "OPENING_REPLY_SCHEMA_REFUSED" in done.stderr and "400" in done.stderr, done.stderr
    assert ["response_format" in body for body in refusing.bodies] == [True]


def test_the_check_stops_nothing_when_no_engine_answers():
    done = _run_check(DEAD_PORT)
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
    assert [body.get("response_format") for body in taking.bodies] == [None, _widest_field()]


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
