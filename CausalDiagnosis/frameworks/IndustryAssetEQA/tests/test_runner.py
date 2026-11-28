"""Controls for the reusable loop and real isolated MCP transport."""

import copy
import importlib.util
import json
import threading
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from CausalDiagnosis.agents.utils import idle_hook
from CausalDiagnosis.agents.utils.tool_call_loop import run_tool_loop


class FakeSessions:
    """Listed tools whose answers end the episode at the call that reaches cap, as an environment with a step cap does."""

    def __init__(self, cap=None):
        self.tools = {"example": [SimpleNamespace(name=name, description="Example tool", inputSchema={"type": "object"})
                                  for name in ("sample_sensor", "file_answer")]}
        self.calls = []
        self.cap = cap

    async def call(self, server, tool, arguments):
        self.calls.append((server, tool, arguments))
        over = self.cap is not None and len(self.calls) >= self.cap
        return json.dumps({"accepted": tool == "file_answer", "episode_over": over}), False


def never_ended(tool, text, is_error):
    return False


def episode_over(tool, text, is_error):
    return json.loads(text)["episode_over"]


def repeating_model(text, count=10):
    """A model that gives the same reply count times and then fails, so a loop that the environment does not end stops with
    an error instead of running on."""
    left = iter(range(count))

    async def ask(messages):
        if next(left, None) is None:
            raise RuntimeError("fixture model exhausted")
        return {"text": text}
    return ask


class LoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_tool_and_bad_json_make_no_call_then_a_valid_submission_ends(self):
        replies = iter(['not JSON', '{"tool":"invented","args":{}}',
                        '{"tool":"sample_sensor","args":{"value":NaN}}',
                        '{"tool":"sample_sensor","args":{}}', '{"tool":"file_answer","args":{}}'])
        sessions, checkpoints, idle = FakeSessions(), [], []

        async def ask(messages):
            return {"text": next(replies)}

        def finish(tool, args, text, is_error):
            return {"answer": "example"} if tool == "file_answer" else None

        with idle_hook.bound(lambda: idle.append("no_call") and False):
            result = await run_tool_loop(ask, sessions, {"question": "example"}, instructions="Use observations.",
                                         finish=finish, ended=never_ended, checkpoint=checkpoints.append)
        self.assertEqual(result["end"], "submitted")
        self.assertEqual([call[1] for call in sessions.calls], ["sample_sensor", "file_answer"])
        self.assertEqual(len(result["model_calls"]), 5)
        self.assertEqual(idle, ["no_call"] * 3)
        self.assertEqual(checkpoints[0]["model_calls"][0].get("response"), None)
        self.assertEqual(checkpoints[-1]["end"], "submitted")

    async def test_model_failure_retains_the_observation_and_failed_request(self):
        sessions = FakeSessions()

        async def ask(messages):
            if len(messages) > 2:
                raise RuntimeError("fixture failure")
            return {"text": '{"tool":"sample_sensor","args":{}}'}

        result = await run_tool_loop(ask, sessions, {}, instructions="Use observations.",
                                     finish=lambda *args: None, ended=never_ended, checkpoint=lambda result: None)
        self.assertEqual(result["end"], "error")
        self.assertEqual(len(result["model_calls"]), 2)
        self.assertEqual(len(result["trajectory"]), 1)
        self.assertIn("response", result["trajectory"][0])

    async def test_the_environment_ends_the_episode_at_its_cap_without_a_submission(self):
        sessions = FakeSessions(cap=2)
        result = await run_tool_loop(repeating_model('{"tool":"sample_sensor","args":{}}'), sessions, {}, instructions="Use observations.",
                                     finish=lambda *args: None, ended=episode_over, checkpoint=lambda result: None)
        self.assertEqual(result["end"], "episode_over")
        self.assertIsNone(result["answer"])
        self.assertEqual((len(sessions.calls), len(result["model_calls"])), (2, 2))

    async def test_a_turn_without_a_call_takes_the_idle_step_until_the_environment_ends_the_episode(self):
        sessions, idle = FakeSessions(), []
        with idle_hook.bound(lambda: idle.append("no_call") or len(idle) == 3):
            result = await run_tool_loop(repeating_model("not JSON"), sessions, {}, instructions="Use observations.",
                                         finish=lambda *args: None, ended=episode_over, checkpoint=lambda result: None)
        self.assertEqual(result["end"], "episode_over", result["error"])
        self.assertEqual((len(result["model_calls"]), len(idle), len(sessions.calls)), (3, 3, 0))

    def test_the_code_record_of_a_run_holds_the_loop_and_the_adapter(self):
        from CausalDiagnosis.frameworks.IndustryAssetEQA.runner import code_files, digest
        from CausalDiagnosis.utils.paths import ROOT

        files = code_files()
        for path in ("CausalDiagnosis/agents/utils/tool_call_loop.py", "CausalDiagnosis/frameworks/IndustryAssetEQA/runner.py"):
            self.assertEqual(files[path], digest(ROOT / path))

    async def test_duplicate_tool_names_are_refused_before_model_access(self):
        sessions = FakeSessions()
        sessions.tools["other"] = sessions.tools["example"]
        with self.assertRaisesRegex(ValueError, "duplicate listed tool"):
            await run_tool_loop(None, sessions, {}, instructions="",
                                finish=lambda *args: None, ended=never_ended, checkpoint=lambda result: None)


def question_files(directory):
    fact = {"fact_id": "fact_a", "features": [{"name": "reading_mean", "value": 12.5}],
            "label": "private_label", "failure_component": "private_component"}
    question = {"qa_id": "question_a", "fact_id": "fact_a", "task_type": "descriptive", "question": "What is the mean?",
                "direct_answer": "private_reference", "reasoning_answer": "private_reasoning"}
    facts, questions = directory / "facts.jsonl", directory / "qa.jsonl"
    facts.write_text(json.dumps(fact), encoding="utf-8")
    questions.write_text(json.dumps(question), encoding="utf-8")
    return facts, questions


@unittest.skipUnless(importlib.util.find_spec("mcp"), "the MCP dependency is needed for process integration")
class MCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_mcp_submission_and_partial_run_records(self):
        from CausalDiagnosis.frameworks.IndustryAssetEQA.runner import run_questions

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            facts, questions = question_files(directory)
            prompts = []

            async def ask(messages):
                prompts.append(copy.deepcopy(messages))
                if len(messages) == 2:
                    step = {"tool": "read_fact", "args": {}}
                else:
                    observed = json.loads(json.loads(messages[-1]["content"])["result"])["result"]
                    answer = {"direct_answer": str(observed["features"][0]["value"]),
                              "reasoning_answer": "The released measurement gives the mean.", "confidence": 1.0,
                              "provenance": {"fact_id": observed["fact_id"], "features": [observed["features"][0]["name"]]}}
                    step = {"tool": "submit_answer", "args": {"answer": answer}}
                return {"text": json.dumps(step), "usage": None}

            out = directory / "run"
            meta = await run_questions(facts, questions, ["question_a"], out, sqlite=False, ask=ask,
                                       settings={"backend": "artificial_model"}, max_steps=2)
            self.assertEqual(meta["status"], "completed")
            self.assertEqual(meta["environment"], {"max_steps": 2})
            result = json.loads((out / "episode_00000/result.json").read_text())
            self.assertEqual(result["end"], "submitted", result)
            self.assertEqual(result["environment"], {"max_steps": 2, "steps": 2, "end": "submitted"})
            self.assertEqual(result["answer"]["direct_answer"], "12.5")
            self.assertTrue(result["checks"]["provenance_ok"])
            self.assertTrue((out / "episode_00000/transcript.jsonl").is_file())
            self.assertNotIn("private", json.dumps(prompts))
            transcript = [json.loads(line) for line in (out / "episode_00000/transcript.jsonl").read_text().splitlines()]
            self.assertTrue(any(row.get("kind") == "list" for row in transcript))
            self.assertEqual([row.get("tool") for row in transcript if row.get("tool")], ["read_fact", "submit_answer"])
            with self.assertRaisesRegex(ValueError, "must be new"):
                await run_questions(facts, questions, ["question_a"], out, sqlite=False, ask=ask, settings={}, max_steps=2)

            async def failing(messages):
                if len(messages) > 2:
                    raise RuntimeError("fixture failure")
                return {"text": '{"tool":"read_fact","args":{}}'}

            failed = directory / "failed"
            meta = await run_questions(facts, questions, ["question_a"], failed, sqlite=False, ask=failing,
                                       settings={"backend": "artificial_model"}, max_steps=2)
            self.assertEqual(meta["status"], "incomplete")
            partial = json.loads((failed / "episode_00000/result.json").read_text())
            self.assertEqual(len(partial["trajectory"]), 1)
            self.assertEqual(partial["error"]["type"], "RuntimeError")
            self.assertEqual(partial["environment"], {"max_steps": 2, "steps": 1, "end": None})

    async def test_the_environment_declares_and_enforces_the_step_cap_with_and_without_calls(self):
        """A model that reads the fact every turn, a model that never makes a call and a model whose every call the schema of
        the tool refuses all end when the environment ends the episode at its step cap; neither the loop nor the runner bounds
        them, and the cap stands in the listed description."""
        from CausalDiagnosis.frameworks.IndustryAssetEQA.episode import read_state
        from CausalDiagnosis.frameworks.IndustryAssetEQA.runner import run_questions

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            facts, questions = question_files(directory)
            for name, reply, cap, tools in (("reads", '{"tool":"read_fact","args":{}}', 3, ["read_fact"] * 3),
                                            ("never_calls", "not JSON", 2, []),
                                            ("schema_refused", '{"tool":"submit_answer","args":{}}', 2, ["submit_answer"] * 2)):
                prompts = []
                model = repeating_model(reply)

                async def ask(messages, model=model, prompts=prompts):
                    prompts.append(messages)
                    return await model(messages)

                out = directory / name
                meta = await run_questions(facts, questions, ["question_a"], out, sqlite=False, ask=ask,
                                           settings={"backend": "artificial_model"}, max_steps=cap)
                result = json.loads((out / "episode_00000/result.json").read_text())
                self.assertEqual(result["end"], "episode_over", (name, result["error"]))
                self.assertEqual(meta["status"], "incomplete")
                self.assertEqual(result["environment"], {"max_steps": cap, "steps": cap, "end": "max_steps"})
                self.assertEqual(len(result["model_calls"]), cap)
                self.assertEqual([record["tool"] for record in result["trajectory"]], tools)
                state = read_state(out / "episode_00000")
                self.assertEqual([call.get("tool", call.get("event")) for call in state["calls"]], tools or ["no_call"] * cap)
                self.assertIn(f"Step cap: {cap} steps.", prompts[0][0]["content"])


@unittest.skipUnless(importlib.util.find_spec("openai"), "the chat client dependency is needed")
class ModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_client_sends_json_steps_without_a_native_tool_parser(self):
        from CausalDiagnosis.frameworks.IndustryAssetEQA.model import ChatModel

        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append({"path": self.path, "body": body})
                response = {"id": "fixture", "object": "chat.completion", "created": 0, "model": "fixture",
                            "choices": [{"index": 0, "finish_reason": "stop",
                                         "message": {"role": "assistant", "content": '{"tool":"read_fact","args":{}}'}}],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
                content = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        model = ChatModel("fixture", f"http://127.0.0.1:{server.server_port}/v1", "fixture-key", 0.0)
        try:
            response = await model([{"role": "user", "content": "Return a JSON step."}])
        finally:
            await model.close()
            server.shutdown()
            server.server_close()
            worker.join()
        self.assertEqual(json.loads(response["text"])["tool"], "read_fact")
        self.assertEqual(requests[0]["path"], "/v1/chat/completions")
        self.assertNotIn("tools", requests[0]["body"])
        self.assertEqual(requests[0]["body"]["model"], "fixture")


if __name__ == "__main__":
    unittest.main()
