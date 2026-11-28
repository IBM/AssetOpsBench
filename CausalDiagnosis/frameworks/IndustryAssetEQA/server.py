"""Expose the public task, a fact read and an answer submission over MCP."""

import json

import mcp.types as types
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from CausalDiagnosis.mcp_servers.utils.transcript_hooks import lowlevel_of, sent_text, transcribed


TASK_TEXT = """Read the question. Read its fact before submitting an answer.

Submission accepts direct_answer and reasoning_answer as nonempty strings,
provenance with fact_id and a nonempty features list, and confidence from
zero to one. Source file and row may also be cited. Accepted submission
ends the episode. Structural and provenance checks do not judge quality.
Step cap: {max_steps} steps. Every tool call takes one step, refused ones
included, and so does a turn without a call. The step that reaches the cap
ends the episode. Every answer gives steps_left and episode_over.
"""


def counted(app, episode):
    """Every call takes its step, also one that the package refuses before the tool runs, such as an argument that the
    schema of the tool refuses: it becomes a refusal of the episode, counted and answered with the steps left. A tool of the
    episode counts its own step and answers without the error mark, so an answer with the mark is a call that the episode
    has not counted."""
    handlers = lowlevel_of(app).request_handlers
    calling = handlers[types.CallToolRequest]

    async def call_tool(request):
        result = await calling(request)
        answer = result.root
        if not (isinstance(answer, types.CallToolResult) and answer.isError):
            return result
        refused = episode.refuse(request.params.name, request.params.arguments or {}, sent_text(answer))
        return types.ServerResult(types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(refused))]))

    handlers[types.CallToolRequest] = call_tool
    return app


def build_server(episode, folder):
    """Bind a transcribed server to one question without evaluator references."""
    app = FastMCP("maintenance_qa")

    @app.tool(annotations=ToolAnnotations(readOnlyHint=True), description=TASK_TEXT.format(max_steps=episode.max_steps))
    def get_task() -> dict:
        return episode.get_task()

    @app.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def read_fact() -> dict:
        """Read the measurements and source metadata for this question."""
        return episode.read_fact()

    @app.tool(annotations=ToolAnnotations(readOnlyHint=False))
    def submit_answer(answer: dict) -> dict:
        """Submit a structured answer after reading the fact, ending on acceptance."""
        return episode.submit_answer(answer)

    return transcribed(counted(app, episode), folder, "maintenance_qa", keep_text=True)
