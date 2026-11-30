"""Token accounting for MCP tool definitions.

Every number this teaching package reports comes through :func:`count_tokens`.
We expose the estimator explicitly rather than hiding it, because the single
most common mistake learners make when they first measure context cost is to
quote a token figure without saying which tokenizer produced it.

Two backends:

``tiktoken``  exact BPE counts, used automatically when the package and its
              encoding file are available.
``heuristic`` a characters-per-token divisor, used offline.

The heuristic divisor is not the folklore 4.0. JSON tool schemas are dense in
punctuation, ``snake_case`` identifiers, and short keys, all of which tokenize
worse than prose. We calibrate the divisor in ``notebooks/01`` and default to
3.6, which is what that calibration yields on this corpus. Expect the heuristic
to sit within a few percent of the BPE count on schema text and to drift
further on natural prose.
"""

from __future__ import annotations

import json
from typing import Any, Iterable

#: Characters per token for JSON tool-schema text. See module docstring.
SCHEMA_CHARS_PER_TOKEN = 3.6

_ENCODER = None
_BACKEND = None


def _load_encoder():
    """Try to bring up a real BPE tokenizer; fall back silently."""
    global _ENCODER, _BACKEND
    if _BACKEND is not None:
        return _ENCODER
    try:
        import tiktoken

        _ENCODER = tiktoken.get_encoding("cl100k_base")
        _BACKEND = "tiktoken/cl100k_base"
    except Exception:
        _ENCODER = None
        _BACKEND = f"heuristic/chars-per-token={SCHEMA_CHARS_PER_TOKEN}"
    return _ENCODER


def backend() -> str:
    """Name of the active counting backend. Print this next to any figure."""
    _load_encoder()
    return _BACKEND


def count_tokens(text: str) -> int:
    """Token count for ``text`` under the active backend."""
    enc = _load_encoder()
    if enc is not None:
        return len(enc.encode(text))
    return round(len(text) / SCHEMA_CHARS_PER_TOKEN)


def serialize_tool(tool: dict[str, Any]) -> str:
    """Render one tool the way a client puts it on the wire.

    Clients differ in the exact envelope, so absolute token counts shift a
    little between vendors. The *ratios* between topologies, which is what the
    lessons actually turn on, are stable under that variation. Notebook 01 has
    an exercise that makes learners confirm this for themselves.
    """
    return json.dumps(
        {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "input_schema": tool.get("input_schema", {}),
        },
        separators=(",", ":"),
    )


def tool_tokens(tool: dict[str, Any]) -> int:
    """Context cost of exposing a single tool definition."""
    return count_tokens(serialize_tool(tool))


def tools_tokens(tools: Iterable[dict[str, Any]]) -> int:
    """Context cost of exposing a collection of tool definitions."""
    return sum(tool_tokens(t) for t in tools)
