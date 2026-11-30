"""The tool corpus: 85 real MCP tool definitions from six AssetOpsBench servers.

The corpus ships as JSON so every notebook runs with no network, no API key,
no CouchDB, and no running MCP servers. Schemas were extracted verbatim by
calling ``list_tools()`` on each FastMCP server module. The ``provenance``
key inside ``mcpctx/data/tool_corpus.json`` records how and when, and
``scripts/extract_corpus.py`` is the extractor if you want to point it at
your own servers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .tokens import tool_tokens, tools_tokens

_PACKAGED = Path(__file__).resolve().parent / "data" / "tool_corpus.json"
_REPO = Path(__file__).resolve().parents[1] / "assets" / "tool_corpus.json"


def default_corpus_path() -> Path:
    """Where the shipped corpus lives.

    The corpus is package data, so it is found whether ``mcpctx`` was pip
    installed, added to ``sys.path``, or is simply the directory next door.
    The repository copy under ``assets/`` is kept as a fallback for anyone
    who edited that file by hand.
    """
    if _PACKAGED.exists():
        return _PACKAGED
    if _REPO.exists():
        return _REPO
    raise FileNotFoundError(
        "tool_corpus.json not found. Expected it at "
        f"{_PACKAGED} or {_REPO}. Reinstall mcpctx, or pass an explicit path "
        "to load_corpus()."
    )


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    server: str

    @property
    def qualified_name(self) -> str:
        """``server.tool`` - how a gateway or sub-agent addresses this tool."""
        return f"{self.server}.{self.name}"

    @property
    def tokens(self) -> int:
        return tool_tokens(
            {
                "name": self.name,
                "description": self.description,
                "input_schema": self.input_schema,
            }
        )

    def searchable_text(self) -> str:
        """Text a retriever indexes: name, description, and parameter names."""
        params = list((self.input_schema or {}).get("properties", {}).keys())
        readable = self.name.replace("_", " ")
        return f"{readable} {self.description} {' '.join(params)}"


@dataclass(frozen=True)
class Server:
    id: str
    title: str
    description: str
    tools: list[Tool] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return sum(t.tokens for t in self.tools)

    def card(self) -> str:
        """The one-paragraph server card a router sees instead of 41 schemas.

        This is the whole idea behind both mitigations in this package: a
        router can often pick the right *server* from a sentence, and only
        then pay for the tools inside it.
        """
        names = ", ".join(t.name for t in self.tools)
        return f"{self.id}: {self.title}. {self.description} Tools: {names}"


@dataclass(frozen=True)
class Corpus:
    servers: list[Server]
    provenance: dict[str, Any]

    @property
    def tools(self) -> list[Tool]:
        return [t for s in self.servers for t in s.tools]

    @property
    def n_tools(self) -> int:
        return len(self.tools)

    @property
    def tokens(self) -> int:
        """Total context cost of flat exposure: every tool, always loaded."""
        return sum(s.tokens for s in self.servers)

    def by_name(self, qualified: str) -> Tool:
        for t in self.tools:
            if t.qualified_name == qualified:
                return t
        raise KeyError(qualified)

    def server(self, sid: str) -> Server:
        for s in self.servers:
            if s.id == sid:
                return s
        raise KeyError(sid)

    def summary_rows(self) -> list[tuple[str, int, int]]:
        return [(s.id, len(s.tools), s.tokens) for s in self.servers]


def load_corpus(path: str | Path | None = None) -> Corpus:
    """Load the shipped corpus (or your own extraction)."""
    p = Path(path) if path else default_corpus_path()
    raw = json.loads(p.read_text())
    servers = [
        Server(
            id=s["id"],
            title=s["title"],
            description=s["description"],
            tools=[
                Tool(
                    name=t["name"],
                    description=t.get("description", "") or "",
                    input_schema=t.get("input_schema", {}) or {},
                    server=s["id"],
                )
                for t in s["tools"]
            ],
        )
        for s in raw["servers"]
    ]
    return Corpus(servers=servers, provenance=raw.get("provenance", {}))


def context_share(tokens: int, window: int = 200_000) -> float:
    """Fraction of a context window consumed, as a percentage.

    Reporting the share rather than the raw count is the habit we want
    learners to build: 21k tokens means nothing until you say 21k of what.
    """
    return 100.0 * tokens / window


__all__ = ["Tool", "Server", "Corpus", "load_corpus", "context_share",
           "tools_tokens", "default_corpus_path"]
