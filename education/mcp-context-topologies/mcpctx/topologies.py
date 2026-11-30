"""Three ways to put MCP tools in front of a generalist coding agent.

All three answer the same question - "which tool do I call?" - and differ only
in *what the model can see when it decides*. That framing is the spine of the
whole teaching package, so the three classes below deliberately share one
interface and differ only in :meth:`route`.

===============  ============================  ==============================
topology         what enters the context       what it costs
===============  ============================  ==============================
``flat``         all 85 tool schemas           paid every turn, whether or not
                                               the tools are relevant
``subagent``     6 server cards, then the      cheap, but a wrong server
                 chosen server's schemas       choice is unrecoverable
``gateway``      3 meta-tool schemas, then     cheap and recoverable, but adds
                 the top-k retrieved schemas   a retriever you must evaluate
===============  ============================  ==============================

Two properties are reported separately and should never be conflated:

**Token cost** is a deterministic function of the schemas: we serialize exactly
what would enter the context and count it. No model is involved, so the numbers
reproduce on any machine. They are exact BPE counts when ``tiktoken`` is
available and estimator counts otherwise; :func:`mcpctx.tokens.backend` says
which, and you should quote it alongside any figure.

**Selection accuracy** requires a selector. Offline, BM25 stands in for the
model (see :mod:`mcpctx.retrieval` for why that proxy is defensible and where
it breaks). Pass any callable as ``selector`` to swap in a real LLM.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

from .corpus import Corpus
from .retrieval import BM25, hit_at_k, server_index, tool_index
from .tokens import count_tokens, tools_tokens

# --------------------------------------------------------------------------
# The gateway's meta-tools. These three schemas are the *entire* standing cost
# of the gateway topology, no matter how many servers sit behind it.
# --------------------------------------------------------------------------

GATEWAY_META_TOOLS = [
    {
        "name": "search_tools",
        "description": (
            "Search all connected MCP servers for tools matching a natural-language "
            "description of what you need. Returns tool names with one-line summaries. "
            "Call this first, before attempting any domain action."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What you are trying to do."},
                "k": {"type": "integer", "description": "How many candidates to return.", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "describe_tool",
        "description": (
            "Return the full input schema and documentation for one tool returned by "
            "search_tools. Call this before invoking a tool you have not used yet."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Qualified server.tool name."}},
            "required": ["name"],
        },
    },
    {
        "name": "call_tool",
        "description": "Invoke a tool by qualified name with an arguments object.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Qualified server.tool name."},
                "arguments": {"type": "object", "description": "Arguments matching the tool's schema."},
            },
            "required": ["name", "arguments"],
        },
    },
]


class Selector(Protocol):
    """Chooses among candidates. BM25 offline, an LLM when you have a key."""

    def __call__(self, query: str, candidates: Sequence[str], index: BM25, k: int) -> list[str]: ...


def bm25_selector(query: str, candidates: Sequence[str], index: BM25, k: int) -> list[str]:
    """Rank ``candidates`` by BM25 and return the top ``k``."""
    allowed = set(candidates)
    ranked = [(i, s) for i, s in index.search(query, k=len(index.ids)) if i in allowed]
    return [i for i, _ in ranked[:k]]


@dataclass
class RouteResult:
    """One task routed through one topology."""

    task_id: int
    topology: str
    predicted: list[str]
    gold: tuple[str, ...]
    prompt_tokens: int
    round_trips: int
    recoverable: bool = True
    notes: str = ""

    @property
    def correct(self) -> bool:
        return bool(self.predicted) and self.predicted[0] in self.gold

    @property
    def in_topk(self) -> bool:
        return hit_at_k(self.predicted, self.gold, len(self.predicted))


@dataclass
class Topology:
    """Base class. Subclasses implement :meth:`route`."""

    corpus: Corpus
    name: str = "base"
    selector: Callable = bm25_selector

    def standing_tokens(self) -> int:
        """Tokens present in context before the agent reads the user's request."""
        raise NotImplementedError

    def route(self, task) -> RouteResult:
        raise NotImplementedError

    def run(self, tasks) -> list[RouteResult]:
        return [self.route(t) for t in tasks]


@dataclass
class FlatTopology(Topology):
    """Every tool from every server, loaded up front. The default in most clients.

    This is not a straw man. It is what you get by adding servers to a config
    file and restarting, and it is correct in the sense that no capability is
    hidden. It simply does not scale: cost grows linearly in tool count and is
    paid on every single turn, including turns that use no tools at all.
    """

    name: str = "flat"

    def __post_init__(self) -> None:
        self._index = tool_index(self.corpus)
        self._all = [t.qualified_name for t in self.corpus.tools]

    def standing_tokens(self) -> int:
        return self.corpus.tokens

    def route(self, task, k: int = 5) -> RouteResult:
        pred = self.selector(task.text, self._all, self._index, k)
        return RouteResult(
            task_id=task.id,
            topology=self.name,
            predicted=pred,
            gold=task.gold,
            prompt_tokens=self.standing_tokens(),
            round_trips=1,
            recoverable=True,
            notes="all tools visible; nothing hidden, everything paid for",
        )


@dataclass
class SubAgentTopology(Topology):
    """An orchestrator picks a server; a sub-agent sees only that server's tools.

    The saving is real: the orchestrator reads six short cards instead of 85
    schemas, and the sub-agent pays only for the server it was handed.

    The risk is also real, and it is the lesson of this topology. Server choice
    happens on coarse card text, before any tool schema has been read. If the
    orchestrator routes "what sensors are fitted to Chiller 6?" to the
    vibration server, the sub-agent it spawns cannot see ``iot.installed_sensors``
    at all. It will answer confidently from the wrong server rather than report
    that it lacks the tool. We mark those results ``recoverable=False``, and
    notebook 03 is built around finding them.
    """

    name: str = "subagent"

    def __post_init__(self) -> None:
        self._sindex = server_index(self.corpus)
        self._tindex = tool_index(self.corpus)
        self._sids = [s.id for s in self.corpus.servers]

    def standing_tokens(self) -> int:
        """Six server cards. This is what the orchestrator holds all session."""
        return count_tokens(json.dumps([s.card() for s in self.corpus.servers]))

    def route(self, task, k: int = 5) -> RouteResult:
        chosen = self.selector(task.text, self._sids, self._sindex, 1)
        sid = chosen[0] if chosen else self._sids[0]
        server = self.corpus.server(sid)
        names = [t.qualified_name for t in server.tools]
        pred = self.selector(task.text, names, self._tindex, k)
        routed_right = sid in task.gold_servers
        return RouteResult(
            task_id=task.id,
            topology=self.name,
            predicted=pred,
            gold=task.gold,
            # orchestrator context + the one server the sub-agent expands
            prompt_tokens=self.standing_tokens() + tools_tokens(
                [
                    {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                    for t in server.tools
                ]
            ),
            round_trips=2,
            recoverable=routed_right,
            notes=f"routed to '{sid}'" + ("" if routed_right else " - gold tool not visible to sub-agent"),
        )


@dataclass
class GatewayTopology(Topology):
    """Three meta-tools in front of everything; schemas fetched on demand.

    The agent always sees ``search_tools``, ``describe_tool`` and ``call_tool``.
    It searches, gets back a handful of candidate names, expands only those,
    and calls one. Standing cost is constant in the number of servers, which is
    the property that makes this the only one of the three that scales.

    It is not free. You have added a retriever to your critical path, and a
    retriever that misses is just as fatal as a mis-routed sub-agent. The
    difference is that a gateway miss is *recoverable* - the agent can search
    again with different words, because the full catalog is still reachable.
    Notebook 04 measures both the recall and the recovery.
    """

    name: str = "gateway"
    k: int = 5

    def __post_init__(self) -> None:
        self._index = tool_index(self.corpus)
        self._all = [t.qualified_name for t in self.corpus.tools]
        self._meta = tools_tokens(GATEWAY_META_TOOLS)

    def standing_tokens(self) -> int:
        """Three schemas. Constant whether you connect 6 servers or 600."""
        return self._meta

    def route(self, task, k: int | None = None) -> RouteResult:
        k = k or self.k
        pred = self.selector(task.text, self._all, self._index, k)
        expanded = tools_tokens(
            [
                {
                    "name": self.corpus.by_name(p).name,
                    "description": self.corpus.by_name(p).description,
                    "input_schema": self.corpus.by_name(p).input_schema,
                }
                for p in pred
            ]
        )
        # search results are returned as one-line summaries before expansion
        summaries = count_tokens(
            json.dumps([{"name": p, "summary": self.corpus.by_name(p).description[:120]} for p in pred])
        )
        return RouteResult(
            task_id=task.id,
            topology=self.name,
            predicted=pred,
            gold=task.gold,
            prompt_tokens=self.standing_tokens() + summaries + expanded,
            round_trips=3,
            recoverable=True,
            notes=f"searched, expanded top-{k}; full catalog still reachable",
        )


def build_all(corpus: Corpus, selector: Callable = bm25_selector, k: int = 5):
    """The three topologies, wired to the same corpus and selector."""
    return {
        "flat": FlatTopology(corpus=corpus, selector=selector),
        "subagent": SubAgentTopology(corpus=corpus, selector=selector),
        "gateway": GatewayTopology(corpus=corpus, selector=selector, k=k),
    }


__all__ = [
    "GATEWAY_META_TOOLS", "RouteResult", "Topology", "FlatTopology",
    "SubAgentTopology", "GatewayTopology", "bm25_selector", "build_all",
]
