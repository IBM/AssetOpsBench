"""mcpctx - teaching materials for MCP tool-routing topologies.

Companion code for the NeurIPS 2026 Education Track resource
"Where Did My Context Go?".

Everything here runs offline. The tool corpus is a verbatim extraction of 85
MCP tool schemas from six AssetOpsBench servers, shipped as JSON, so no
notebook needs a network connection, an API key, or a running server.
"""

from .corpus import Corpus, Server, Tool, context_share, load_corpus
from .retrieval import BM25, hit_at_k, recall_at_k, server_index, tool_index
from .tasks import CONFUSABLE_CLUSTERS, TASKS, Task, by_difficulty
from .tokens import backend, count_tokens, tool_tokens, tools_tokens
from .topologies import (
    FlatTopology,
    GatewayTopology,
    RouteResult,
    SubAgentTopology,
    bm25_selector,
    build_all,
)

__version__ = "1.0.0"

__all__ = [
    "Corpus", "Server", "Tool", "load_corpus", "context_share",
    "BM25", "tool_index", "server_index", "recall_at_k", "hit_at_k",
    "TASKS", "Task", "by_difficulty", "CONFUSABLE_CLUSTERS",
    "count_tokens", "tool_tokens", "tools_tokens", "backend",
    "FlatTopology", "SubAgentTopology", "GatewayTopology",
    "RouteResult", "build_all", "bm25_selector",
    "__version__",
]
