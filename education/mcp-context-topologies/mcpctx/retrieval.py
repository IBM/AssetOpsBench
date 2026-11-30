"""A small BM25 retriever, used two ways in this package.

**As the gateway's index.** A real MCP gateway retrieves candidate tools for a
query before any schema is loaded. BM25 over tool text is the simplest thing
that works, and being simple it is inspectable: learners can see exactly why a
tool was or was not retrieved, which an embedding model does not offer.

**As a stand-in selector.** Notebooks 02-04 need *something* to pick a tool so
that accuracy can be measured without an API key. BM25 plays that role, and we
are explicit that it is a proxy for the model's attention, not a model. It is a
useful proxy because it shares the failure mode we are teaching: when many
tools use the same vocabulary, lexical overlap stops discriminating between
them. Every notebook that uses it ships an optional cell that swaps in a real
LLM, and notebook 05 asks learners to compare the two.

Pure Python plus numpy. No network, no model download.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

_TOKEN = re.compile(r"[a-z0-9]+")

# Words that appear in nearly every industrial tool description and therefore
# carry almost no discriminative signal. Notebook 04 has learners edit this
# list and watch retrieval quality move.
STOPWORDS = frozenset(
    """a an the of for and or to in on at by with from is are be return returns
    list lists get gets fetch fetches compute computes one all any given this
    that it its as into out over per each their there when where which
    optional default none true false str int float bool dict""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, split ``snake_case``, drop stopwords."""
    return [w for w in _TOKEN.findall(text.lower()) if w not in STOPWORDS and len(w) > 1]


@dataclass
class BM25:
    """Okapi BM25 over a fixed document set.

    ``k1`` controls term-frequency saturation, ``b`` controls length
    normalization. The defaults are the standard ones; notebook 04 makes
    learners sweep them, because the honest lesson is that a retriever you
    have not tuned is a retriever whose recall you do not know.
    """

    docs: Sequence[str]
    ids: Sequence[str]
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        self._toks = [tokenize(d) for d in self.docs]
        self._len = [len(t) for t in self._toks]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        self._tf = [Counter(t) for t in self._toks]
        df: Counter[str] = Counter()
        for t in self._toks:
            df.update(set(t))
        n = len(self._toks)
        self._idf = {
            w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()
        }

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            dl = self._len[i] or 1
            for w in q:
                f = tf.get(w, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self._avg or 1))
                s += self._idf.get(w, 0.0) * f * (self.k1 + 1) / denom
            out.append(s)
        return out

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """Top-``k`` ``(id, score)`` pairs, highest first."""
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: -sc[i])[:k]
        return [(self.ids[i], sc[i]) for i in order]

    def explain(self, query: str, doc_id: str) -> list[tuple[str, float]]:
        """Per-term contribution to one document's score. For teaching *why*."""
        i = list(self.ids).index(doc_id)
        tf, dl = self._tf[i], self._len[i] or 1
        rows = []
        for w in tokenize(query):
            f = tf.get(w, 0)
            if not f:
                rows.append((w, 0.0))
                continue
            denom = f + self.k1 * (1 - self.b + self.b * dl / (self._avg or 1))
            rows.append((w, self._idf.get(w, 0.0) * f * (self.k1 + 1) / denom))
        return sorted(rows, key=lambda r: -r[1])


def tool_index(corpus) -> BM25:
    """BM25 over individual tool definitions - what a gateway indexes."""
    tools = corpus.tools
    return BM25(
        docs=[t.searchable_text() for t in tools],
        ids=[t.qualified_name for t in tools],
    )


def server_index(corpus) -> BM25:
    """BM25 over server cards - what a sub-agent orchestrator routes on.

    Note what is lost here. A server card names its tools but cannot carry
    every tool's parameters and description, so fine-grained capability is
    blurred into a coarse summary. Notebook 03 measures the cost of that blur.
    """
    return BM25(
        docs=[s.card() for s in corpus.servers],
        ids=[s.id for s in corpus.servers],
    )


def recall_at_k(retrieved: Sequence[str], gold: Sequence[str], k: int) -> float:
    """Fraction of gold items appearing in the top ``k``."""
    top = set(retrieved[:k])
    return len([g for g in gold if g in top]) / max(1, len(gold))


def hit_at_k(retrieved: Sequence[str], gold: Sequence[str], k: int) -> bool:
    """Did *any* gold item make the top ``k``? The metric a gateway lives on."""
    return bool(set(retrieved[:k]) & set(gold))


__all__ = [
    "BM25", "tokenize", "STOPWORDS", "tool_index", "server_index",
    "recall_at_k", "hit_at_k",
]
