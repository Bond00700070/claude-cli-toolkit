"""Long-context manager.

Strategy:
  - Keep an in-memory list of conversation turns plus a "rolling summary".
  - Estimate token counts cheaply (chars/4) — this is a budget heuristic, not
    a billing measurement.
  - When the running token estimate exceeds the configured trigger, replace
    the oldest non-summary messages with a single summary block produced by
    asking Claude itself to summarize them.
  - On retrieval, score historical turns with BM25 against the latest user
    query and inject the top-k as a "relevant earlier context" preamble.

This lets the model handle very long sessions or large bodies of source text
within whatever context window the underlying model actually supports.
"""

from __future__ import annotations

import dataclasses
import math
import re
import typing as t


def estimate_tokens(text: str) -> int:
    # Rough heuristic; good enough for budget bookkeeping.
    return max(1, len(text) // 4)


@dataclasses.dataclass
class Turn:
    role: str        # "user" | "assistant" | "system"
    content: str
    tokens: int = 0

    def __post_init__(self) -> None:
        if not self.tokens:
            self.tokens = estimate_tokens(self.content)


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(s: str) -> list[str]:
    return [w.lower() for w in _TOKEN_RE.findall(s)]


class BM25Index:
    """Tiny in-memory BM25 index over a list of documents.

    Not optimized; meant for thousands of turns, not millions.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: list[list[str]] = []
        self.df: dict[str, int] = {}
        self.avgdl: float = 0.0

    def add(self, doc: str) -> int:
        toks = _tokenize(doc)
        idx = len(self.docs)
        self.docs.append(toks)
        for term in set(toks):
            self.df[term] = self.df.get(term, 0) + 1
        total = sum(len(d) for d in self.docs)
        self.avgdl = total / len(self.docs)
        return idx

    def query(self, q: str, top_k: int = 5) -> list[tuple[int, float]]:
        if not self.docs:
            return []
        q_terms = _tokenize(q)
        n = len(self.docs)
        scores: list[float] = [0.0] * n
        for i, doc in enumerate(self.docs):
            dl = len(doc) or 1
            for term in q_terms:
                df = self.df.get(term, 0)
                if df == 0:
                    continue
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                tf = doc.count(term)
                denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                scores[i] += idf * ((tf * (self.k1 + 1)) / (denom or 1))
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(i, s) for i, s in ranked[:top_k] if s > 0.0]


class ConversationManager:
    """Maintains a rolling conversation with summarization + BM25 retrieval."""

    def __init__(
        self,
        *,
        trigger_tokens: int = 50_000,
        summary_target_tokens: int = 2_000,
        retrieval_top_k: int = 5,
    ):
        self.trigger_tokens = trigger_tokens
        self.summary_target_tokens = summary_target_tokens
        self.retrieval_top_k = retrieval_top_k
        self.turns: list[Turn] = []
        self.summary: str | None = None
        self._index = BM25Index()
        self._index_offsets: list[int] = []  # maps BM25 doc idx -> turns idx

    @property
    def total_tokens(self) -> int:
        s = sum(t.tokens for t in self.turns)
        if self.summary:
            s += estimate_tokens(self.summary)
        return s

    def add_turn(self, role: str, content: str) -> Turn:
        turn = Turn(role=role, content=content)
        self.turns.append(turn)
        offset = self._index.add(content)
        self._index_offsets.append(len(self.turns) - 1)
        _ = offset
        return turn

    def needs_compaction(self) -> bool:
        return self.total_tokens > self.trigger_tokens

    def compact(self, summarize: t.Callable[[list[Turn], str | None], str]) -> None:
        """Replace the oldest half of non-summary turns with a fresh summary.

        `summarize(turns_to_compact, prior_summary)` -> new summary string.
        Caller supplies the summarizer (typically a Claude call) so this
        module stays free of network dependencies and easy to test.
        """
        if not self.turns:
            return
        cutoff = max(1, len(self.turns) // 2)
        to_compact = self.turns[:cutoff]
        kept = self.turns[cutoff:]
        new_summary = summarize(to_compact, self.summary)
        self.summary = new_summary
        self.turns = kept
        # Rebuild the BM25 index from kept turns.
        self._index = BM25Index()
        self._index_offsets = []
        for i, t_ in enumerate(self.turns):
            self._index.add(t_.content)
            self._index_offsets.append(i)

    def render_for_model(self, latest_query: str | None = None) -> tuple[str | None, list[Turn]]:
        """Return (system_preamble, ordered_turns) ready to be sent to the model.

        The system preamble (if any) contains the rolling summary plus the
        top-k earlier turns most relevant to `latest_query`.
        """
        preamble_parts: list[str] = []
        if self.summary:
            preamble_parts.append("## Earlier conversation summary\n" + self.summary)

        if latest_query:
            ranked = self._index.query(latest_query, top_k=self.retrieval_top_k)
            seen: set[int] = set()
            relevant: list[Turn] = []
            for doc_idx, _score in ranked:
                turn_idx = self._index_offsets[doc_idx]
                if turn_idx in seen:
                    continue
                seen.add(turn_idx)
                relevant.append(self.turns[turn_idx])
            if relevant:
                rendered = "\n\n".join(f"[{t_.role}] {t_.content}" for t_ in relevant)
                preamble_parts.append(
                    "## Possibly-relevant earlier turns (retrieved)\n" + rendered
                )

        preamble = "\n\n".join(preamble_parts) if preamble_parts else None
        return preamble, list(self.turns)
