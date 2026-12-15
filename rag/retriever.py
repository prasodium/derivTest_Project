"""Retrieval: BM25 (lexical), embedding cosine (dense), and RRF hybrid fusion.

Chunks are scored, then aggregated to document level (best chunk per document) so the
top-k list holds k distinct documents.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from .ingest import Chunk
from .text import content_tokens, unique_in_order


class BM25:
    def __init__(self, docs_tokens: list[tuple[str, ...]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = [Counter(toks) for toks in docs_tokens]
        self.lengths = [len(toks) for toks in docs_tokens]
        self.n = len(docs_tokens)
        self.avgdl = (sum(self.lengths) / self.n) if self.n else 0.0
        self.df: Counter[str] = Counter()
        for toks in docs_tokens:
            self.df.update(set(toks))

    def idf(self, term: str) -> float:
        n_t = self.df.get(term, 0)
        return math.log(1 + (self.n - n_t + 0.5) / (n_t + 0.5))

    def scores(self, query_terms: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.tf, self.lengths):
            s = 0.0
            for t in query_terms:
                f = tf.get(t, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
                    s += self.idf(t) * f * (self.k1 + 1) / denom
            out.append(s)
        return out

    @property
    def vocabulary(self) -> set[str]:
        return set(self.df)


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _ranks(scores: list[float], ids: list[str]) -> list[int]:
    """1-based rank per position; ties broken by id for determinism."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], ids[i]))
    ranks = [0] * len(scores)
    for r, i in enumerate(order, start=1):
        ranks[i] = r
    return ranks


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        method: str = "bm25",
        chunk_vectors: list[list[float]] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
    ) -> None:
        if method in ("dense", "hybrid") and chunk_vectors is None:
            raise ValueError(f"{method} retrieval needs chunk embeddings")
        self.chunks = chunks
        self.method = method
        self.vectors = chunk_vectors
        self.rrf_k = rrf_k
        self.bm25 = BM25([c.index_tokens for c in chunks], k1=k1, b=b)

    def _top_docs(self, scores: list[float], k: int) -> list[str]:
        best: dict[str, float] = {}
        for c, s in zip(self.chunks, scores):
            if c.doc_id not in best or s > best[c.doc_id]:
                best[c.doc_id] = s
        return [d for d, _ in sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]

    def retrieve(self, question: str, top_k: int, query_vector: list[float] | None = None) -> dict[str, Any]:
        q_terms = unique_in_order(content_tokens(question))
        q_set = set(q_terms)
        ids = [c.chunk_id for c in self.chunks]

        bm25 = self.bm25.scores(q_terms)
        coverage = [
            (len(q_set & set(c.index_tokens)) / len(q_set)) if q_set else 0.0 for c in self.chunks
        ]
        dense = None
        if self.vectors is not None and query_vector is not None:
            dense = [cosine(query_vector, v) for v in self.vectors]

        if self.method == "hybrid" and dense is not None:
            bm_rank, de_rank = _ranks(bm25, ids), _ranks(dense, ids)
            fused = [
                (1 / (self.rrf_k + bm_rank[i]) if bm25[i] > 0 else 0.0) + 1 / (self.rrf_k + de_rank[i])
                for i in range(len(self.chunks))
            ]
        elif self.method == "dense" and dense is not None:
            fused = list(dense)
        else:
            fused = list(bm25)

        # Aggregate to doc level: best chunk per document by fused score.
        best: dict[str, int] = {}
        for i, c in enumerate(self.chunks):
            j = best.get(c.doc_id)
            if j is None or (fused[i], -i) > (fused[j], -j):
                best[c.doc_id] = i
        ranked = sorted(best.values(), key=lambda i: (-fused[i], self.chunks[i].doc_id))[:top_k]

        results = []
        for rank, i in enumerate(ranked, start=1):
            c = self.chunks[i]
            results.append(
                {
                    "rank": rank,
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "chunk_id": c.chunk_id,
                    "chunk_text": c.text,
                    "score": round(fused[i], 6),
                    "bm25": round(bm25[i], 4),
                    "dense": round(dense[i], 4) if dense is not None else None,
                    "coverage": round(coverage[i], 4),
                }
            )

        vocab = self.bm25.vocabulary
        return {
            "query_terms": q_terms,
            "terms_not_in_kb": [t for t in q_terms if t not in vocab],
            "results": results,
            "diagnostics": {
                "bm25_top": self._top_docs(bm25, top_k),
                "dense_top": self._top_docs(dense, top_k) if dense is not None else None,
            },
        }
