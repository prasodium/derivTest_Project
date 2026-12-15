"""Single-question service for interactive use (the Streamlit chat UI).

It runs exactly the same steps as the batch pipeline, for one question at a time:
retrieve -> evidence gate -> generate (semantic cache / LLM / extractive) -> validation gate.
The index and embeddings are built once, when the service is created.
"""

from __future__ import annotations

import logging
from typing import Any

from .config import Settings
from .generator import ExtractiveGenerator, OpenAIGenerator, assess_evidence, fallback_draft
from .ingest import build_chunks
from .io_utils import Document, load_documents
from .pipeline import finalize, resolve_retriever, resolve_runtime
from .retriever import Retriever
from .semantic_cache import SemanticAnswerCache

log = logging.getLogger(__name__)


class RAGService:
    def __init__(self, settings: Settings, docs: list[Document] | None = None) -> None:
        self.settings = s = settings
        self.runtime = resolve_runtime(settings)
        self.client = self.runtime.client
        self.docs = docs if docs is not None else load_documents(s.kb_path)
        self.chunks = build_chunks(self.docs, s.chunk_sentences, s.chunk_stride)

        method = resolve_retriever(s, self.client)
        vectors = None
        if method != "bm25":
            try:
                vectors = self.client.embed([c.embed_text for c in self.chunks])
            except Exception as exc:
                log.warning("Embedding failed (%s); using BM25 retrieval.", exc)
                method = "bm25"
        self.method = method
        self.retriever = Retriever(self.chunks, method, vectors, k1=s.bm25_k1, b=s.bm25_b, rrf_k=s.rrf_k)

        bm25 = self.retriever.bm25
        extractive = ExtractiveGenerator(s, bm25.idf, bm25.vocabulary)
        self.cache = None
        if self.client and s.semantic_cache:
            self.cache = SemanticAnswerCache(
                s.cache_dir / "semantic_answers.json",
                threshold=s.semantic_threshold,
                max_term_diff=s.semantic_max_term_diff,
                read=s.use_cache,
            )
        self.generator = OpenAIGenerator(self.client, extractive, self.cache) if self.client else extractive

    @property
    def mode(self) -> str:
        return self.runtime.mode

    @property
    def generator_name(self) -> str:
        return self.generator.name

    def stats(self) -> dict[str, int]:
        return {
            "api_calls": self.client.api_calls if self.client else 0,
            "exact_cache_hits": self.client.cache_hits if self.client else 0,
            "semantic_reuses": self.cache.hits if self.cache else 0,
        }

    def ask(self, question: str, query_id: str = "ui") -> dict[str, Any]:
        """Answer one question. Returns the retrieval record, final answer and validation result."""
        s = self.settings
        query_vec = None
        method = self.method
        if method != "bm25":
            try:
                query_vec = self.client.embed([question])[0]
            except Exception as exc:
                log.warning("Query embedding failed (%s); BM25 only for this question.", exc)
                method = "bm25"

        rec = {"query_id": query_id, "question": question, "retriever": method,
               **self.retriever.retrieve(question, s.top_k, query_vec)}

        ok, reason = assess_evidence(rec, s)
        if ok:
            draft = self.generator.generate(rec)
        else:
            draft = fallback_draft(rec, self.generator.name, "evidence_gate", reason)
        if self.cache:
            self.cache.save()

        answers, report, _ = finalize([rec], [draft], s)
        return {"retrieval": rec, "answer": answers[0], "validation": report[0]}
