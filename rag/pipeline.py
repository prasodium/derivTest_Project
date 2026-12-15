"""Stage orchestration. Each stage reads its inputs from disk and writes its artifact,
so stages can be run and inspected independently:

  retrieve : kb_documents.json + queries.json      -> retrieval_results.json
  generate : retrieval_results.json (+ KB for IDF)  -> .work/draft_answers.json
  validate : retrieval_results.json + drafts        -> answers.json, validation_report.json,
                                                       final_responses.json, run_summary.md
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

from .config import FALLBACK_TOKEN, Settings
from .generator import ExtractiveGenerator, OpenAIGenerator, assess_evidence, fallback_draft
from .ingest import build_chunks
from .io_utils import InputError, load_documents, load_queries, read_json, write_json
from .openai_client import OpenAIClient, OpenAIUnavailable
from .retriever import BM25, Retriever
from .semantic_cache import SemanticAnswerCache
from .summary import write_summary
from .validator import validate_draft

log = logging.getLogger(__name__)

RETRIEVAL_FILE = "retrieval_results.json"
DRAFTS_FILE = "draft_answers.json"
ANSWERS_FILE = "answers.json"
REPORT_FILE = "validation_report.json"
FINAL_FILE = "final_responses.json"
SUMMARY_FILE = "run_summary.md"


@dataclass
class Runtime:
    settings: Settings
    client: OpenAIClient | None
    mode: str  # "openai" | "offline"
    note: str


def resolve_runtime(settings: Settings) -> Runtime:
    if settings.mode == "offline":
        return Runtime(settings, None, "offline", "offline mode requested")
    try:
        client = OpenAIClient(
            api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
            chat_model=settings.chat_model,
            embed_model=settings.embed_model,
            cache_dir=settings.cache_dir,
            use_cache=settings.use_cache,
        )
    except OpenAIUnavailable as exc:
        if settings.mode == "openai":
            raise
        log.warning("OpenAI unavailable (%s); running offline (BM25 + extractive).", exc)
        return Runtime(settings, None, "offline", f"OpenAI unavailable: {exc}")
    return Runtime(settings, client, "openai", f"chat={settings.chat_model}, embeddings={settings.embed_model}")


def resolve_retriever(settings: Settings, client: OpenAIClient | None) -> str:
    method = settings.retriever
    if method == "auto":
        return "hybrid" if client else "bm25"
    if method in ("dense", "hybrid") and client is None:
        raise OpenAIUnavailable(f"--retriever {method} needs OpenAI embeddings (set OPENAI_API_KEY)")
    return method


# --------------------------------------------------------------------------- stage 1-2
def stage_retrieve(rt: Runtime) -> list[dict[str, Any]]:
    s = rt.settings
    docs = load_documents(s.kb_path)
    queries = load_queries(s.queries_path)
    chunks = build_chunks(docs, s.chunk_sentences, s.chunk_stride)
    method = resolve_retriever(s, rt.client)

    chunk_vecs = query_vecs = None
    if method != "bm25":
        try:
            chunk_vecs = rt.client.embed([c.embed_text for c in chunks])
            query_vecs = rt.client.embed([q.question for q in queries])
        except Exception as exc:  # network/auth errors: degrade, don't crash
            log.warning("Embedding failed (%s); falling back to BM25 retrieval.", exc)
            method, chunk_vecs, query_vecs = "bm25", None, None

    retriever = Retriever(chunks, method, chunk_vecs, k1=s.bm25_k1, b=s.bm25_b, rrf_k=s.rrf_k)
    records = []
    for i, q in enumerate(queries):
        out = retriever.retrieve(q.question, s.top_k, query_vecs[i] if query_vecs else None)
        records.append({"query_id": q.query_id, "question": q.question, "retriever": method, **out})

    write_json(s.out_dir / RETRIEVAL_FILE, records)
    log.info("retrieve: %d queries, %d docs, %d chunks, method=%s", len(queries), len(docs), len(chunks), method)
    return records


# --------------------------------------------------------------------------- stage 3
def _read_stage_input(path, producer: str) -> Any:
    if not path.is_file():
        raise InputError(f"{path.name} not found; run `python main.py {producer}` first")
    return read_json(path)


def stage_generate(rt: Runtime) -> list[dict[str, Any]]:
    s = rt.settings
    records = _read_stage_input(s.out_dir / RETRIEVAL_FILE, "retrieve")
    chunks = build_chunks(load_documents(s.kb_path), s.chunk_sentences, s.chunk_stride)
    bm25 = BM25([c.index_tokens for c in chunks], k1=s.bm25_k1, b=s.bm25_b)
    extractive = ExtractiveGenerator(s, bm25.idf, bm25.vocabulary)
    cache = None
    if rt.client and s.semantic_cache:
        cache = SemanticAnswerCache(
            s.cache_dir / "semantic_answers.json",
            threshold=s.semantic_threshold,
            max_term_diff=s.semantic_max_term_diff,
            read=s.use_cache,  # --no-cache forces fresh answers but still records them
        )
    generator = OpenAIGenerator(rt.client, extractive, cache) if rt.client else extractive

    drafts = []
    for rec in records:
        ok, reason = assess_evidence(rec, s)
        if not ok:
            drafts.append(fallback_draft(rec, generator.name, "evidence_gate", reason))
        else:
            drafts.append(generator.generate(rec))

    if cache:
        cache.save()
        log.info("semantic cache: %d answer(s) reused, %d LLM answer(s) (incl. exact-cache replays), %d entries stored",
                 cache.hits, generator.chat_calls, len(cache.entries))
    write_json(s.work_dir / DRAFTS_FILE, drafts)
    log.info("generate: %d drafts with %s", len(drafts), generator.name)
    return drafts


# --------------------------------------------------------------------------- stage 4
def finalize(records: list[dict], drafts: list[dict], settings: Settings) -> tuple[list, list, list]:
    """Run the validation gate and build the final artifacts. Pure function (no I/O)."""
    by_id = {d["query_id"]: d for d in drafts}
    answers, report, final = [], [], []

    for rec in records:
        draft = by_id.get(rec["query_id"]) or fallback_draft(rec, "none", "pipeline", "no draft was produced")
        result = validate_draft(draft, rec, settings)
        upstream = bool(draft.get("is_fallback"))

        if upstream:
            action = "fallback_upstream"
        elif result["passed"]:
            action = "kept"
        else:
            action = "converted_to_fallback"

        if action == "kept":
            answer, citations, reason = draft["draft_answer"], list(draft["citations"]), None
        else:
            answer, citations = FALLBACK_TOKEN, []
            reason = draft.get("fallback_reason") if upstream else "validation failed: " + "; ".join(result["issues"])

        answers.append(
            {
                "query_id": rec["query_id"],
                "question": rec["question"],
                "retrieved_doc_ids": [r["doc_id"] for r in rec["results"]],
                "answer": answer,
                "citations": citations,
                "used_fallback": answer == FALLBACK_TOKEN,
                "draft_answer": draft.get("draft_answer"),
                "fallback_stage": draft.get("fallback_stage") if upstream else ("validation_gate" if action != "kept" else None),
                "fallback_reason": reason,
                "generator": draft.get("generator"),
                "answer_source": "none" if draft.get("fallback_stage") == "evidence_gate" else draft.get("answer_source"),
                "semantic_match": draft.get("semantic_match"),
            }
        )
        report.append(
            {
                "query_id": rec["query_id"],
                "passed": result["passed"],
                "issues": result["issues"],
                "checks": result["checks"],
                "action": action,
            }
        )
        final.append(
            {
                "query_id": rec["query_id"],
                "status": "fallback" if answer == FALLBACK_TOKEN else "answered",
                "answer": answer,
                "citations": citations,
            }
        )
    return answers, report, final


def stage_validate(rt: Runtime) -> tuple[list, list, list]:
    s = rt.settings
    records = _read_stage_input(s.out_dir / RETRIEVAL_FILE, "retrieve")
    drafts = _read_stage_input(s.work_dir / DRAFTS_FILE, "generate")
    answers, report, final = finalize(records, drafts, s)

    write_json(s.out_dir / ANSWERS_FILE, answers)
    write_json(s.out_dir / REPORT_FILE, report)
    write_json(s.out_dir / FINAL_FILE, final)
    write_summary(s.out_dir / SUMMARY_FILE, s, records, answers, report)
    log.info("validate: %d kept, %d converted, %d upstream fallbacks",
             sum(r["action"] == "kept" for r in report),
             sum(r["action"] == "converted_to_fallback" for r in report),
             sum(r["action"] == "fallback_upstream" for r in report))
    return answers, report, final


def run_all(rt: Runtime) -> tuple[list, list, list]:
    stage_retrieve(rt)
    stage_generate(rt)
    return stage_validate(rt)
