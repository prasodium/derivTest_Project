"""CLI for the grounded RAG pipeline.

    python main.py                 # all stages (OpenAI if OPENAI_API_KEY is set, else offline)
    python main.py retrieve        # -> retrieval_results.json
    python main.py generate        # -> .work/draft_answers.json
    python main.py validate        # -> answers.json, validation_report.json, final_responses.json, run_summary.md
    python main.py --mode offline  # force no-network mode
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rag.config import Settings, load_environment
from rag.io_utils import InputError
from rag.openai_client import OpenAIUnavailable
from rag.pipeline import resolve_runtime, run_all, stage_generate, stage_retrieve, stage_validate


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Grounded RAG pipeline for support questions.")
    p.add_argument("stage", nargs="?", default="all", choices=["all", "retrieve", "generate", "validate"])
    p.add_argument("--kb", type=Path, help="path to kb_documents.json")
    p.add_argument("--queries", type=Path, help="path to queries.json")
    p.add_argument("--out", type=Path, help="output directory (default: project root)")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--mode", choices=["auto", "openai", "offline"], default="auto")
    p.add_argument("--retriever", choices=["auto", "bm25", "dense", "hybrid"], default="auto")
    p.add_argument("--model", help="OpenAI chat model (overrides OPENAI_MODEL)")
    p.add_argument("--embed-model", help="OpenAI embedding model (overrides OPENAI_EMBED_MODEL)")
    p.add_argument("--no-cache", action="store_true", help="ignore the OpenAI response caches (exact and semantic)")
    p.add_argument("--no-semantic-cache", action="store_true", help="never reuse answers of similar questions")
    p.add_argument("--semantic-threshold", type=float, help="cosine similarity needed to reuse an answer (default 0.90)")
    p.add_argument("-q", "--quiet", action="store_true")
    return p.parse_args(argv)


def build_settings(args: argparse.Namespace) -> Settings:
    s = Settings(mode=args.mode, retriever=args.retriever, top_k=args.top_k, use_cache=not args.no_cache)
    if args.kb:
        s.kb_path = args.kb.resolve()
    if args.queries:
        s.queries_path = args.queries.resolve()
    if args.out:
        s.out_dir = args.out.resolve()
    if args.no_semantic_cache:
        s.semantic_cache = False
    if args.semantic_threshold is not None:
        s.semantic_threshold = args.semantic_threshold
    if args.model:
        s.chat_model = args.model
    if args.embed_model:
        s.embed_model = args.embed_model
    return s


def print_table(answers: list[dict], report: list[dict]) -> None:
    rep = {r["query_id"]: r for r in report}
    print(f"\n{'query':<8} {'status':<9} {'action':<22} {'source':<15} {'citations':<10} answer")
    print("-" * 110)
    for a in answers:
        status = "fallback" if a["used_fallback"] else "answered"
        text = a["answer"] if len(a["answer"]) <= 50 else a["answer"][:47] + "..."
        source = a.get("answer_source") or "-"
        print(f"{a['query_id']:<8} {status:<9} {rep[a['query_id']]['action']:<22} {source:<15} "
              f"{','.join(a['citations']) or '-':<10} {text}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(levelname)s %(message)s")
    load_environment()
    settings = build_settings(args)

    try:
        rt = resolve_runtime(settings)
        logging.info("mode=%s (%s)", rt.mode, rt.note)
        if args.stage == "retrieve":
            stage_retrieve(rt)
        elif args.stage == "generate":
            stage_generate(rt)
        else:
            answers, report, _ = stage_validate(rt) if args.stage == "validate" else run_all(rt)
            if not args.quiet:
                print_table(answers, report)
        if rt.client:
            logging.info("OpenAI API calls: %d, cache hits: %d", rt.client.api_calls, rt.client.cache_hits)
    except (InputError, OpenAIUnavailable) as exc:
        logging.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
