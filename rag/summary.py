"""Generates run_summary.md from the run's artifacts (no timestamps: output is replayable)."""

from __future__ import annotations

from pathlib import Path

from .config import Settings

_METHOD_TEXT = {
    "bm25": (
        "**BM25** (pure-Python lexical ranking) over sentence-window chunks, aggregated to the best "
        "chunk per document. Chosen because it needs no model or network, ranks exact policy terms "
        "(\"screenshot\", \"withdrawal\", \"leverage\") reliably, and its scores are easy to debug."
    ),
    "dense": (
        "**Dense retrieval**: cosine similarity between OpenAI embeddings of the question and of each "
        "chunk, aggregated to the best chunk per document."
    ),
    "hybrid": (
        "**Hybrid**: BM25 (lexical) and OpenAI embedding cosine (semantic), merged with Reciprocal Rank "
        "Fusion (k=60), then aggregated to the best chunk per document. BM25 catches exact policy terms; "
        "embeddings catch paraphrases (\"approve it manually\" vs \"bypass a manual review\"). RRF is "
        "rank-based, so it needs no score calibration when the fixtures change."
    ),
}

_TRADEOFF_TEXT = {
    "openai": (
        "Answers are written by an LLM (more natural than copied sentences) but every draft must pass a "
        "**heuristic** validation gate (lexical support, number and polarity checks) rather than a second "
        "LLM-as-judge call. That keeps the run fast and cheap and fully deterministic (responses are cached "
        "on disk), at the cost of missing subtle semantic contradictions and occasionally rejecting a good "
        "paraphrase (it then falls back, which is the safe failure mode)."
    ),
    "offline": (
        "The offline generator is **extractive**: it returns the knowledge-base sentences that best cover the "
        "question, with citations. This is instant, deterministic and grounded by construction, but answers "
        "read less naturally than a generated paraphrase and can include a neighbouring sentence that is "
        "only partly relevant. A lexical retriever was chosen over embeddings for the same reason: zero "
        "setup and latency, at some cost in paraphrase recall."
    ),
}


def _fmt_doc(r: dict) -> str:
    dense = f", cos {r['dense']:.2f}" if r.get("dense") is not None else ""
    return f"{r['doc_id']} {r['title']} (bm25 {r['bm25']:.2f}, cov {r['coverage']:.2f}{dense})"


def _difficulty(rec: dict, rep: dict) -> float:
    terms = rec.get("query_terms") or []
    missing_ratio = len(rec.get("terms_not_in_kb") or []) / len(terms) if terms else 1.0
    top_cov = max((r["coverage"] for r in rec["results"]), default=0.0)
    return missing_ratio + (1 - top_cov) + (1.0 if rep["action"] == "converted_to_fallback" else 0.0)


def _hardest(records: list[dict], answers: list[dict], report: list[dict]) -> str:
    rep_by = {r["query_id"]: r for r in report}
    ans_by = {a["query_id"]: a for a in answers}
    # Prefer on-topic queries: an off-topic question is "easy" to refuse.
    on_topic = [r for r in records if any(x["coverage"] > 0 for x in r["results"])] or records
    rec = max(on_topic, key=lambda r: _difficulty(r, rep_by[r["query_id"]]))  # first wins ties
    rep, ans = rep_by[rec["query_id"]], ans_by[rec["query_id"]]
    top = rec["results"][0] if rec["results"] else None
    missing = rec.get("terms_not_in_kb") or []

    lines = [f"**{rec['query_id']}: \"{rec['question']}\"**", ""]
    if top:
        lines.append(
            f"- Retrieval put **{top['doc_id']} ({top['title']})** first with term coverage "
            f"{top['coverage']:.2f}, so the topic is in the knowledge base."
        )
    if missing:
        lines.append(
            f"- But the question terms {', '.join(f'`{m}`' for m in missing)} appear **nowhere** in the knowledge "
            "base. The KB covers the general topic, not the specific fact asked for, which is the classic "
            "trap where a model is tempted to fill the gap with a plausible guess."
        )
    diag = rec.get("diagnostics") or {}
    if diag.get("dense_top") and diag["dense_top"] != diag.get("bm25_top"):
        lines.append(f"- BM25 and embedding rankings disagree: BM25 {diag['bm25_top']} vs dense {diag['dense_top']}.")
    if ans["used_fallback"]:
        lines.append(f"- Outcome: **fallback** ({ans['fallback_reason']}).")
    else:
        lines.append(
            f"- Outcome: answered only with what the KB states, citing {ans['citations']}; the validation gate's "
            "number check (V5) would have rejected any invented figure."
        )
    if rep["issues"]:
        lines.append(f"- Validation issues: {'; '.join(rep['issues'])}")
    return "\n".join(lines)


def write_summary(path: Path, settings: Settings, records: list[dict], answers: list[dict], report: list[dict]) -> None:
    method = records[0]["retriever"] if records else "bm25"
    generators = sorted({a["generator"] or "none" for a in answers})
    mode = "openai" if any(g.startswith("openai") for g in generators) else "offline"
    rep_by = {r["query_id"]: r for r in report}

    n = len(answers)
    answered = sum(not a["used_fallback"] for a in answers)
    converted = sum(r["action"] == "converted_to_fallback" for r in report)
    upstream = sum(r["action"] == "fallback_upstream" for r in report)

    out = [
        "# Run Summary",
        "",
        "## Configuration",
        f"- Mode: **{mode}**; generator(s): {', '.join(f'`{g}`' for g in generators)}",
        f"- Retriever: `{method}`; top_k={settings.top_k}; chunks = {settings.chunk_sentences}-sentence windows, stride {settings.chunk_stride}",
        f"- Evidence gate: coverage >= {settings.min_coverage}"
        + (f" or cosine >= {settings.min_dense_sim}" if method != "bm25" else ""),
        f"- Validation gate: claim support >= {settings.min_claim_support}, plus citation, number and polarity checks",
        "",
        "## Results",
        f"- {n} queries: **{answered} answered**, {n - answered} fallback "
        f"({upstream} refused before/at generation, {converted} converted by the validation gate)",
        "",
        "| query | status | citations | action | answer source | issues |",
        "|---|---|---|---|---|---|",
    ]
    for a in answers:
        rep = rep_by[a["query_id"]]
        status = "fallback" if a["used_fallback"] else "answered"
        out.append(
            f"| {a['query_id']} | {status} | {', '.join(a['citations']) or '-'} | {rep['action']} "
            f"| {a.get('answer_source') or '-'} | {len(rep['issues'])} |"
        )
    reused = [a for a in answers if a.get("answer_source") == "semantic_cache"]
    if mode == "openai":
        out += [
            "",
            f"**Semantic answer cache:** {len(reused)} answer(s) reused from similar earlier questions "
            f"(similarity >= {settings.semantic_threshold}, same retrieved context), so {len(reused)} chat call(s) "
            "were not needed. Reused answers still passed the validation gate.",
        ]
        for a in reused:
            m = a["semantic_match"]
            out.append(f"- {a['query_id']} reused the answer to \"{m['question']}\" (cosine {m['similarity']:.3f})")

    out += [
        "",
        "## Retrieval method",
        _METHOD_TEXT.get(method, method),
        "",
        "## Speed vs quality tradeoff",
        _TRADEOFF_TEXT[mode],
        "",
        "## Hardest query",
        _hardest(records, answers, report),
        "",
        "## Retrieval debugging: top 3 side by side",
        "",
        "| query | #1 | #2 | #3 |",
        "|---|---|---|---|",
    ]
    for rec in records:
        cells = [_fmt_doc(r) for r in rec["results"]] + ["-"] * (3 - len(rec["results"]))
        out.append(f"| {rec['query_id']} | " + " | ".join(cells[:3]) + " |")
    if method == "hybrid":
        out += ["", "BM25-only vs embedding-only document ranking (hybrid helps where these differ):", ""]
        for rec in records:
            d = rec["diagnostics"]
            flag = "" if d["bm25_top"] == d["dense_top"] else "  <- differs"
            out.append(f"- {rec['query_id']}: BM25 {d['bm25_top']} | dense {d['dense_top']}{flag}")

    out += [
        "",
        "## Known limitations",
        "- The validation gate is lexical. It catches uncited claims, invented numbers and flipped "
        "negations, not subtle semantic contradictions.",
        "- Thresholds are ratios chosen to transfer across fixtures, not tuned per query; very short "
        "questions have coarse coverage values.",
        "",
    ]
    path.write_text("\n".join(out), encoding="utf-8")
