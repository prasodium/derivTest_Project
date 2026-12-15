"""Validation gate: the final authority on whether a draft answer ships.

Checks (heuristic, deliberately cheap and transparent):
  V1 non-fallback answer has >= 1 citation
  V2 every citation was retrieved for this query
  V3 inline [doc_id] markers match the citations field; no uncited trailing text
  V4 each cited segment is lexically supported by its cited chunks
  V5 no numbers / quantities absent from the cited context
  V6 no polarity flip against the cited context (e.g. "accepted" vs "not accepted")
  V7 fallback answers are well-formed
"""

from __future__ import annotations

import re
from typing import Any

from .config import FALLBACK_TOKEN, Settings
from .text import content_set, extract_numbers, has_negation, split_sentences

MARKER_RE = re.compile(r"\[([^\[\]]+)\]")
CHECK_IDS = ("V1", "V2", "V3", "V4", "V5", "V6", "V7")


def segment_answer(answer: str) -> tuple[list[tuple[str, list[str]]], str]:
    """Split an answer into (text, cited_ids) segments using inline markers.

    Consecutive markers ("... [D1][D2]") attach to the same segment. Returns the
    segments and any trailing text after the last marker.
    """
    segments: list[tuple[str, list[str]]] = []
    pos = 0
    for m in MARKER_RE.finditer(answer):
        text = answer[pos : m.start()].strip()
        ids = [p.strip() for p in m.group(1).split(",") if p.strip()]
        if content_set(text) or not segments:
            segments.append((text, ids))
        else:
            segments[-1][1].extend(ids)
        pos = m.end()
    return segments, answer[pos:].strip()


def _polarity_issue(segment: str, source_sentences: list[str]) -> str | None:
    seg_terms = content_set(segment)
    if not seg_terms:
        return None
    seg_neg = has_negation(segment)
    scored = []
    for s in source_sentences:
        s_terms = content_set(s)
        if s_terms:
            scored.append((len(seg_terms & s_terms), len(seg_terms & s_terms) / len(s_terms), s))

    if not seg_neg:
        # Positive restatement of a fact the source states negatively.
        covered = [s for overlap, ratio, s in scored if ratio >= 0.5 and overlap >= 2]
        if covered and all(has_negation(s) for s in covered):
            return f"answer states positively what the source negates: '{covered[0]}'"
    else:
        # Negation added to a sentence that is otherwise a near-copy of a positive source.
        near_copy = [s for overlap, ratio, s in scored if ratio >= 0.8 and overlap >= 2]
        related_negated = any(has_negation(s) for overlap, _, s in scored if overlap >= 2)
        if near_copy and not related_negated:
            return f"answer negates what the source states positively: '{near_copy[0]}'"
    return None


def validate_draft(draft: dict, retrieval_rec: dict, settings: Settings) -> dict[str, Any]:
    checks: dict[str, bool | None] = {c: None for c in CHECK_IDS}
    issues: list[str] = []
    answer = (draft.get("draft_answer") or "").strip()
    citations = list(draft.get("citations") or [])
    retrieved = {r["doc_id"]: r["chunk_text"] for r in retrieval_rec["results"]}

    # ---- fallback path: only V7 applies
    if draft.get("is_fallback") or answer == FALLBACK_TOKEN:
        ok = answer == FALLBACK_TOKEN and not citations
        checks["V7"] = ok
        if not ok:
            issues.append("V7: fallback answer must be exactly the fallback token with no citations")
        return {"passed": ok, "issues": issues, "checks": checks}

    checks["V7"] = FALLBACK_TOKEN not in answer and bool(answer)
    if not checks["V7"]:
        issues.append("V7: non-fallback answer is empty or embeds the fallback token")

    # V1
    checks["V1"] = len(citations) > 0
    if not checks["V1"]:
        issues.append("V1: answer has no citations")

    # V2
    not_retrieved = [c for c in citations if c not in retrieved]
    checks["V2"] = not not_retrieved
    if not_retrieved:
        issues.append(f"V2: cited documents were not retrieved for this query: {not_retrieved}")

    # V3
    segments, tail = segment_answer(answer)
    marker_ids = {i for _, ids in segments for i in ids}
    v3_ok = True
    if not segments:
        v3_ok = False
        issues.append("V3: answer contains no inline [doc_id] citation markers")
    if marker_ids != set(citations):
        v3_ok = False
        issues.append(f"V3: inline markers {sorted(marker_ids)} do not match citations {sorted(citations)}")
    if content_set(tail):
        v3_ok = False
        issues.append(f"V3: text after the last citation is uncited: '{tail}'")
    checks["V3"] = v3_ok

    # V4 + V5 + V6 per segment, against the cited & retrieved chunks only
    v4_ok = v5_ok = v6_ok = True
    for text, ids in segments:
        seg_terms = content_set(text)
        if not seg_terms:
            continue
        context = " ".join(retrieved[i] for i in ids if i in retrieved)
        ctx_terms = content_set(context)
        support = len(seg_terms & ctx_terms) / len(seg_terms)
        if support < settings.min_claim_support:
            v4_ok = False
            missing = sorted(seg_terms - ctx_terms)
            issues.append(
                f"V4: claim support {support:.2f} < {settings.min_claim_support} for '{text}' "
                f"(terms not in cited context: {missing})"
            )
        extra_numbers = sorted(extract_numbers(text) - extract_numbers(context))
        if extra_numbers:
            v5_ok = False
            issues.append(f"V5: numbers not found in cited context: {extra_numbers} in '{text}'")
        polarity = _polarity_issue(text, split_sentences(context))
        if polarity:
            v6_ok = False
            issues.append(f"V6: {polarity}")
    checks["V4"], checks["V5"], checks["V6"] = v4_ok, v5_ok, v6_ok

    passed = all(v is not False for v in checks.values())
    return {"passed": passed, "issues": issues, "checks": checks}
