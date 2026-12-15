"""Evidence gate + answer generation (OpenAI LLM or offline extractive).

Both generators only ever see the retrieved chunks for the query. Their output is a
*draft*: the validation gate decides whether it ships.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Callable

from .config import FALLBACK_TOKEN, Settings
from .semantic_cache import SemanticAnswerCache
from .text import content_set, content_tokens, split_sentences, unique_in_order

log = logging.getLogger(__name__)


def _draft(rec: dict, answer: str, citations: list[str], generator: str,
           fallback_stage: str | None = None, reason: str | None = None) -> dict[str, Any]:
    return {
        "query_id": rec["query_id"],
        "question": rec["question"],
        "retrieved_doc_ids": [r["doc_id"] for r in rec["results"]],
        "draft_answer": answer,
        "citations": citations,
        "is_fallback": answer == FALLBACK_TOKEN,
        "fallback_stage": fallback_stage,
        "fallback_reason": reason,
        "generator": generator,
        "answer_source": "extractive" if generator.startswith("extractive") else "llm",
        "semantic_match": None,
    }


def fallback_draft(rec: dict, generator: str, stage: str, reason: str) -> dict[str, Any]:
    return _draft(rec, FALLBACK_TOKEN, [], generator, stage, reason)


# --------------------------------------------------------------------------- gate
def assess_evidence(rec: dict, settings: Settings) -> tuple[bool, str]:
    """Pre-generation gate: is there enough retrieved evidence to attempt an answer?"""
    results = rec.get("results") or []
    if not results:
        return False, "no documents were retrieved"
    if not rec.get("query_terms"):
        return False, "question has no searchable content terms"

    best_cov = max(r["coverage"] for r in results)
    best_bm25 = max(r["bm25"] for r in results)
    lexical_ok = best_bm25 > 0 and best_cov >= settings.min_coverage

    dense_vals = [r["dense"] for r in results if r.get("dense") is not None]
    dense_ok = bool(dense_vals) and max(dense_vals) >= settings.min_dense_sim

    if lexical_ok or dense_ok:
        return True, ""
    detail = f"best term coverage {best_cov:.2f} < {settings.min_coverage}"
    if dense_vals:
        detail += f" and best similarity {max(dense_vals):.2f} < {settings.min_dense_sim}"
    return False, f"retrieved evidence too weak ({detail})"


# --------------------------------------------------------------------------- extractive
class ExtractiveGenerator:
    """Selects the KB sentences that best cover the question. Grounded by construction."""

    name = "extractive"

    def __init__(self, settings: Settings, idf: Callable[[str], float], vocabulary: set[str]) -> None:
        self.s = settings
        self.idf = idf
        self.vocab = vocabulary

    def generate(self, rec: dict) -> dict[str, Any]:
        q_terms = [t for t in unique_in_order(content_tokens(rec["question"])) if t in self.vocab]
        if not q_terms:
            return fallback_draft(rec, self.name, "generator", "no question term appears in the knowledge base")
        weights = {t: self.idf(t) for t in q_terms}
        total = sum(weights.values()) or 1.0

        # Secondary documents contribute only if they retrieved nearly as well as the top one.
        top_score = rec["results"][0]["score"] if rec["results"] else 0.0
        docs = [r for r in rec["results"] if r["rank"] == 1 or r["score"] >= self.s.secondary_doc_ratio * top_score]

        candidates = []  # (score, rank, position, doc_id, sentence)
        for r in docs:
            title_terms = content_set(r["title"])
            for pos, sent in enumerate(split_sentences(r["chunk_text"])):
                terms = content_set(sent)
                direct = [t for t in q_terms if t in terms]
                if not direct:
                    continue
                via_title = [t for t in q_terms if t not in terms and t in title_terms]
                score = (sum(weights[t] for t in direct) + 0.5 * sum(weights[t] for t in via_title)) / total
                candidates.append((score, r["rank"], pos, r["doc_id"], sent))

        if not candidates:
            return fallback_draft(rec, self.name, "generator", "no retrieved sentence mentions the question's terms")
        best = max(c[0] for c in candidates)
        if best < self.s.min_sentence_support:
            return fallback_draft(
                rec, self.name, "generator",
                f"best supporting sentence covers only {best:.2f} of the question (< {self.s.min_sentence_support})",
            )

        cutoff = max(self.s.min_sentence_support, self.s.relative_sentence_cutoff * best)
        kept = [c for c in candidates if c[0] >= cutoff]
        kept = sorted(kept, key=lambda c: (-c[0], c[1], c[2]))[: self.s.max_answer_sentences]
        kept.sort(key=lambda c: (c[1], c[2]))  # read in document order

        answer = " ".join(f"{sent} [{doc_id}]" for _, _, _, doc_id, sent in kept)
        citations = unique_in_order(doc_id for _, _, _, doc_id, _ in kept)
        return _draft(rec, answer, citations, self.name)


# --------------------------------------------------------------------------- LLM
SYSTEM_PROMPT = f"""You are a customer-support assistant. Answer the user's question using ONLY the
context passages provided. Each passage starts with its doc_id in square brackets, e.g. [D2].
Rules:
1. Use only facts stated in the context. Never add numbers, timeframes, values, products or
   policies that are not written in the context.
2. Every sentence must list the doc_id(s) of the passage(s) it is based on, copied exactly as
   written inside the brackets (e.g. "D2", not "2").
3. If the context does not contain information that answers the question, set "insufficient"
   to true and "sentences" to [].
4. If the context answers only part of the question, answer only that part. Do not speculate.
5. Be concise: at most 3 sentences, addressed to the user.
Return only a JSON object of the form:
{{"insufficient": false, "sentences": [{{"text": "...", "citations": ["D2"]}}]}}"""


def build_messages(rec: dict) -> list[dict[str, str]]:
    context = "\n\n".join(f"[{r['doc_id']}] {r['title']}: {r['chunk_text']}" for r in rec["results"])
    user = f"Context:\n{context}\n\nQuestion: {rec['question']}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _clean_ids(raw: Any) -> list[str]:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    return unique_in_order(str(c).strip().strip("[]").strip() for c in raw if str(c).strip())


PROMPT_VERSION = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12]


class OpenAIGenerator:
    def __init__(self, client, backup: ExtractiveGenerator, cache: SemanticAnswerCache | None = None) -> None:
        self.client = client
        self.backup = backup
        self.cache = cache
        self.name = f"openai:{client.chat_model}"
        self.chat_calls = 0  # chat requests issued (exact-cache hits included)

    def _question_vector(self, rec: dict) -> list[float] | None:
        try:
            # Already embedded during retrieval, so this is normally an exact-cache hit.
            return self.client.embed([rec["question"]])[0]
        except Exception as exc:
            log.warning("could not embed %s for semantic cache (%s)", rec["query_id"], exc)
            return None

    def generate(self, rec: dict) -> dict[str, Any]:
        vector = self._question_vector(rec) if self.cache else None
        hit = self.cache.lookup(rec, vector, self.client.chat_model, PROMPT_VERSION) if vector else None

        if hit:
            log.info("semantic cache hit for %s (similarity %.3f to %r): chat call skipped",
                     rec["query_id"], hit.similarity, hit.entry["question"])
            data = hit.entry["response"]
        else:
            try:
                data = self.client.chat_json(build_messages(rec))
                self.chat_calls += 1
            except Exception as exc:  # network, auth, malformed JSON...
                log.warning("OpenAI generation failed for %s (%s); using extractive backup", rec["query_id"], exc)
                draft = self.backup.generate(rec)
                draft["generator"] = "extractive (openai error)"
                return draft
            if self.cache and vector:
                self.cache.add(rec, vector, self.client.chat_model, PROMPT_VERSION, data)

        draft = self._to_draft(rec, data)
        if hit:
            draft["answer_source"] = "semantic_cache"
            draft["semantic_match"] = {"question": hit.entry["question"], "similarity": round(hit.similarity, 4)}
        return draft

    def _to_draft(self, rec: dict, data: dict) -> dict[str, Any]:
        sentences = data.get("sentences") if isinstance(data.get("sentences"), list) else []
        if data.get("insufficient") is True or not sentences:
            return fallback_draft(rec, self.name, "generator", "model reported the context does not answer the question")

        # Build the answer text ourselves so inline markers always mirror per-sentence citations.
        # Citation IDs are passed through unmodified: the validation gate judges them.
        parts, citations = [], []
        for item in sentences:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            ids = _clean_ids(item.get("citations"))
            if not text:
                continue
            if FALLBACK_TOKEN in text:
                return fallback_draft(rec, self.name, "generator", "model reported the context does not answer the question")
            parts.append(f"{text} [{', '.join(ids)}]" if ids else text)
            citations.extend(ids)
        if not parts:
            return fallback_draft(rec, self.name, "generator", "model returned no usable sentences")
        return _draft(rec, " ".join(parts), unique_in_order(citations), self.name)
