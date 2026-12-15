"""Semantic answer cache: reuse an LLM answer for a *similar* earlier question.

The exact request cache in openai_client.py only helps when the prompt is identical.
This cache catches paraphrases ("Can support approve my pending withdrawal manually?"
vs "My withdrawal is pending... can support approve it manually?") and saves the chat
call, which is the most expensive one.

A cached answer is reused only if ALL of these hold:
  1. embedding cosine similarity >= threshold (default 0.90)
  2. the retrieved context is identical (same doc_ids and chunk texts), so the
     cached answer's citations and claims refer to the same evidence
  3. the questions differ by at most `max_term_diff` knowledge-base terms, so
     "expired passport" vs "valid passport" is NOT treated as the same question
  4. same negation polarity and the same numbers in both questions
  5. same chat model and same prompt version

Reused answers still pass through the validation gate like any other draft.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .retriever import cosine
from .text import extract_numbers, has_negation, normalize, raw_tokens

log = logging.getLogger(__name__)


def context_key(results: list[dict]) -> str:
    """Order-independent fingerprint of the evidence an answer was written from."""
    pairs = sorted((r["doc_id"], r["chunk_text"]) for r in results)
    return hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode("utf-8")).hexdigest()


def normalize_question(question: str) -> str:
    return " ".join(raw_tokens(normalize(question)))


def kb_terms(rec: dict) -> list[str]:
    missing = set(rec.get("terms_not_in_kb") or [])
    return [t for t in rec.get("query_terms") or [] if t not in missing]


@dataclass
class CacheHit:
    entry: dict[str, Any]
    similarity: float


class SemanticAnswerCache:
    def __init__(self, path: Path, threshold: float = 0.90, max_term_diff: int = 1, read: bool = True) -> None:
        self.path = path
        self.threshold = threshold
        self.max_term_diff = max_term_diff
        self.read = read
        self.entries: list[dict[str, Any]] = []
        self._dirty = False
        self.hits = 0
        if path.is_file():
            try:
                self.entries = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                log.warning("semantic cache at %s is unreadable; starting empty", path)
                self.entries = []

    def lookup(self, rec: dict, vector: list[float], chat_model: str, prompt_version: str) -> CacheHit | None:
        if not self.read or not self.entries:
            return None
        question = rec["question"]
        ctx = context_key(rec["results"])
        terms = set(kb_terms(rec))
        negated = has_negation(question)
        numbers = sorted(extract_numbers(question))

        best: CacheHit | None = None
        for e in self.entries:
            if e["question"] == question:
                continue  # the same question text: the exact request cache already covers it
            if e["chat_model"] != chat_model or e["prompt_version"] != prompt_version or e["context_key"] != ctx:
                continue
            if e["negated"] != negated or e["numbers"] != numbers:
                continue
            if len(terms.symmetric_difference(e["kb_terms"])) > self.max_term_diff:
                continue
            sim = cosine(vector, e["vector"])
            if sim < self.threshold:
                continue
            # Highest similarity wins; ties broken by question text for determinism.
            if best is None or (sim, e["question"]) > (best.similarity, best.entry["question"]):
                best = CacheHit(e, sim)
        if best:
            self.hits += 1
        return best

    def add(self, rec: dict, vector: list[float], chat_model: str, prompt_version: str, response: dict) -> None:
        norm_q = normalize_question(rec["question"])
        ctx = context_key(rec["results"])
        # Replace an older entry for the same question/context/model instead of growing forever.
        self.entries = [
            e for e in self.entries
            if not (e["norm_question"] == norm_q and e["context_key"] == ctx
                    and e["chat_model"] == chat_model and e["prompt_version"] == prompt_version)
        ]
        self.entries.append(
            {
                "question": rec["question"],
                "norm_question": norm_q,
                "kb_terms": sorted(set(kb_terms(rec))),
                "negated": has_negation(rec["question"]),
                "numbers": sorted(extract_numbers(rec["question"])),
                "context_key": ctx,
                "chat_model": chat_model,
                "prompt_version": prompt_version,
                "vector": vector,
                "response": response,
            }
        )
        self._dirty = True

    def save(self) -> None:
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(self.entries, fh)
        os.replace(tmp, self.path)  # atomic: a crash never leaves a half-written cache
        self._dirty = False
