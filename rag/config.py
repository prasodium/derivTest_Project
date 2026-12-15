"""Central configuration: paths, thresholds, model names and .env loading.

All tunable numbers live here so they can be inspected in one place. Thresholds are
ratios (coverage, recall, cosine) rather than raw scores so they transfer to
replacement fixtures without retuning.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FALLBACK_TOKEN = "INSUFFICIENT_EVIDENCE"

DEFAULT_CHAT_MODEL = "gpt-4o-mini"
DEFAULT_EMBED_MODEL = "text-embedding-3-small"


def load_dotenv(path: Path) -> None:
    """Minimal .env loader (stdlib only). Never overrides variables already set."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class Settings:
    # I/O
    kb_path: Path = ROOT / "kb_documents.json"
    queries_path: Path = ROOT / "queries.json"
    out_dir: Path = ROOT
    cache_dir: Path = ROOT / ".cache" / "openai"

    # Mode: "auto" uses OpenAI when a key is available, otherwise offline.
    mode: str = "auto"  # auto | openai | offline
    retriever: str = "auto"  # auto | bm25 | dense | hybrid
    chat_model: str = field(default_factory=lambda: os.environ.get("OPENAI_MODEL", DEFAULT_CHAT_MODEL))
    embed_model: str = field(default_factory=lambda: os.environ.get("OPENAI_EMBED_MODEL", DEFAULT_EMBED_MODEL))
    use_cache: bool = True

    # Ingestion / retrieval
    top_k: int = 3
    chunk_sentences: int = 3
    chunk_stride: int = 2
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60

    # Evidence gate (pre-generation)
    min_coverage: float = 0.20  # share of query content terms found in best chunk
    min_dense_sim: float = 0.35  # cosine similarity for embedding path

    # Extractive generator
    min_sentence_support: float = 0.30
    relative_sentence_cutoff: float = 0.50
    secondary_doc_ratio: float = 0.60  # other docs used only if score >= ratio * top score
    max_answer_sentences: int = 3

    # Validation gate
    min_claim_support: float = 0.60

    # Semantic answer cache (OpenAI mode): reuse answers of similar earlier questions
    semantic_cache: bool = True
    semantic_threshold: float = 0.90  # embedding cosine similarity
    semantic_max_term_diff: int = 1  # max differing knowledge-base terms between questions

    @property
    def work_dir(self) -> Path:
        return self.out_dir / ".work"


def load_environment() -> None:
    load_dotenv(ROOT / ".env")
