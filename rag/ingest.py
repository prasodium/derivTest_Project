"""Turn documents into retrievable chunks (sliding sentence windows)."""

from __future__ import annotations

from dataclasses import dataclass

from .io_utils import Document
from .text import content_tokens, split_sentences


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str  # original chunk text, returned to callers
    index_tokens: tuple[str, ...]  # title + text tokens, used for lexical scoring

    @property
    def embed_text(self) -> str:
        return f"{self.title}: {self.text}"


def _windows(n: int, size: int, stride: int) -> list[tuple[int, int]]:
    if n <= size:
        return [(0, n)]
    starts = list(range(0, n - size + 1, stride))
    if starts[-1] + size < n:
        starts.append(n - size)
    return [(s, s + size) for s in starts]


def chunk_document(doc: Document, size: int, stride: int) -> list[Chunk]:
    sentences = split_sentences(doc.text) or [doc.text]
    title_tokens = content_tokens(doc.title)
    chunks = []
    for i, (start, end) in enumerate(_windows(len(sentences), size, max(1, stride))):
        text = " ".join(sentences[start:end])
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#{i}",
                doc_id=doc.doc_id,
                title=doc.title,
                text=text,
                index_tokens=tuple(title_tokens + content_tokens(text)),
            )
        )
    return chunks


def build_chunks(docs: list[Document], size: int, stride: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, size, stride))
    return chunks
