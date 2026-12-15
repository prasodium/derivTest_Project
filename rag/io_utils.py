"""Input loading with schema validation, and deterministic JSON writing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class InputError(ValueError):
    """Raised when an input file is missing or does not match the expected schema."""


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Query:
    query_id: str
    question: str


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise InputError(f"file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InputError(f"{path.name} is not valid JSON: {exc}") from exc


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _require_list(data: Any, name: str) -> list:
    if not isinstance(data, list) or not data:
        raise InputError(f"{name} must be a non-empty JSON array")
    return data


def _require_str(item: Any, key: str, name: str, idx: int) -> str:
    if not isinstance(item, dict):
        raise InputError(f"{name}[{idx}] must be an object")
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{name}[{idx}] is missing a non-empty string field '{key}'")
    return value.strip()


def load_documents(path: Path) -> list[Document]:
    return parse_documents(read_json(path), path.name)


def parse_documents(data: Any, name: str = "kb_documents.json") -> list[Document]:
    """Validate already-parsed JSON (e.g. an uploaded file) against the KB schema."""
    data = _require_list(data, name)
    docs, seen = [], set()
    for i, item in enumerate(data):
        doc = Document(
            doc_id=_require_str(item, "doc_id", name, i),
            title=_require_str(item, "title", name, i),
            text=_require_str(item, "text", name, i),
        )
        if doc.doc_id in seen:
            raise InputError(f"duplicate doc_id '{doc.doc_id}' in {name}")
        seen.add(doc.doc_id)
        docs.append(doc)
    return docs


def load_queries(path: Path) -> list[Query]:
    data = _require_list(read_json(path), path.name)
    queries, seen = [], set()
    for i, item in enumerate(data):
        q = Query(
            query_id=_require_str(item, "query_id", path.name, i),
            question=_require_str(item, "question", path.name, i),
        )
        if q.query_id in seen:
            raise InputError(f"duplicate query_id '{q.query_id}' in {path.name}")
        seen.add(q.query_id)
        queries.append(q)
    return queries
