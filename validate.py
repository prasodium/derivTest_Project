"""Artifact checker. Exits non-zero if any check fails.

    python validate.py [--out DIR] [--queries PATH]

Checks: required artifacts exist, JSON files parse, every query has retrieval results
and an answer, every final answer has citations or is a fallback, and citations only
reference documents retrieved for that query.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FALLBACK = "INSUFFICIENT_EVIDENCE"
REQUIRED = [
    "kb_documents.json",
    "queries.json",
    "retrieval_results.json",
    "answers.json",
    "validation_report.json",
    "run_summary.md",
]
OPTIONAL = ["final_responses.json"]
ANSWER_FIELDS = {"query_id", "question", "retrieved_doc_ids", "answer", "citations", "used_fallback"}
RESULT_FIELDS = {"doc_id", "title", "chunk_text", "score", "rank"}
REPORT_FIELDS = {"query_id", "passed", "issues"}


class Checker:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.passes = 0

    def check(self, ok: bool, msg: str) -> bool:
        if ok:
            self.passes += 1
        else:
            self.failures.append(msg)
        return ok


def load(path: Path, c: Checker):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        c.check(False, f"{path.name}: invalid JSON ({exc})")
        return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT, help="directory holding the generated artifacts")
    p.add_argument("--kb", type=Path, help="kb_documents.json (default: <out>/kb_documents.json, then project root)")
    p.add_argument("--queries", type=Path, help="queries.json (default: <out>/queries.json, then project root)")
    args = p.parse_args(argv)
    out: Path = args.out
    c = Checker()

    def input_path(given: Path | None, name: str) -> Path:
        if given:
            return given
        return out / name if (out / name).is_file() else ROOT / name

    paths = {name: out / name for name in REQUIRED}
    paths["kb_documents.json"] = input_path(args.kb, "kb_documents.json")
    paths["queries.json"] = input_path(args.queries, "queries.json")

    for name, path in paths.items():
        c.check(path.is_file(), f"missing required artifact: {name}")
    if c.failures:
        return report(c)

    data = {n: load(paths[n], c) for n in REQUIRED if n.endswith(".json")}
    for name in OPTIONAL:
        if (out / name).is_file():
            data[name] = load(out / name, c)
    if c.failures:
        return report(c)

    kb_ids = {d["doc_id"] for d in data["kb_documents.json"]}
    query_ids = [q["query_id"] for q in data["queries.json"]]
    retrieval = {r["query_id"]: r for r in data["retrieval_results.json"]}
    answers = {a["query_id"]: a for a in data["answers.json"]}
    reports = {r["query_id"]: r for r in data["validation_report.json"]}

    for qid in query_ids:
        rec = retrieval.get(qid)
        if c.check(rec is not None, f"{qid}: no retrieval results"):
            results = rec.get("results") or []
            c.check(len(results) > 0, f"{qid}: retrieval returned no documents")
            c.check(len(results) <= 3, f"{qid}: more than 3 retrieval results")
            for r in results:
                c.check(RESULT_FIELDS <= set(r), f"{qid}: retrieval result missing fields {RESULT_FIELDS - set(r)}")
                c.check(r.get("doc_id") in kb_ids, f"{qid}: retrieved unknown doc_id {r.get('doc_id')}")

        ans = answers.get(qid)
        if c.check(ans is not None, f"{qid}: no answer record"):
            c.check(ANSWER_FIELDS <= set(ans), f"{qid}: answer missing fields {ANSWER_FIELDS - set(ans)}")
            cits = ans.get("citations") or []
            if ans.get("used_fallback"):
                c.check(ans.get("answer") == FALLBACK and not cits, f"{qid}: fallback must be '{FALLBACK}' with no citations")
            else:
                c.check(len(cits) > 0, f"{qid}: non-fallback answer has no citations")
                c.check(ans.get("answer") != FALLBACK, f"{qid}: answer is the fallback token but used_fallback is false")
            retrieved = set(ans.get("retrieved_doc_ids") or [])
            if rec is not None:
                c.check(retrieved == {r["doc_id"] for r in rec.get("results", [])},
                        f"{qid}: retrieved_doc_ids disagree with retrieval_results.json")
            stray = [x for x in cits if x not in retrieved]
            c.check(not stray, f"{qid}: citations not in retrieved documents: {stray}")

        rep = reports.get(qid)
        if c.check(rep is not None, f"{qid}: no validation record"):
            c.check(REPORT_FIELDS <= set(rep), f"{qid}: validation record missing fields {REPORT_FIELDS - set(rep)}")
            c.check(isinstance(rep.get("passed"), bool), f"{qid}: 'passed' must be boolean")
            c.check(isinstance(rep.get("issues"), list), f"{qid}: 'issues' must be a list")
            if ans is not None and rep.get("passed") is False:
                c.check(bool(ans.get("used_fallback")), f"{qid}: failed validation but answer was not converted to fallback")

    final = data.get("final_responses.json")
    if final is not None:
        fin = {f["query_id"]: f for f in final}
        for qid in query_ids:
            f, a = fin.get(qid), answers.get(qid)
            if c.check(f is not None, f"{qid}: missing from final_responses.json") and a is not None:
                c.check(f.get("answer") == a.get("answer") and f.get("citations") == a.get("citations"),
                        f"{qid}: final_responses.json disagrees with answers.json")

    return report(c)


def report(c: Checker) -> int:
    if c.failures:
        print(f"FAILED: {len(c.failures)} problem(s), {c.passes} check(s) passed")
        for f in c.failures:
            print(f"  - {f}")
        return 1
    print(f"OK: all {c.passes} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
