"""End-to-end tests in offline mode (no API key or network needed)."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ROOT))

from rag.config import FALLBACK_TOKEN  # noqa: E402

ARTIFACTS = ["retrieval_results.json", "answers.json", "validation_report.json", "final_responses.json", "run_summary.md"]


def run_pipeline(out: Path, kb: Path, queries: Path, *extra: str) -> None:
    cmd = [sys.executable, str(ROOT / "main.py"), "--mode", "offline", "-q",
           "--kb", str(kb), "--queries", str(queries), "--out", str(out), *extra]
    subprocess.run(cmd, check=True, cwd=ROOT)


def load(out: Path, name: str):
    return json.loads((out / name).read_text(encoding="utf-8"))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_sample_fixture_end_to_end(self):
        run_pipeline(self.tmp, ROOT / "kb_documents.json", ROOT / "queries.json")
        for name in ARTIFACTS:
            self.assertTrue((self.tmp / name).is_file(), name)

        retrieval = {r["query_id"]: r for r in load(self.tmp, "retrieval_results.json")}
        for rec in retrieval.values():
            self.assertEqual(len(rec["results"]), 3)
            for r in rec["results"]:
                for key in ("doc_id", "title", "chunk_text", "score", "rank"):
                    self.assertIn(key, r)

        for a in load(self.tmp, "answers.json"):
            retrieved = {r["doc_id"] for r in retrieval[a["query_id"]]["results"]}
            if a["used_fallback"]:
                self.assertEqual(a["answer"], FALLBACK_TOKEN)
                self.assertEqual(a["citations"], [])
            else:
                self.assertTrue(a["citations"])
                self.assertTrue(set(a["citations"]) <= retrieved)

        result = subprocess.run([sys.executable, str(ROOT / "validate.py"), "--out", str(self.tmp),
                                 "--kb", str(ROOT / "kb_documents.json"), "--queries", str(ROOT / "queries.json")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_replacement_fixture(self):
        """Different IDs, order and wording; an off-topic query must fall back."""
        run_pipeline(self.tmp, FIXTURES / "alt_kb.json", FIXTURES / "alt_queries.json")
        answers = {a["query_id"]: a for a in load(self.tmp, "answers.json")}
        self.assertEqual(set(answers), {"alpha", "beta", "gamma", "delta"})
        self.assertTrue(answers["gamma"]["used_fallback"], answers["gamma"])
        self.assertIn("KB-101", answers["alpha"]["citations"])
        self.assertIn("KB-007", answers["beta"]["citations"])
        self.assertIn("KB-305", answers["delta"]["citations"])

        result = subprocess.run([sys.executable, str(ROOT / "validate.py"), "--out", str(self.tmp),
                                 "--kb", str(FIXTURES / "alt_kb.json"), "--queries", str(FIXTURES / "alt_queries.json")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_stages_run_separately(self):
        kb, qs = str(ROOT / "kb_documents.json"), str(ROOT / "queries.json")
        for stage in ("retrieve", "generate", "validate"):
            subprocess.run([sys.executable, str(ROOT / "main.py"), stage, "--mode", "offline", "-q",
                            "--kb", kb, "--queries", qs, "--out", str(self.tmp)], check=True, cwd=ROOT)
        for name in ARTIFACTS:
            self.assertTrue((self.tmp / name).is_file(), name)

    def test_replayable(self):
        other = Path(tempfile.mkdtemp())
        try:
            run_pipeline(self.tmp, ROOT / "kb_documents.json", ROOT / "queries.json")
            run_pipeline(other, ROOT / "kb_documents.json", ROOT / "queries.json")
            for name in ARTIFACTS:
                self.assertEqual((self.tmp / name).read_bytes(), (other / name).read_bytes(), name)
        finally:
            shutil.rmtree(other, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
