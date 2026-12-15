"""Hand-written bad drafts must be rejected by the validation gate (and become fallbacks)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import FALLBACK_TOKEN, Settings  # noqa: E402
from rag.pipeline import finalize  # noqa: E402
from rag.validator import validate_draft  # noqa: E402

RETRIEVAL = {
    "query_id": "X1",
    "question": "I uploaded a screenshot as proof of address. Is that acceptable?",
    "query_terms": ["upload", "screenshot", "proof", "address", "accept"],
    "terms_not_in_kb": ["upload"],
    "retriever": "bm25",
    "results": [
        {"rank": 1, "doc_id": "D4", "title": "Address verification", "chunk_id": "D4#0",
         "chunk_text": "Accepted proof of address documents include utility bills and bank statements dated within "
                       "the last 6 months. Screenshots are not accepted. The name and address must be clearly visible.",
         "score": 5.0, "bm25": 5.0, "dense": None, "coverage": 0.8},
        {"rank": 2, "doc_id": "D1", "title": "Password reset", "chunk_id": "D1#0",
         "chunk_text": "Password reset links expire after 30 minutes.",
         "score": 0.5, "bm25": 0.5, "dense": None, "coverage": 0.2},
    ],
    "diagnostics": {"bm25_top": ["D4", "D1"], "dense_top": None},
}


def draft(answer, citations, is_fallback=False):
    return {"query_id": "X1", "question": RETRIEVAL["question"], "retrieved_doc_ids": ["D4", "D1"],
            "draft_answer": answer, "citations": citations, "is_fallback": is_fallback,
            "fallback_stage": None, "fallback_reason": None, "generator": "test"}


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        self.s = Settings()

    def run_gate(self, answer, citations, is_fallback=False):
        return validate_draft(draft(answer, citations, is_fallback), RETRIEVAL, self.s)

    def assertFails(self, result, check):
        self.assertFalse(result["passed"], result)
        self.assertFalse(result["checks"][check], result)

    def test_grounded_answer_passes(self):
        r = self.run_gate("Screenshots are not accepted. [D4] Utility bills and bank statements from the last 6 months are. [D4]", ["D4"])
        self.assertTrue(r["passed"], r)

    def test_paraphrase_passes(self):
        r = self.run_gate("No, a screenshot isn't accepted as proof of address. [D4]", ["D4"])
        self.assertTrue(r["passed"], r)

    def test_missing_citations(self):
        self.assertFails(self.run_gate("Screenshots are not accepted.", []), "V1")

    def test_citation_not_retrieved(self):
        self.assertFails(self.run_gate("Screenshots are not accepted. [D9]", ["D9"]), "V2")

    def test_marker_citation_mismatch(self):
        self.assertFails(self.run_gate("Screenshots are not accepted. [D4]", ["D4", "D1"]), "V3")

    def test_uncited_trailing_claim(self):
        self.assertFails(self.run_gate("Screenshots are not accepted. [D4] We will approve it within 2 days.", ["D4"]), "V3")

    def test_unsupported_claim(self):
        self.assertFails(self.run_gate("Our premium members get instant crypto payouts with priority approval. [D4]", ["D4"]), "V4")

    def test_invented_number(self):
        self.assertFails(self.run_gate("Bank statements dated within the last 3 months are accepted. [D4]", ["D4"]), "V5")

    def test_polarity_flip(self):
        self.assertFails(self.run_gate("Screenshots are accepted. [D4]", ["D4"]), "V6")

    def test_wellformed_fallback_passes(self):
        r = self.run_gate(FALLBACK_TOKEN, [], is_fallback=True)
        self.assertTrue(r["passed"])

    def test_failed_draft_becomes_fallback(self):
        answers, report, final = finalize([RETRIEVAL], [draft("Screenshots are accepted. [D4]", ["D4"])], self.s)
        self.assertEqual(answers[0]["answer"], FALLBACK_TOKEN)
        self.assertTrue(answers[0]["used_fallback"])
        self.assertEqual(answers[0]["citations"], [])
        self.assertEqual(report[0]["action"], "converted_to_fallback")
        self.assertFalse(report[0]["passed"])
        self.assertEqual(final[0]["status"], "fallback")


if __name__ == "__main__":
    unittest.main()
