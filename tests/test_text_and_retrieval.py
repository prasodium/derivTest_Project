import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import ROOT, Settings  # noqa: E402
from rag.ingest import build_chunks  # noqa: E402
from rag.io_utils import load_documents  # noqa: E402
from rag.retriever import Retriever  # noqa: E402
from rag.text import content_tokens, extract_numbers, has_negation, split_sentences, stem  # noqa: E402


class TextTests(unittest.TestCase):
    def test_stemmer_matches_variants(self):
        self.assertEqual(stem("manually"), stem("manual"))
        self.assertEqual(stem("withdrawals"), stem("withdrawal"))
        self.assertEqual(stem("accepted"), stem("acceptable"))
        self.assertEqual(stem("screenshots"), stem("screenshot"))

    def test_stopwords_and_contractions(self):
        self.assertEqual(content_tokens("Can't I do it?"), [])
        self.assertTrue(has_negation("Screenshots aren't accepted"))
        self.assertTrue(has_negation("Agents cannot bypass"))
        self.assertFalse(has_negation("If the user no longer has access"))

    def test_sentences_and_numbers(self):
        self.assertEqual(len(split_sentences("One thing. Two things! Three?")), 3)
        self.assertEqual(extract_numbers("expires after 30 minutes or six months, 1:500"), {"30", "6", "1:500"})


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = Settings()
        docs = load_documents(ROOT / "kb_documents.json")
        cls.retriever = Retriever(build_chunks(docs, s.chunk_sentences, s.chunk_stride), "bm25")

    def top(self, question):
        return self.retriever.retrieve(question, 3)["results"]

    def test_returns_three_distinct_docs(self):
        res = self.top("withdrawal manual review")
        self.assertEqual(len(res), 3)
        self.assertEqual(len({r["doc_id"] for r in res}), 3)
        self.assertEqual([r["rank"] for r in res], [1, 2, 3])

    def test_topical_ranking(self):
        self.assertEqual(self.top("Is a screenshot accepted as proof of address?")[0]["title"], "Address verification")
        self.assertEqual(self.top("my withdrawal is stuck, approve it manually")[0]["title"], "Withdrawal review")

    def test_off_topic_has_zero_coverage(self):
        res = self.top("weather forecast in Paris")
        self.assertTrue(all(r["coverage"] == 0 for r in res))

    def test_deterministic(self):
        q = "How long is a password reset link valid?"
        self.assertEqual(self.top(q), self.top(q))


if __name__ == "__main__":
    unittest.main()
