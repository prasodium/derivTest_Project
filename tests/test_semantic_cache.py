"""Semantic answer cache: similar questions reuse an earlier LLM answer; different ones don't.

Uses a fake OpenAI client, so no network or credits are needed.
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import Settings  # noqa: E402
from rag.generator import ExtractiveGenerator, OpenAIGenerator  # noqa: E402
from rag.semantic_cache import SemanticAnswerCache  # noqa: E402

CHUNK = {"rank": 1, "doc_id": "D2", "title": "Withdrawal review", "chunk_id": "D2#0",
         "chunk_text": "Support agents cannot bypass a manual review.", "score": 1.0,
         "bm25": 3.0, "dense": 0.6, "coverage": 0.5}
OTHER_CHUNK = dict(CHUNK, doc_id="D9", chunk_id="D9#0", chunk_text="Something else entirely.")
RESPONSE = {"insufficient": False, "sentences": [{"text": "Support agents cannot bypass a manual review.", "citations": ["D2"]}]}


def rec(qid, question, terms, results=(CHUNK,), missing=()):
    return {"query_id": qid, "question": question, "query_terms": list(terms),
            "terms_not_in_kb": list(missing), "results": [dict(r) for r in results]}


class FakeClient:
    chat_model = "fake-chat"

    def __init__(self, vectors):
        self.vectors = vectors
        self.chat_requests = 0

    def embed(self, texts):
        return [self.vectors[t] for t in texts]

    def chat_json(self, messages):
        self.chat_requests += 1
        return RESPONSE


Q_A = "My withdrawal is pending. Can support approve it manually?"
Q_B = "Can support manually approve my pending withdrawal?"  # paraphrase of Q_A
Q_C = "Can support manually approve my pending deposit?"  # one different KB term, low similarity
Q_D = "Can support not approve my pending withdrawal manually?"  # negated
VECTORS = {Q_A: [1.0, 0.0, 0.0], Q_B: [0.98, 0.2, 0.0], Q_C: [0.6, 0.8, 0.0], Q_D: [0.97, 0.24, 0.0]}
TERMS = ["withdrawal", "support", "manual"]


class SemanticCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.settings = Settings()
        self.client = FakeClient(VECTORS)
        self.backup = ExtractiveGenerator(self.settings, lambda t: 1.0, set(TERMS))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def generator(self, **cache_kwargs):
        cache = SemanticAnswerCache(self.tmp / "semantic.json", **cache_kwargs)
        return OpenAIGenerator(self.client, self.backup, cache), cache

    def test_paraphrase_reuses_answer(self):
        gen, cache = self.generator()
        first = gen.generate(rec("A", Q_A, TERMS))
        second = gen.generate(rec("B", Q_B, TERMS))
        self.assertEqual(self.client.chat_requests, 1)
        self.assertEqual(first["answer_source"], "llm")
        self.assertEqual(second["answer_source"], "semantic_cache")
        self.assertEqual(second["semantic_match"]["question"], Q_A)
        self.assertEqual(second["draft_answer"], first["draft_answer"])
        self.assertEqual(cache.hits, 1)

    def test_persists_across_runs(self):
        gen, cache = self.generator()
        gen.generate(rec("A", Q_A, TERMS))
        cache.save()
        gen2, _ = self.generator()  # fresh process reading the saved file
        draft = gen2.generate(rec("B", Q_B, TERMS))
        self.assertEqual(draft["answer_source"], "semantic_cache")
        self.assertEqual(self.client.chat_requests, 1)

    def test_low_similarity_calls_llm(self):
        gen, _ = self.generator()
        gen.generate(rec("A", Q_A, TERMS))
        draft = gen.generate(rec("C", Q_C, ["deposit", "support", "manual"]))
        self.assertEqual(draft["answer_source"], "llm")
        self.assertEqual(self.client.chat_requests, 2)

    def test_different_kb_terms_block_reuse_even_if_similar(self):
        gen, _ = self.generator(threshold=0.5)  # similarity alone would match
        gen.generate(rec("A", Q_A, TERMS))
        draft = gen.generate(rec("C", Q_C, ["deposit", "support", "review"]))  # 2+ differing KB terms
        self.assertEqual(draft["answer_source"], "llm")

    def test_negation_blocks_reuse(self):
        gen, _ = self.generator()
        gen.generate(rec("A", Q_A, TERMS))
        draft = gen.generate(rec("D", Q_D, TERMS))
        self.assertEqual(draft["answer_source"], "llm")

    def test_different_context_blocks_reuse(self):
        gen, _ = self.generator()
        gen.generate(rec("A", Q_A, TERMS))
        draft = gen.generate(rec("B", Q_B, TERMS, results=(CHUNK, OTHER_CHUNK)))
        self.assertEqual(draft["answer_source"], "llm")

    def test_wording_variant_reuses(self):
        variant = "My withdrawal is pending - can support approve it manually"  # same after normalization
        self.client.vectors[variant] = [0.99, 0.1, 0.0]
        gen, _ = self.generator()
        gen.generate(rec("A", Q_A, TERMS))
        draft = gen.generate(rec("A2", variant, TERMS))
        self.assertEqual(draft["answer_source"], "semantic_cache")
        self.assertEqual(self.client.chat_requests, 1)

    def test_same_question_text_is_not_a_semantic_hit(self):
        gen, cache = self.generator()
        gen.generate(rec("A", Q_A, TERMS))
        cache.save()
        gen2, _ = self.generator()
        draft = gen2.generate(rec("A", Q_A, TERMS))  # rerun: label stays 'llm' (exact cache replay)
        self.assertEqual(draft["answer_source"], "llm")

    def test_read_disabled(self):
        gen, _ = self.generator(read=False)
        gen.generate(rec("A", Q_A, TERMS))
        gen.generate(rec("B", Q_B, TERMS))
        self.assertEqual(self.client.chat_requests, 2)


if __name__ == "__main__":
    unittest.main()
