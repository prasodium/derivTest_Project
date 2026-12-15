# Run Summary

## Configuration
- Mode: **openai**; generator(s): `openai:gpt-4o-mini`
- Retriever: `hybrid`; top_k=3; chunks = 3-sentence windows, stride 2
- Evidence gate: coverage >= 0.2 or cosine >= 0.35
- Validation gate: claim support >= 0.6, plus citation, number and polarity checks

## Results
- 4 queries: **3 answered**, 1 fallback (1 refused before/at generation, 0 converted by the validation gate)

| query | status | citations | action | answer source | issues |
|---|---|---|---|---|---|
| Q1 | answered | D2 | kept | llm | 0 |
| Q2 | answered | D4 | kept | llm | 0 |
| Q3 | fallback | - | fallback_upstream | llm | 0 |
| Q4 | answered | D1 | kept | llm | 0 |

**Semantic answer cache:** 0 answer(s) reused from similar earlier questions (similarity >= 0.9, same retrieved context), so 0 chat call(s) were not needed. Reused answers still passed the validation gate.

## Retrieval method
**Hybrid**: BM25 (lexical) and OpenAI embedding cosine (semantic), merged with Reciprocal Rank Fusion (k=60), then aggregated to the best chunk per document. BM25 catches exact policy terms; embeddings catch paraphrases ("approve it manually" vs "bypass a manual review"). RRF is rank-based, so it needs no score calibration when the fixtures change.

## Speed vs quality tradeoff
Answers are written by an LLM (more natural than copied sentences) but every draft must pass a **heuristic** validation gate (lexical support, number and polarity checks) rather than a second LLM-as-judge call. That keeps the run fast and cheap and fully deterministic (responses are cached on disk), at the cost of missing subtle semantic contradictions and occasionally rejecting a good paraphrase (it then falls back, which is the safe failure mode).

## Hardest query
**Q3: "What leverage do you offer on forex?"**

- Retrieval put **D5 (Leverage changes)** first with term coverage 0.33, so the topic is in the knowledge base.
- But the question terms `offer`, `forex` appear **nowhere** in the knowledge base. The KB covers the general topic, not the specific fact asked for, which is the classic trap where a model is tempted to fill the gap with a plausible guess.
- BM25 and embedding rankings disagree: BM25 ['D5', 'D1', 'D2'] vs dense ['D5', 'D3', 'D2'].
- Outcome: **fallback** (model reported the context does not answer the question).

## Retrieval debugging: top 3 side by side

| query | #1 | #2 | #3 |
|---|---|---|---|
| Q1 | D2 Withdrawal review (bm25 4.39, cov 0.43, cos 0.64) | D5 Leverage changes (bm25 0.54, cov 0.14, cos 0.13) | D1 Password reset (bm25 0.53, cov 0.14, cos 0.23) |
| Q2 | D4 Address verification (bm25 7.75, cov 0.71, cos 0.64) | D1 Password reset (bm25 0.86, cov 0.14, cos 0.19) | D2 Withdrawal review (bm25 0.00, cov 0.00, cos 0.27) |
| Q3 | D5 Leverage changes (bm25 2.32, cov 0.33, cos 0.57) | D3 Trading account inactivity (bm25 0.00, cov 0.00, cos 0.20) | D2 Withdrawal review (bm25 0.00, cov 0.00, cos 0.16) |
| Q4 | D1 Password reset (bm25 7.91, cov 0.80, cos 0.52) | D2 Withdrawal review (bm25 0.00, cov 0.00, cos 0.23) | D3 Trading account inactivity (bm25 0.00, cov 0.00, cos 0.21) |

BM25-only vs embedding-only document ranking (hybrid helps where these differ):

- Q1: BM25 ['D2', 'D5', 'D1'] | dense ['D2', 'D3', 'D4']  <- differs
- Q2: BM25 ['D4', 'D1', 'D2'] | dense ['D4', 'D2', 'D1']  <- differs
- Q3: BM25 ['D5', 'D1', 'D2'] | dense ['D5', 'D3', 'D2']  <- differs
- Q4: BM25 ['D1', 'D2', 'D3'] | dense ['D1', 'D2', 'D3']

## Known limitations
- The validation gate is lexical. It catches uncited claims, invented numbers and flipped negations, not subtle semantic contradictions.
- Thresholds are ratios chosen to transfer across fixtures, not tuned per query; very short questions have coarse coverage values.
