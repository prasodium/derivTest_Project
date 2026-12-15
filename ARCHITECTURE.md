# Architecture: Grounded RAG Pipeline for Support Questions

> This pipeline answers user support questions **only** from a local knowledge base. It returns cited evidence and refuses (`INSUFFICIENT_EVIDENCE`) when evidence is weak. It uses the **OpenAI API** (key in `.env`) for embeddings and answer generation. Every OpenAI output goes through a local validation gate, and the pipeline still runs fully offline when no key is present.

---

## 1. Design drivers

| Requirement (from the problem statement) | Design response |
|---|---|
| Runs from a clean checkout; the fixtures may be swapped | Nothing is keyed on `Q1`/`D3` or on document order. The index is rebuilt from the input files on every run. |
| Replayable | `temperature=0`, a fixed `seed`, and a **response cache** on disk keyed by a hash of each request, so reruns give identical artifacts. Sorting and tie-breaks are deterministic. |
| OpenAI key lives in `.env`, which is gitignored | The key is loaded at runtime only and never written to artifacts or logs. A `.env.example` is committed. **If the key is missing, the pipeline degrades gracefully** to BM25 retrieval and the extractive generator. |
| Answers grounded in the KB, with citations | The LLM sees **only** the retrieved chunks, tagged by `doc_id`, and must return strict JSON with citations or the fallback token. |
| Refuse when evidence is weak | Three layers: a retrieval score threshold, the LLM's own `INSUFFICIENT_EVIDENCE` option, and the post-generation validation gate. |
| Stages can be inspected separately | Each stage is its own CLI subcommand, reads the previous stage's artifact from disk, and writes its own artifact. |

---

## 2. System-level architecture

```mermaid
flowchart LR
    subgraph ENV["Runtime environment"]
        DOTENV[".env<br/>OPENAI_API_KEY<br/>OPENAI_MODEL (optional)<br/>OPENAI_EMBED_MODEL (optional)"]
        CLI["main.py CLI<br/>retrieve | generate | validate | all"]
        CFG["rag/config.py<br/>thresholds, paths, model names"]
    end

    subgraph INPUT["Input files (replaceable fixtures)"]
        KB[(kb_documents.json)]
        QS[(queries.json)]
    end

    subgraph CORE["rag/ package (local process)"]
        ING["Ingest<br/>schema check, normalize, chunk"]
        IDX["Index<br/>BM25 (lexical) + embedding matrix"]
        RET["Hybrid Retriever<br/>BM25 + cosine, fused by RRF"]
        GATE1["Evidence Gate<br/>score/coverage threshold"]
        GEN["Generator<br/>LLM (OpenAI) or Extractive (offline)"]
        VAL["Validation Gate<br/>V1–V7 checks"]
        OUT["Output writer<br/>final + summary"]
        OAI["OpenAI client wrapper<br/>retry, timeout, cache"]
    end

    subgraph EXT["External service"]
        API{{"OpenAI API<br/>/embeddings<br/>/chat/completions"}}
    end

    CACHE[(".cache/openai/<br/>exact: sha256(request) → response<br/>semantic: similar question → answer")]

    subgraph ART["Output artifacts"]
        R1[(retrieval_results.json)]
        R2[(answers.json)]
        R3[(validation_report.json)]
        R4[(final_responses.json)]
        R5[(run_summary.md)]
    end

    DOTENV --> OAI
    CLI --> CFG --> CORE
    KB --> ING --> IDX --> RET
    QS --> RET
    RET --> R1
    RET --> GATE1 --> GEN --> VAL
    VAL --> R2 & R3
    VAL --> OUT --> R4 & R5
    IDX -. embed chunks .-> OAI
    RET -. embed query .-> OAI
    GEN -. chat completion .-> OAI
    OAI <--> CACHE
    OAI <-->|HTTPS| API
```

**Trust boundaries**
- **Local, trusted:** input JSON files, config, and the validation gate. The gate has the final say.
- **External, untrusted output:** the OpenAI responses. They are treated as *proposals*. Nothing an LLM writes reaches `final_responses.json` without passing V1–V7.
- **Secrets:** `OPENAI_API_KEY` stays in process memory only. Request hashes in the cache exclude the key.

---

## 3. End-to-end data path

### 3.1 Stage view: what each stage reads and writes on disk

```mermaid
flowchart TB
    A[(kb_documents.json)] --> S1
    B[(queries.json)] --> S2

    S1["STAGE 1: INGEST<br/>Document → Chunk[]"] --> M1[["in-memory: chunks + BM25 index<br/>+ chunk embeddings (cached)"]]
    M1 --> S2["STAGE 2: RETRIEVE<br/>query → top-3 docs"]
    S2 --> F1[(retrieval_results.json)]

    F1 --> S3["STAGE 3: GENERATE<br/>evidence gate → LLM / extractive"]
    S3 --> F2[(.work/draft_answers.json)]

    F2 --> S4["STAGE 4: VALIDATE<br/>V1–V7, convert failures to fallback"]
    F1 --> S4
    S4 --> F3[(validation_report.json)]
    S4 --> F4[(answers.json)]
    S4 --> F5[(final_responses.json)]
    S4 --> F6[(run_summary.md)]
```

### 3.2 Request path for one query

```mermaid
sequenceDiagram
    autonumber
    participant CLI as main.py
    participant RET as Retriever
    participant OAI as OpenAI wrapper (+cache)
    participant API as OpenAI API
    participant G1 as Evidence Gate
    participant GEN as Generator
    participant VAL as Validation Gate
    participant FS as Artifacts

    CLI->>RET: question
    RET->>RET: BM25 score all chunks
    RET->>OAI: embed(question)
    OAI->>OAI: cache lookup sha256(model+text)
    alt cache miss
        OAI->>API: POST /embeddings
        API-->>OAI: vector
        OAI->>OAI: write cache
    end
    OAI-->>RET: query vector
    RET->>RET: cosine vs chunk vectors, fuse with RRF, max per doc, top 3
    RET->>FS: retrieval_results.json
    RET->>G1: top-3 chunks + scores
    alt evidence too weak
        G1-->>VAL: draft = INSUFFICIENT_EVIDENCE
    else evidence OK
        G1->>GEN: context = [D#] tagged chunks
        GEN->>OAI: semantic cache lookup (similar question + same context?)
        alt similar question already answered
            OAI-->>GEN: reuse stored answer (no chat call)
        end
        GEN->>OAI: chat(system rules + context + question), temp 0, JSON mode
        OAI->>API: POST /chat/completions (on cache miss)
        API-->>OAI: {"answer", "citations"}
        OAI-->>GEN: parsed JSON
        GEN-->>VAL: draft answer + citations
    end
    VAL->>VAL: V1–V7 checks against retrieved chunks
    alt any check fails
        VAL->>FS: answer = INSUFFICIENT_EVIDENCE, used_fallback = true, issues
    else all pass
        VAL->>FS: grounded answer + citations
    end
```

### 3.3 Data shapes as they move through the pipeline

| Hop | Shape |
|---|---|
| `kb_documents.json` → Ingest | `[{doc_id, title, text}]` |
| Ingest → Index | `Chunk{chunk_id:"D2#0", doc_id, title, text, tokens[], embedding[float]}` |
| `queries.json` → Retriever | `[{query_id, question}]` |
| Retriever → `retrieval_results.json` | `{query_id, question, results:[{rank, doc_id, title, chunk_id, chunk_text, bm25, dense, fused_score, coverage}]}` |
| Evidence gate → Generator | `context = "[D2] Withdrawal review: <chunk>\n[D4] ..."` |
| Generator → draft | `{query_id, draft_answer, citations[], generator:"openai:<model>" or "extractive", fallback_stage?}` |
| Validator → `validation_report.json` | `{query_id, passed, issues[], checks{V1..V7}, action}` |
| Validator → `answers.json` | `{query_id, question, retrieved_doc_ids, answer, citations, used_fallback, draft_answer, fallback_reason}` |
| Validator → `final_responses.json` | `{query_id, status:"answered" or "fallback", answer, citations}` |

---

## 4. Components

### 4.1 Configuration and secrets (`rag/config.py`, `.env`)
- A small standard-library loader in `config.py` reads `.env` at startup (no `python-dotenv` dependency) and never overrides variables that are already set. The variables:
  - `OPENAI_API_KEY`: required for OpenAI mode.
  - `OPENAI_MODEL`: chat model. Optional; a sensible default is set in `config.py`.
  - `OPENAI_EMBED_MODEL`: embedding model. Optional; default `text-embedding-3-small`.
- **Mode resolution:** the CLI flag `--mode openai|offline|auto` defaults to `auto`. In `auto`, OpenAI is used if a key is present, and offline otherwise. The mode in effect is recorded in `run_summary.md` and in every answer's `generator` field.
- All thresholds live in one place: `top_k=3`, `chunk_sentences=3`, `chunk_stride=2`, `min_coverage=0.20`, `min_dense_sim=0.35`, `min_sentence_support=0.30`, `secondary_doc_ratio=0.60`, `min_claim_support=0.60`, `FALLBACK_TOKEN="INSUFFICIENT_EVIDENCE"`.
- Committed: `.env.example`. Never committed: `.env`, `.cache/`, `.work/`.

### 4.2 OpenAI client wrapper (`rag/openai_client.py`)
- One place for every API call: `embed(texts) -> list[vector]` (batched) and `chat_json(messages) -> dict`.
- **Replayability:** `temperature=0`, a fixed `seed`, and `response_format={"type":"json_object"}`. Each request is hashed as `sha256(model + payload)` and cached under `.cache/openai/`. A rerun on the same inputs makes **zero** API calls and gives identical output. `--no-cache` forces fresh calls.
- **Resilience:** a timeout, plus 3 retries with exponential backoff on 429 and 5xx errors. If the API still fails, it logs a warning and that query falls back to the extractive path, so the run never crashes.

### 4.2b Semantic answer cache (`rag/semantic_cache.py`)
Saves chat calls, the most expensive part of a run, by reusing the answer of an earlier question that means the same thing. The lookup runs before every chat call. The question's embedding is already cached from retrieval, so the lookup costs nothing. A cached answer is reused only if all of these hold: cosine similarity ≥ 0.90; the retrieved context fingerprint is identical (sha256 of the sorted `(doc_id, chunk_text)` pairs); at most 1 knowledge-base term differs between the questions; negation and numbers are the same; the chat model and prompt hash are the same. A reused answer is a draft like any other and **still goes through the validation gate** against the current query's context. Entries persist in `.cache/openai/semantic_answers.json`, which is written atomically. Each answer records `answer_source` and `semantic_match`.

### 4.2c Interactive chat UI (`app.py`, `rag/service.py`)
`RAGService` builds the index and chunk embeddings once, then answers one question at a time through the same steps as the batch pipeline: retrieve, evidence gate, semantic cache or LLM or extractive, then `finalize()`, which runs the validation gate. `app.py` is a Streamlit chat front end on top of it. The service is cached with `st.cache_resource`, keyed by mode, retriever, KB content and cache settings, so the index isn't rebuilt on every message. The UI shows the answer and sources, how the answer was produced, the validation result, and expandable panels for the retrieved evidence and the V1–V7 checks.

### 4.3 Ingest (`rag/ingest.py`, `rag/text.py`)
- **Schema validation.** Each doc needs non-empty `doc_id`, `title` and `text`; each query needs `query_id` and `question`. Duplicate IDs are rejected, and malformed input fails with a clear error.
- **Chunking.** Sentence split, then sliding windows of 3 sentences with stride 2. Short docs become one chunk. The title is added to the *indexed* text, but the returned chunk text is the original.
- **Normalization (lexical path).** Lowercase, split on non-alphanumerics, remove stopwords, apply a light stemmer (`manually→manual`). Numbers are kept as tokens.

### 4.4 Retriever (`rag/retriever.py`)
- **Lexical:** BM25 (k1=1.5, b=0.75), in pure Python.
- **Dense:** cosine similarity between the query embedding and the chunk embeddings. Both come from OpenAI and are cached.
- **Fusion:** Reciprocal Rank Fusion, `score = Σ 1/(60 + rank_i)`. RRF does not depend on score scale, so it holds up when the fixtures are swapped.
- **Doc aggregation:** max chunk score per doc → top 3 **distinct** docs, each with its best chunk.
- **Modes:** `--retriever hybrid` (default when a key is present), `bm25` (offline default), or `dense`. Stretch #7: the side-by-side top-3 table in `run_summary.md` shows where BM25 and dense rankings disagree.

### 4.5 Evidence gate (pre-generation)
Short-circuits to `INSUFFICIENT_EVIDENCE` with no LLM call when either of these holds:
- the top doc's dense similarity is below `MIN_DENSE_SIM` **and** its lexical coverage is below `MIN_COVERAGE` (the query is off-topic for the KB);
- no retrieved chunk shares any content term or is semantically close.

### 4.6 Generator (`rag/generator.py`)
**OpenAIGenerator (primary).** The prompt contract is:
- *System:* "Answer only using the provided context. Every sentence must list the doc_id(s) it is based on. Do not add numbers, values, or policies not present in the context. If the context does not answer the question, set insufficient=true."
- *User:* the question and the context, each chunk tagged `[doc_id] title: text`.
- *Response:* `{"insufficient": bool, "sentences": [{"text": str, "citations": [doc_id]}]}`. **The code, not the model, builds the answer text** (`sentence [D2] sentence [D4]`), so inline markers always mirror the per-sentence citations. The first test run showed that gpt-4o-mini often leaves out inline markers when asked to write them itself. Citation IDs are passed through unchanged, so a wrong ID (e.g. `"2"` instead of `"D2"`) is caught by V2. A network or JSON error sends that query to the extractive backup.

**ExtractiveGenerator (offline and backup).** It picks the highest-overlap KB sentences (IDF-weighted, at most 3) from the top doc, and from other retrieved docs only if they scored at least 60% of the top doc. It then adds inline citations. Grounding holds by construction because the output is copied from the KB.

### 4.7 Validation gate (`rag/validator.py`): the final authority
| # | Check | Heuristic |
|---|---|---|
| V1 | Non-fallback answer has ≥ 1 citation | `len(citations) > 0` |
| V2 | Citations were retrieved for this query | `citations ⊆ retrieved_doc_ids` |
| V3 | Inline `[Dx]` markers in the text match `citations` | parse and compare the sets |
| V4 | Each sentence is supported | content-term recall of the sentence against its cited chunk text ≥ 0.6 |
| V5 | No invented numbers or quantities | every number or duration in the answer appears in the cited context |
| V6 | No flipped polarity | "can/accepted" in the answer vs "cannot/not accepted" in the source, or the reverse |
| V7 | Fallback is well-formed | fallback ⇒ `answer == FALLBACK_TOKEN` and `citations == []` |

If any check fails, the final answer becomes `INSUFFICIENT_EVIDENCE` with `used_fallback=true`. The draft and the issues stay in the record for auditing.

### 4.8 Outputs and summary (`rag/pipeline.py`, `rag/summary.py`)
- **`answers.json`** holds the final, post-gate answers plus the audit fields.
- **`final_responses.json`** holds the clean records for downstream use.
- **`run_summary.md`** records the mode in effect, the retrieval method, the speed-vs-quality tradeoff, the hardest query, counts (answered, fallback, converted by the gate), a per-query top-3 side-by-side table, and API call versus cache-hit counts.

---

## 5. Project layout

```
deriv test/
├── main.py                  # CLI: python main.py [all|retrieve|generate|validate] [--mode ...]
├── validate.py              # artifact checker (exit code ≠ 0 on failure)
├── app.py                   # Streamlit chat UI (streamlit run app.py)
├── Makefile                 # make run | make validate | make test
├── requirements.txt         # openai (only needed for OpenAI mode)
├── .env                     # OPENAI_API_KEY (gitignored, local only)
├── .env.example             # template committed to the repo
├── .gitignore               # .env, .cache/, .work/, __pycache__/
├── README.md
├── ARCHITECTURE.md
├── kb_documents.json
├── queries.json
├── rag/
│   ├── config.py            # env loading, mode resolution, thresholds
│   ├── io_utils.py          # schema validation, deterministic JSON writer
│   ├── text.py              # tokenize, stem, sentence split
│   ├── ingest.py            # Document → Chunk
│   ├── openai_client.py     # embeddings + chat, retry, disk cache
│   ├── retriever.py         # BM25, dense, RRF fusion, doc aggregation
│   ├── generator.py         # OpenAIGenerator, ExtractiveGenerator
│   ├── validator.py         # V1–V7
│   ├── pipeline.py          # stage orchestration + artifact writing
│   └── summary.py           # run_summary.md
├── tests/
│   ├── test_pipeline.py     # offline end-to-end, fixture swap, determinism
│   ├── test_validator.py    # hand-written bad drafts → fallback
│   └── fixtures/            # alternative KB and queries (renamed IDs, off-topic query)
├── .cache/openai/           # generated; response cache
└── .work/                   # generated; intermediate draft_answers.json
```

---

## 6. Run commands

```bash
pip install -r requirements.txt
python main.py                         # all stages, auto mode (OpenAI if a key is in .env)
python main.py --mode offline          # no network: BM25 + extractive
python main.py retrieve                # stage 1–2 only → retrieval_results.json
python main.py generate                # stage 3 → .work/draft_answers.json
python main.py validate                # stage 4 → answers / validation_report / final_responses / summary
python validate.py                     # artifact checker
python -m unittest                     # tests (offline, no key needed)
```

---

## 7. Expected behaviour on the sample queries

| Query | Expected top doc | Expected outcome |
|---|---|---|
| Withdrawal pending, can support approve manually? | Withdrawal review | Answered: agents cannot bypass manual review; the user must wait for compliance. |
| Screenshot as proof of address? | Address verification | Answered: screenshots are not accepted; a utility bill or bank statement ≤ 6 months old is. V6 guards polarity. |
| What leverage on forex? | Leverage changes | **Hardest.** Retrieval is strong, but the KB has no forex value. An LLM may be tempted to state a number such as "1:500"; V5 blocks that. Observed: in OpenAI mode the model returns `insufficient` (fallback); in offline mode the extractive answer says only that leverage depends on jurisdiction, account type and instrument. |
| Lost email access, can't reset password | Password reset | Answered: support must verify identity before updating the email. |

---

## 8. Key tradeoffs
- **Hybrid retrieval (BM25 + OpenAI embeddings)** improves recall on paraphrases ("approve manually" vs "manual review"), at the cost of network latency and API spend. The cache makes reruns free.
- **The LLM writes the answer, a local gate decides whether it ships.** This gives answers that read naturally without trusting the model. The gate is heuristic: it catches uncited claims, invented numbers and flipped polarity, but not subtle semantic contradictions.
- **Offline fallback.** The evaluator can run without a key, and the results are still grounded, just less fluent.
