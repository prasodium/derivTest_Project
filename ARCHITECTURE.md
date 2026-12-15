# Architecture: Grounded RAG Pipeline

The pipeline answers support questions **only** from a local knowledge base, with citations. When the evidence is weak or a draft fails validation, it returns `INSUFFICIENT_EVIDENCE`. It uses OpenAI (key in `.env`) when available, and runs fully offline without it.

## 1. System architecture

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        KB[(kb_documents.json)]
        QS[(queries.json)]
        ENV[".env<br/>OPENAI_API_KEY"]
    end

    subgraph UI["Entry points"]
        CLI["main.py<br/>batch CLI"]
        APP["app.py<br/>Streamlit chat"]
    end

    subgraph CORE["rag/ package"]
        ING["Ingest<br/>chunk + index"]
        RET["Retriever<br/>BM25 + embeddings (RRF)"]
        G1["Evidence gate"]
        GEN["Generator<br/>LLM or extractive"]
        VAL["Validation gate<br/>V1–V7"]
        OAI["OpenAI client"]
    end

    CACHE[(".cache/openai<br/>exact + semantic")]
    API{{"OpenAI API"}}
    OUT[("retrieval_results · answers<br/>validation_report · final_responses<br/>run_summary")]

    KB --> ING --> RET
    QS --> CLI
    CLI & APP --> RET
    RET --> G1 --> GEN --> VAL --> OUT
    ENV --> OAI
    RET -. embed .-> OAI
    GEN -. chat .-> OAI
    OAI <--> CACHE
    OAI <--> API
```

- **The validation gate has the final say.** LLM output is treated as a proposal.
- **The API key stays in memory only.** It is never written to the cache or to any output file.
- **No key means offline mode:** BM25 retrieval and an extractive generator.

## 2. Data path (batch stages)

```mermaid
flowchart TB
    A[(kb_documents.json)] --> S1["1 · Ingest<br/>3-sentence chunks"]
    B[(queries.json)] --> S2
    S1 --> S2["2 · Retrieve<br/>top-3 docs"] --> F1[(retrieval_results.json)]
    F1 --> S3["3 · Generate<br/>evidence gate → LLM / extractive"] --> F2[(.work/draft_answers.json)]
    F1 & F2 --> S4["4 · Validate<br/>fail → fallback"]
    S4 --> F3[(answers.json)] & F4[(validation_report.json)] & F5[(final_responses.json)] & F6[(run_summary.md)]
```

Each stage is its own command (`python main.py retrieve|generate|validate`) and reads the previous stage's output from disk.

## 3. Path of one question

```mermaid
sequenceDiagram
    participant U as CLI / Chat UI
    participant R as Retriever
    participant G as Evidence gate
    participant C as Semantic cache
    participant L as OpenAI LLM
    participant V as Validation gate

    U->>R: question
    R->>R: BM25 + embedding cosine → RRF → top 3 docs
    R->>G: retrieved chunks + scores
    alt weak evidence
        G-->>V: INSUFFICIENT_EVIDENCE
    else enough evidence
        G->>C: similar question with same context?
        alt hit
            C-->>V: reused answer (no LLM call)
        else miss
            C->>L: context + question (temp 0, JSON)
            L-->>V: sentences + citations
        end
    end
    V-->>U: grounded answer + citations, or fallback
```

## 4. Components

| Module | Role |
|---|---|
| `config.py` | `.env` loader, mode (`auto`/`openai`/`offline`), all thresholds |
| `ingest.py`, `text.py` | Schema check, 3-sentence chunks (stride 2), tokenize and stem |
| `retriever.py` | BM25 plus OpenAI embeddings, merged by Reciprocal Rank Fusion; best chunk per doc → top 3 |
| `generator.py` | Evidence gate (coverage ≥ 0.20 or cosine ≥ 0.35). The LLM returns sentences with citations, and the code adds the `[D2]` markers. The offline generator copies KB sentences. |
| `semantic_cache.py` | Reuses the answer to a similar earlier question: cosine ≥ 0.90, same context, same negation and numbers |
| `openai_client.py` | Embeddings and chat calls, with retries and an exact-request disk cache (reruns cost nothing) |
| `validator.py` | V1–V7 checks; any failure → fallback |
| `pipeline.py`, `service.py` | Batch stages / one-question service for the UI |
| `app.py` | Streamlit chat: answer, sources, how it was produced, evidence and checks |

**Validation gate**

| Check | Rule |
|---|---|
| V1 | The answer has at least one citation |
| V2 | Every citation was retrieved for this query |
| V3 | Inline markers match the citations; no uncited text |
| V4 | Each claim's terms are ≥ 60% present in the cited text |
| V5 | No numbers that aren't in the cited text |
| V6 | No flipped meaning ("accepted" vs "not accepted") |
| V7 | Fallbacks are well-formed |

## 5. Key tradeoffs

- **Hybrid retrieval:** better recall on paraphrases, at the cost of API calls. The caches keep that cost low.
- **The LLM writes, a heuristic gate decides:** answers read naturally and stay grounded, but subtle semantic contradictions can get past the gate.
- **Offline fallback:** always runnable and deterministic, though less fluent.
