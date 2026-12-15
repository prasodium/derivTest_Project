# Grounded RAG Pipeline for Support Questions

This pipeline answers support questions **only** from a local knowledge base. Every answer cites the documents it uses, and the pipeline returns `INSUFFICIENT_EVIDENCE` instead of guessing when the evidence is weak or a draft fails validation.

The design is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Quick start

```bash
# Offline: Python 3.10+ standard library only, no key or network needed
python main.py --mode offline
python validate.py

# With OpenAI (hybrid retrieval with embeddings, LLM answers)
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env          # then put your OPENAI_API_KEY in .env
.venv/bin/python main.py      # auto mode: uses OpenAI when a key is set, otherwise offline
```

Make targets: `make run`, `make offline`, `make validate`, `make test`, `make clean`.

## Stages

Each stage can be run on its own and reads the previous stage's output from disk:

| Command | Reads | Writes |
|---|---|---|
| `python main.py retrieve` | `kb_documents.json`, `queries.json` | `retrieval_results.json` |
| `python main.py generate` | `retrieval_results.json` | `.work/draft_answers.json` |
| `python main.py validate` | retrieval results and drafts | `answers.json`, `validation_report.json`, `final_responses.json`, `run_summary.md` |
| `python main.py` | everything | all of the above |

Useful options: `--kb PATH`, `--queries PATH`, `--out DIR`, `--mode auto|openai|offline`, `--retriever auto|bm25|dense|hybrid`, `--model`, `--embed-model`, `--no-cache`, `-q`.

## Swapping fixtures

Replace `kb_documents.json` and `queries.json` with files that use the same schema, or point at other files:

```bash
python main.py --kb path/to/kb.json --queries path/to/queries.json --out results/
python validate.py --out results/ --kb path/to/kb.json --queries path/to/queries.json
```

Nothing depends on sample IDs, wording or document order. `tests/fixtures/` holds a second knowledge base with different IDs and an off-topic query, and the tests run the pipeline on it.

## How grounding is enforced

1. **Evidence gate:** before generating, the pipeline refuses if the best retrieved chunk covers less than 20% of the question's terms. In OpenAI mode it also refuses if the best embedding similarity is below 0.35.
2. **Generator:** both generators see only the top 3 retrieved chunks.
   - The OpenAI model returns its answer as a list of sentences, each with its own citations, and the code adds the `[doc_id]` markers.
   - The offline generator copies knowledge-base sentences.
3. **Validation gate (V1–V7):** a draft must pass seven checks:
   - it has at least one citation;
   - every cited document was retrieved for this query;
   - the inline markers match the citations;
   - each sentence is lexically supported by the documents it cites;
   - it contains no numbers that aren't in the source;
   - it doesn't flip the source's meaning (e.g. "accepted" vs "not accepted");
   - fallbacks are well-formed.

   A draft that fails any check becomes `INSUFFICIENT_EVIDENCE`. The rejected draft and the reasons stay in `answers.json` and `validation_report.json`.

## Reproducibility

OpenAI calls use `temperature=0` and a fixed seed, and every response is cached in `.cache/openai/`. A second run on the same inputs makes no API calls and writes byte-identical files. Offline mode is fully deterministic. Your `.env` key is only read while the program runs and is never written to any output file.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests run offline. They cover the stemmer and tokenizer, retrieval ranking, each validator check on hand-written bad drafts, an end-to-end run, the swapped fixture, running each stage on its own, and byte-identical reruns.
