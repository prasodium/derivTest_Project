## Problem Statement
Build a small, replayable retrieval-augmented generation (RAG) pipeline for an Applied AI Engineer workflow.

The pipeline should answer user support questions using only a local knowledge base, return cited evidence, and reject answers when the evidence is weak or missing. This is not a one-shot notebook task. The evaluator will run your code from a clean checkout, may replace the sample files with equivalent fixtures, and will verify that your pipeline actually retrieves, grounds, and validates answers.

The task is intentionally scoped to practical execution: ingest documents, retrieve relevant context, generate a grounded answer, and run simple answer-quality checks before returning the final output.

---

## Input / Sample Data
Your implementation must read these files from disk:

- `kb_documents.json`
- `queries.json`

The evaluator may replace these files with different content using the same schema. Your code must not depend on exact wording, document order, or query IDs from the sample fixture.

### Sample `kb_documents.json`
```json
[
  {
    "doc_id": "D1",
    "title": "Password reset",
    "text": "If a user cannot log in, they can reset their password from the login page. Password reset links expire after 30 minutes. If the user no longer has access to their email, support must verify identity before updating the email address."
  },
  {
    "doc_id": "D2",
    "title": "Withdrawal review",
    "text": "Withdrawals may be placed into manual review when account verification is incomplete or unusual activity is detected. Support agents cannot bypass a manual review. Users should be asked to wait for the compliance team to finish the review."
  },
  {
    "doc_id": "D3",
    "title": "Trading account inactivity",
    "text": "A trading account may be archived after 12 months of inactivity. Archived accounts can usually be restored after the user completes a reactivation request. Open positions must be closed before archival."
  },
  {
    "doc_id": "D4",
    "title": "Address verification",
    "text": "Accepted proof of address documents include utility bills and bank statements dated within the last 6 months. Screenshots are not accepted. The name and address must be clearly visible."
  },
  {
    "doc_id": "D5",
    "title": "Leverage changes",
    "text": "Leverage limits depend on jurisdiction, account type, and instrument category. Support should not state a single universal leverage value unless it is explicitly present in the policy document for that user segment."
  }
]
```

### Sample `queries.json`
```json
[
  {
    "query_id": "Q1",
    "question": "My withdrawal is pending for a long time. Can support approve it manually?"
  },
  {
    "query_id": "Q2",
    "question": "I uploaded a screenshot of my bank app as proof of address. Is that acceptable?"
  },
  {
    "query_id": "Q3",
    "question": "What leverage do you offer on forex?"
  },
  {
    "query_id": "Q4",
    "question": "I lost access to my email and cannot reset my password. What should I do?"
  }
]
```

---

## MUST COMPLETE

### 1. Knowledge Base Ingestion and Retrieval
Build a retrieval step that loads the knowledge base and returns the most relevant document chunks for each query.

Requirements:
- Split or prepare documents in a way that supports retrieval.
- Return the top 3 retrieved results for each query.
- Save retrieval results to `retrieval_results.json`.
- Each retrieved result must include:
  - `doc_id`
  - `title`
  - retrieved text or chunk text
  - a relevance score or ranking position

You may use keyword search, embeddings, or a hybrid approach. Keep it simple and working.

### 2. Grounded Answer Generation
Generate an answer for each query using the retrieved context.

Requirements:
- The answer must be based only on retrieved knowledge base content.
- Each answer must include citations to the supporting `doc_id` values.
- If the retrieved context is insufficient or ambiguous, the system must return a safe fallback such as `INSUFFICIENT_EVIDENCE` instead of guessing.
- Save outputs to `answers.json`.

Each answer record must include:
- `query_id`
- `question`
- `retrieved_doc_ids`
- `answer`
- `citations`
- `used_fallback` (boolean)

### 3. Answer Validation Gate
Implement a validation step before finalizing outputs.

The validation should check at least:
- every non-fallback answer includes at least one citation
- cited documents were actually retrieved for that query
- the answer does not include claims that are clearly unsupported by the retrieved context

This does not need to be perfect. A practical heuristic check is enough.

Save validation results to `validation_report.json`.

Each validation record must include:
- `query_id`
- `passed` (boolean)
- `issues` (list of strings)

If validation fails for a query, the final output for that query should be converted to a fallback answer rather than leaving an ungrounded answer in place.

### 4. Replayable CLI or Run Command
Provide a simple run command such as:
```bash
python main.py
```
or
```bash
make run
```

The pipeline must regenerate outputs from the input files when run from a clean checkout.

---

## SHOULD ATTEMPT

### 5. Small Evaluation Summary
Add a short summary file `run_summary.md` that explains:
- which retrieval method you chose
- one tradeoff you made for speed vs quality
- which sample query was hardest and why

### 6. Basic Tests or Validation Script
Include a validation command such as:
```bash
python validate.py
```

It should check that:
- required artifacts exist
- JSON files are valid
- every query has retrieval results
- every final answer has citations or a fallback
- citations only reference retrieved documents

---

## STRETCH

### 7. Retrieval Debugging Aid
Add one of these:
- a similarity score threshold that triggers fallback
- a side-by-side comparison of top 3 retrieval results per query
- a simple hybrid retrieval mode and a note on when it helps

### 8. Structured Output for Product Use
Add a final machine-friendly file `final_responses.json` that contains only the cleaned, validated responses ready for downstream use.

---

## Required Artifacts or Expected Outcome
Your repository should produce:
- `kb_documents.json`
- `queries.json`
- `retrieval_results.json`
- `answers.json`
- `validation_report.json`
- `run_summary.md`
- optional: `final_responses.json`

The evaluator should be able to:
- run your pipeline from a clean checkout
- replace the sample input files with equivalent fixtures
- inspect retrieval, answer generation, and validation as separate steps
- verify that unsupported answers are turned into fallbacks instead of confident guesses

---

## Tools
Any programming language may be used. Python is fine. Any local or API-based model/tooling is acceptable if the setup is clear.

---

## Technical Constraints
- Do not hardcode answers for the sample queries.
- Do not rely on proprietary or remote data sources beyond the provided files.
- Keep the implementation bounded and practical for the time limit.
- The final answer for a query must be grounded in retrieved content or marked as fallback.
- The solution must work with replacement input files that follow the same schema.