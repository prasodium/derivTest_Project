PYTHON ?= python3

.PHONY: run offline validate test clean install

install:          ## install optional OpenAI dependency
	$(PYTHON) -m pip install -r requirements.txt

run:              ## full pipeline (OpenAI if OPENAI_API_KEY is set, else offline)
	$(PYTHON) main.py

offline:          ## full pipeline with no network (BM25 + extractive)
	$(PYTHON) main.py --mode offline

validate:         ## check generated artifacts
	$(PYTHON) validate.py

test:             ## unit + end-to-end tests (offline, no key needed)
	$(PYTHON) -m unittest discover -s tests -v

clean:            ## remove generated artifacts (keeps input fixtures)
	rm -rf retrieval_results.json answers.json validation_report.json final_responses.json run_summary.md .work
