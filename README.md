# rag-energie

Question answering over French building energy regulation (DPE, décret tertiaire / Éco Énergie Tertiaire), built around a rigorous evaluation: a hand-annotated test set, an LLM judge calibrated against human labels, and comparisons reported with confidence intervals.

> Status: week 1 — corpus collection and versioning. Results will be reported here as they come.

## Corpus

Public PDF documents published by French administrations (Ministère de la Transition écologique, ADEME, DREAL). The list lives in [`data/sources.yaml`](data/sources.yaml); each entry records its title, publisher, topic and URL. Downloaded files are versioned with DVC, not Git, and every run writes `data/corpus.lock.json` with the SHA-256 and size of each file.

## Quickstart

```bash
uv sync                    # Python env + dev tools (DVC, pytest, ruff)
uv run dvc repro           # download the corpus, then build the inventory
cat data/interim/inventory.csv
```

`data/interim/inventory.csv` lists pages and extractable characters per document, and flags documents with many low-text pages (likely scans or figure-heavy pages that will need a layout-aware parser).

## Evaluation set

`data/eval/questions.jsonl` holds one question per line. The schema is in [`src/rag_energie/eval_set.py`](src/rag_energie/eval_set.py):

```json
{"id": "q001", "question": "...", "reponse_attendue": "...",
 "passages": [{"doc": "<source id>", "page": 12, "section": "Art. 3", "extrait": "<exact excerpt>"}],
 "type": "factuelle | chiffree | multi_documents", "repondable": true,
 "difficulte": "facile | moyenne | difficile", "origine": "manuelle | llm_relue",
 "split": "dev | test", "commentaire": null}
```

- `page` is 1-based, as in a PDF viewer. `extrait` must appear in the text pypdf extracts from that page (or runs over to the next one); case, whitespace, hyphens, quotes and ligatures are ignored.
- An unanswerable question has `repondable: false`, `reponse_attendue: null` and no passage.
- `test` questions are held out until the final evaluation.

```bash
uv run python scripts/validate_eval.py                  # schema, ids, excerpts, distribution
uv run python scripts/validate_eval.py --skip-extraits  # without the PDFs (as in CI)
```

## Layout

```
data/sources.yaml          corpus manifest (tracked in Git)
data/raw/                  downloaded PDFs (tracked by DVC)
data/corpus.lock.json      checksums of the downloaded files
data/interim/              derived files (inventory, later chunks and indexes)
data/eval/questions.jsonl  hand-annotated evaluation set (tracked in Git)
src/rag_energie/           library code
scripts/                   pipeline entry points called by dvc.yaml
tests/                     unit tests (no network)
```

## Roadmap

1. Corpus collection and versioning
2. Hand-annotated evaluation set (questions, reference answers, supporting passages, unanswerable questions)
3. Baseline RAG
4. Hybrid retrieval and reranking, compared with confidence intervals
5. Calibrated LLM judge and paired statistical comparisons
6. Structured extraction with schema validation
7. Orchestration (Prefect), API (FastAPI), evaluation in CI, cost and latency tracking
8. Write-up of results and limitations
