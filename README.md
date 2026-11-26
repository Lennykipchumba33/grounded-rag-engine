# Grounded RAG Engine

[![CI](https://github.com/Lennykipchumba33/grounded-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Lennykipchumba33/grounded-rag-engine/actions/workflows/ci.yml)

A retrieval-augmented generation engine built around one rule: **an answer that is not supported by a retrieved passage is not an answer.** Every response carries the passages it was built from, and when nothing clears the relevance bar the system says so instead of guessing.

The point of this repository is the evaluation and the abstention behaviour, not the demo.

## Why this exists

Most RAG write-ups report that the answer looked right. That is not a measurement. A system that answers every question confidently scores well on vibes and fails in production, because the failures are exactly the questions it should have declined.

This engine separates four things that fail separately:

| Metric | Question it answers |
|---|---|
| `recall` | Did retrieval surface the right document at all? |
| `top1` | Did the right document rank first? |
| `abstention` | Did it decline the questions it had no evidence for? |
| `overall` | Did it do the right thing, case by case? |

`abstention` is the one nobody publishes. It is the one that decides whether a system is safe to put in front of a user.

## Architecture

```text
documents -> clean and tokenise -> overlapping chunks -> in-memory index
                                                     |
question ------------------------> term scoring ------+--> top-k passages
                                                           |
                                          relevance floor --+
                                                |            |
                                           below floor    above floor
                                                |            |
                                            abstain      generate(question, passages)
                                                             |
                                                    answer + cited sources
```

Three properties hold by construction:

1. **The model only ever sees retrieved passages.** `GroundedAnswerer` calls `generate(question, passages)` with nothing else. There is no path where the model is invoked without evidence.
2. **Below the floor, the model is not called.** Abstention is decided before any generation, so a weak retrieval cannot be papered over by fluent text.
3. **Every answer ships with its evidence.** `citation_block` renders `doc#chunk` for each passage with its score, so a reader can check the claim.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                # 34 tests
python demo.py                     # scorecard, then two questions
```

`demo.py` prints:

```text
== scorecard ==
cases 5 | answerable 4 | unanswerable 1
recall 1.00 | top1 1.00 | abstention 1.00 | overall 1.00
```

then a grounded answer with its evidence trail, and an abstention for a question the corpus does not cover.

## Using it

```python
from rag_engine import GroundedAnswerer, Index, citation_block

index = Index(chunk_size=120, overlap=20)
index.add("returns-policy", open("returns.md").read())

def generate(question, passages):
    # your LLM call, with the passages placed in the prompt
    ...

answer = GroundedAnswerer(index, generate, min_score=0.35).ask("can I return an opened item?")
print(answer.text)
print(citation_block(answer))
```

The `generate` function is injected rather than hard-coded. That is deliberate: it keeps retrieval, grounding and abstention testable without a network call, and lets the same engine run against any model.

## Licence auditing

`licenses.py` answers a question that blocks real deployments: which inputs may ship. It classifies assets as clear, review or blocked, and treats a missing or unrecognised licence as a blocker rather than a maybe. One blocked asset blocks the set.

```python
from licenses import Asset, audit, to_markdown

assets = [Asset("uci-bike", "dataset", "CC BY 4.0", "UCI"), Asset("vendor-model", "model", "", "internal")]
print(to_markdown(assets, audit(assets)))
```

## Test coverage

34 tests across four files, all run in CI on Python 3.10, 3.11 and 3.12 with ruff:

- `test_pipeline.py` chunking, tokenisation, whitespace handling, overlap correctness
- `test_rag_engine.py` retrieval ranking, source attachment, abstention paths, citation rendering
- `test_eval_suite.py` the four metrics, the high-floor failure mode, empty input
- `test_licenses.py` permissive, copyleft, non-commercial, missing and unrecognised licences

The abstention tests are the important ones. `test_abstains_when_nothing_clears_the_bar` asserts that the model is **never called** when retrieval fails, which is an assertion about control flow rather than output.

## Limitations

These are real and worth stating plainly.

- **Retrieval is lexical.** Term overlap with length normalisation, not embeddings. It is fast, inspectable and has no dependencies, but it will miss paraphrases that share no vocabulary. Swapping in a vector store means implementing three methods on `Index`.
- **The generator here is a stub.** `demo.py` and the tests use a placeholder in place of an LLM so the retrieval logic is what is being measured. Wiring a real model in is one function.
- **The corpus is small and synthetic.** It is a support-desk example built to exercise the failure modes. No claims are made about performance on a real document set.
- **Scoring is term-frequency, not calibrated.** The `min_score` floor is a setting, not a probability. The eval suite measures what happens at different floors rather than assuming one is correct.
- **No chunk reranking, no query rewriting, no hybrid search.** Each would help and none is implemented.
- **Single process, in memory.** No persistence, no concurrency, no large-corpus path.

## Licence

MIT.
