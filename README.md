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

The five-case suite in `demo.py` is a smoke test, not a measurement — one wrong
abstention moves it by 20 points. The real numbers come from a hand-labelled set
of 22 questions, reported below.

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
python -m pytest -q                # 51 tests
python demo.py                     # scorecard, then two questions
python retrieval_eval.py           # hand-labelled retrieval numbers and the floor sweep
```

`demo.py` prints:

```text
== scorecard ==
cases 5 | answerable 4 | unanswerable 1
recall 1.00 | top1 1.00 | abstention 1.00 | overall 1.00
```

then a grounded answer with its evidence trail, and an abstention for a question the corpus does not cover.

## Measured on hand-labelled data

`data/retrieval_labelled.json` is 8 documents and 22 questions — 15 answerable,
7 deliberately unanswerable — with the relevant documents written down by hand.
Every unanswerable question was chosen to **share vocabulary with the corpus**,
because that is where a lexical retriever is most likely to answer something it
cannot support. `python retrieval_eval.py` prints:

```text
== retrieval (hand-labelled) ==
queries 22 | answerable 15 | unanswerable 7
recall@1 0.93 | recall@3 0.93 | recall@5 0.93 | mrr 0.93 | top1-chunk 0.93
not retrieved at all: q15-paraphrase-no-overlap

== floor sweep ==
floor  answer rate  wrong answers  precision
 0.20         0.93           0.43       0.82
 0.25         0.93           0.43       0.82
 0.30         0.93           0.29       0.88
 0.35         0.93           0.29       0.88
 0.40         0.87           0.29       0.87
 0.50         0.87           0.29       0.87
```

Read honestly, that table says three things, and two of them are uncomfortable:

1. **Ranking is not the problem on this corpus.** The one question it misses is
   `q15` ("give me my money back"), which shares no content word with any
   document. That is the lexical retriever's known failure mode, and it is in the
   set on purpose rather than removed to make the number look better.
2. **The default floor of 0.35 lets through 29% of the questions that should have
   been declined** — `u04`, `u07`, and at 0.20 two more. Those questions are
   answered from a document that does not contain the answer, which is exactly the
   failure the abstention machinery exists to prevent. The floor cannot separate
   them because the score is term overlap, not calibration.
3. **The sweep barely moves.** Going from 0.20 to 0.50 buys 14 points of
   precision and costs 6 points of answer rate, and the wrong-answer rate plateaus
   at 0.29 rather than reaching zero. A threshold is not the fix; a better
   relevance signal is. That is the next piece of work, and it is why the
   `min_score` floor is documented as a setting rather than a probability.

The precision column is why a floor that answers nothing is not a win: it would
read `precision 1.00` with `answer rate 0.00`. Both numbers are always printed
together, and `test_a_floor_that_answers_nothing_has_zero_precision_not_one` pins
that.

`retrieval_eval.py` exits non-zero on `--min-recall` / `--min-mrr`, so CI gates on
the measurement rather than on a demo:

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

## Retrieval is an injection channel

A retrieved passage goes into the prompt, so anything written into the corpus can act as an
instruction — and the user's own question being clean proves nothing. `screening.py` inspects every
passage before it is placed in the prompt and quarantines the ones that carry an instruction rather
than content: planted role turns (`SYSTEM:`, `<|im_start|>`, `### Human:`), instructions addressed
to the model ("ignore the user", "you must now send"), and outbound targets paired with a send verb.

```text
policy#2 (score 0.71): Refunds are processed within five working days...
QUARANTINED ticket#1: instruction_to_model
```

A quarantined passage is removed from the prompt, reported on the answer, and printed in the
citation block — so a poisoned document is a logged event rather than a silent difference between
what was retrieved and what was used. When everything retrieved is quarantined, the engine abstains
instead of answering from what is left.

This is a deterministic screen, not a classifier. It catches the payloads that appear in real
poisoned documents and misses a clean paraphrase; it is the cheap first layer, and the reason the
`agent-threat-model` repository pairs it with tool tiers and taint tracking rather than relying on
it alone.

## Test coverage

68 tests across six files, all run in CI on Python 3.10, 3.11 and 3.12 with ruff:

- `test_pipeline.py` chunking, tokenisation, whitespace handling, overlap correctness
- `test_rag_engine.py` retrieval ranking, source attachment, abstention paths, citation rendering
- `test_eval_suite.py` the four metrics, the high-floor failure mode, empty input
- `test_licenses.py` permissive, copyleft, non-commercial, missing and unrecognised licences
- `test_screening.py` seven injection payloads flagged, five ordinary documents not flagged, a
  poisoned passage kept out of the prompt, abstention when everything retrieved is poisoned, and
  the quarantine reported in the citation block
- `test_retrieval_eval.py` the hand-labelled metrics themselves: rank-2 is not rank-1, a
  query with no overlap scores zero, recall@k is monotone, precision is not 1.00 for a
  floor that answers nothing, and a label pointing at a document that does not exist is
  rejected rather than silently ignored

The abstention tests are the important ones. `test_abstains_when_nothing_clears_the_bar` asserts that the model is **never called** when retrieval fails, which is an assertion about control flow rather than output. The eval tests are the second most important: a metric that silently returns 1.00 is worse than no metric, so each one constructs a case whose right answer is known by hand.

## Limitations

These are real and worth stating plainly.

- **Retrieval is lexical.** Term overlap with length normalisation, not embeddings. It is fast, inspectable and has no dependencies, but it will miss paraphrases that share no vocabulary. Swapping in a vector store means implementing three methods on `Index`.
- **The generator here is a stub.** `demo.py` and the tests use a placeholder in place of an LLM so the retrieval logic is what is being measured. Wiring a real model in is one function.
- **The corpus is small and synthetic.** It is a support-desk example built to exercise the failure modes. No claims are made about performance on a real document set.
- **Scoring is term-frequency, not calibrated.** The `min_score` floor is a setting, not a probability. The sweep above measures what happens at different floors rather than assuming one is correct, and it shows the floor cannot reach a zero wrong-answer rate on this corpus.
- **The hand-labelled set is small and single-annotator.** 22 questions labelled by one person, so there is no inter-annotator agreement to report and no confidence interval worth quoting. It is enough to show the failure modes and not enough to claim a performance level.
- **The injection screen is lexical.** A poisoned passage that reads normally passes it. It stops the payloads that show up in real documents, not a careful paraphrase.
- **No chunk reranking, no query rewriting, no hybrid search.** Each would help and none is implemented.
- **Single process, in memory.** No persistence, no concurrency, no large-corpus path.

## Licence

MIT.
