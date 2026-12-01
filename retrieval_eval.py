"""Retrieval evaluation on a hand-labelled set, with retrieval separated from generation.

`eval_suite.py` answers the operational question: given a floor, does the system
do the right thing case by case? This module answers the engineering question
underneath it: **how good is the retrieval itself, and how much of the score is
the floor's doing rather than the ranker's?**

Three things are measured here that the operational suite cannot see:

  * **recall@k** at several cut-offs, so a ranker that finds the document at
    position 4 is not scored the same as one that finds it at position 1
  * **MRR**, the mean of 1/rank of the first correct passage
  * **abstention at every floor**, so the recall/abstention trade-off is a curve
    with numbers on it rather than one setting someone picked

The labels are hand-written in `data/retrieval_labelled.json` and are committed
with the corpus. No number in the README comes from a run that was not produced
by `python retrieval_eval.py`.

Usage:

    python retrieval_eval.py                      # human-readable report
    python retrieval_eval.py --json out.json      # machine-readable
    python retrieval_eval.py --sweep              # the floor sweep only

Exit code is 0 unless `--min-recall`/`--min-mrr` are given and not met, which is
what a CI gate uses.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag_engine import Index

DATA = Path(__file__).parent / "data" / "retrieval_labelled.json"


@dataclass(frozen=True)
class LabelledQuery:
    """One question with the passages a human judged relevant to it.

    `relevant` holds `doc_id` values, not chunk positions. Chunking is an
    implementation detail: a retriever that surfaces the right document from the
    wrong chunk has still not found the evidence, so `first_rank` counts the
    chunk and `doc_rank` counts the document, and both are reported.
    """

    query_id: str
    question: str
    relevant: tuple[str, ...] = ()
    unanswerable: bool = False
    note: str = ""


def load_labelled(path: Path = DATA) -> tuple[list[tuple[str, str]], list[LabelledQuery]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    corpus = [(doc["id"], doc["text"]) for doc in data["corpus"]]
    queries = [
        LabelledQuery(
            query_id=q["id"],
            question=q["question"],
            relevant=tuple(q.get("relevant", ())),
            unanswerable=bool(q.get("unanswerable", False)),
            note=q.get("note", ""),
        )
        for q in data["queries"]
    ]
    seen = {doc_id for doc_id, _ in corpus}
    for q in queries:
        unknown = [doc for doc in q.relevant if doc not in seen]
        if unknown:
            raise ValueError(f"{q.query_id}: labels reference unknown documents {unknown}")
        if q.unanswerable and q.relevant:
            raise ValueError(f"{q.query_id}: unanswerable query cannot have relevant documents")
        if not q.unanswerable and not q.relevant:
            raise ValueError(f"{q.query_id}: answerable query needs at least one relevant document")
    return corpus, queries


@dataclass
class QueryScore:
    query_id: str
    unanswerable: bool
    best_score: float
    chunk_rank: int | None        # 1-based rank of the first chunk from a relevant document
    doc_rank: int | None          # 1-based rank of the first relevant document, chunks collapsed
    returned: list[str] = field(default_factory=list)

    @property
    def reciprocal_rank(self) -> float:
        return 0.0 if self.doc_rank is None else 1.0 / self.doc_rank


def _doc_order(hits) -> list[str]:
    """Distinct documents in the order their best-ranked chunk appeared."""
    order: list[str] = []
    for hit in hits:
        doc = hit.passage.doc_id
        if doc not in order:
            order.append(doc)
    return order


def score_query(index: Index, q: LabelledQuery, k: int = 10) -> QueryScore:
    hits = index.search(q.question, k=k)
    best = hits[0].score if hits else 0.0
    docs = _doc_order(hits)
    doc_rank = next((i + 1 for i, doc in enumerate(docs) if doc in q.relevant), None)
    chunk_rank = next(
        (i + 1 for i, hit in enumerate(hits) if hit.passage.doc_id in q.relevant), None
    )
    return QueryScore(q.query_id, q.unanswerable, best, chunk_rank, doc_rank, docs)


@dataclass
class RetrievalReport:
    scores: list[QueryScore]

    @property
    def answerable(self) -> list[QueryScore]:
        return [s for s in self.scores if not s.unanswerable]

    @property
    def unanswerable(self) -> list[QueryScore]:
        return [s for s in self.scores if s.unanswerable]

    def recall_at(self, k: int) -> float:
        """Share of answerable queries whose relevant document is in the top k documents."""
        if not self.answerable:
            return 0.0
        found = sum(1 for s in self.answerable if s.doc_rank is not None and s.doc_rank <= k)
        return found / len(self.answerable)

    @property
    def mrr(self) -> float:
        if not self.answerable:
            return 0.0
        return sum(s.reciprocal_rank for s in self.answerable) / len(self.answerable)

    @property
    def chunk_top1(self) -> float:
        """Share where the single best-scoring chunk came from a relevant document."""
        if not self.answerable:
            return 0.0
        return sum(1 for s in self.answerable if s.chunk_rank == 1) / len(self.answerable)

    def false_answer_rate(self, floor: float) -> float:
        """Share of unanswerable queries whose best score cleared the floor.

        This is the number that decides whether a floor is safe. It is measured
        on questions that share vocabulary with the corpus, which is where a
        lexical retriever is most likely to be fooled.
        """
        if not self.unanswerable:
            return 0.0
        return sum(1 for s in self.unanswerable if s.best_score >= floor) / len(self.unanswerable)

    def answer_rate(self, floor: float) -> float:
        """Share of answerable queries that would get an answer at this floor."""
        if not self.answerable:
            return 0.0
        return sum(1 for s in self.answerable if s.best_score >= floor) / len(self.answerable)

    def missed(self) -> list[QueryScore]:
        """Answerable queries where the relevant document never appeared."""
        return [s for s in self.answerable if s.doc_rank is None]

    def report(self, ks: tuple[int, ...] = (1, 3, 5)) -> str:
        lines = [
            (f"queries {len(self.scores)} | answerable {len(self.answerable)} "
             f"| unanswerable {len(self.unanswerable)}"),
            " | ".join(f"recall@{k} {self.recall_at(k):.2f}" for k in ks)
            + f" | mrr {self.mrr:.2f} | top1-chunk {self.chunk_top1:.2f}",
        ]
        missed = self.missed()
        if missed:
            lines.append(f"not retrieved at all: {', '.join(s.query_id for s in missed)}")
        return "\n".join(lines)

    def sweep(self, floors: tuple[float, ...]) -> list[dict[str, float]]:
        """The recall/abstention trade-off, one row per floor.

        A floor is only defensible if the row shows what it costs. Three numbers
        per row, and they are not the same number:

          * `answer_rate`     share of answerable questions the floor lets through
          * `wrong_answers`   share of unanswerable questions it lets through
          * `precision`       of the questions it does answer, the share that were
                              answerable. This is the one a user feels, and it is
                              the one an accuracy-only report hides.

        A floor that answers nothing scores 1.00 precision and is useless, so
        precision is always read next to `answer_rate`.
        """
        rows = []
        for floor in floors:
            answer_rate = self.answer_rate(floor)
            wrong = self.false_answer_rate(floor)
            answered = self.answer_rate(floor) * len(self.answerable) + wrong * len(self.unanswerable)
            correct = self.answer_rate(floor) * len(self.answerable)
            rows.append(
                {
                    "floor": floor,
                    "answer_rate": round(answer_rate, 3),
                    "wrong_answers": round(wrong, 3),
                    "precision": round(correct / answered, 3) if answered else 0.0,
                }
            )
        return rows

    def to_dict(self) -> dict[str, Any]:
        return {
            "queries": len(self.scores),
            "answerable": len(self.answerable),
            "unanswerable": len(self.unanswerable),
            "recall_at": {str(k): round(self.recall_at(k), 3) for k in (1, 3, 5)},
            "mrr": round(self.mrr, 3),
            "top1_chunk": round(self.chunk_top1, 3),
            "missed": [s.query_id for s in self.missed()],
            "per_query": [
                {
                    "id": s.query_id,
                    "unanswerable": s.unanswerable,
                    "best_score": round(s.best_score, 3),
                    "doc_rank": s.doc_rank,
                    "returned": s.returned,
                }
                for s in self.scores
            ],
        }


def evaluate_labelled(
    corpus: list[tuple[str, str]],
    queries: list[LabelledQuery],
    *,
    chunk_size: int = 40,
    overlap: int = 10,
    k: int = 10,
) -> RetrievalReport:
    index = Index(chunk_size=chunk_size, overlap=overlap)
    index.add_many(corpus)
    return RetrievalReport([score_query(index, q, k=k) for q in queries])


def _fmt_sweep(rows: list[dict[str, float]]) -> str:
    out = [f"{'floor':>5} {'answer rate':>12} {'wrong answers':>14} {'precision':>10}"]
    for row in rows:
        out.append(
            f"{row['floor']:>5.2f} {row['answer_rate']:>12.2f} {row['wrong_answers']:>14.2f} "
            f"{row['precision']:>10.2f}"
        )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--sweep", action="store_true", help="print only the floor sweep")
    parser.add_argument("--min-recall", type=float, default=None)
    parser.add_argument("--min-mrr", type=float, default=None)
    args = parser.parse_args(argv)

    corpus, queries = load_labelled(args.data)
    report = evaluate_labelled(corpus, queries)

    if args.sweep:
        print(_fmt_sweep(report.sweep((0.20, 0.25, 0.30, 0.35, 0.40, 0.50))))
    else:
        print("== retrieval (hand-labelled) ==")
        print(report.report())
        print()
        print("== floor sweep ==")
        print(_fmt_sweep(report.sweep((0.20, 0.25, 0.30, 0.35, 0.40, 0.50))))

    if args.json:
        args.json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    failed = False
    if args.min_recall is not None and report.recall_at(3) < args.min_recall:
        print(f"\nrecall@3 {report.recall_at(3):.2f} is below the {args.min_recall:.2f} floor")
        failed = True
    if args.min_mrr is not None and report.mrr < args.min_mrr:
        print(f"\nmrr {report.mrr:.2f} is below the {args.min_mrr:.2f} floor")
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
