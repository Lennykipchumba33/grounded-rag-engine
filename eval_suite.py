"""Retrieval evaluation that measures abstention, not just accuracy.

Accuracy alone rewards a system for guessing. This suite scores four things
separately because they fail separately: does it find the right document, does
it rank it first, does it decline when it should, and does it stay quiet when
there is nothing to find. A system can be accurate and still be unsafe.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag_engine import GroundedAnswerer, Index


@dataclass(frozen=True)
class Case:
    question: str
    expected_doc: str | None      # None means the correct behaviour is to abstain
    note: str = ""


@dataclass
class CaseResult:
    case: Case
    answered: bool
    top_doc: str | None
    hit: bool
    correct_behaviour: bool


@dataclass
class Scorecard:
    results: list[CaseResult]

    def _rate(self, predicate) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if predicate(r)) / len(self.results)

    @property
    def answerable(self) -> list[CaseResult]:
        return [r for r in self.results if r.case.expected_doc is not None]

    @property
    def unanswerable(self) -> list[CaseResult]:
        return [r for r in self.results if r.case.expected_doc is None]

    @property
    def recall(self) -> float:
        """Share of answerable questions where the right document was retrieved."""
        if not self.answerable:
            return 0.0
        return sum(1 for r in self.answerable if r.hit) / len(self.answerable)

    @property
    def top1(self) -> float:
        """Share where the right document ranked first."""
        if not self.answerable:
            return 0.0
        return sum(1 for r in self.answerable
                   if r.answered and r.top_doc == r.case.expected_doc) / len(self.answerable)

    @property
    def abstention(self) -> float:
        """Share of unanswerable questions correctly declined."""
        if not self.unanswerable:
            return 0.0
        return sum(1 for r in self.unanswerable if not r.answered) / len(self.unanswerable)

    @property
    def accuracy(self) -> float:
        return self._rate(lambda r: r.correct_behaviour)

    def report(self) -> str:
        return (
            f"cases {len(self.results)} | answerable {len(self.answerable)} "
            f"| unanswerable {len(self.unanswerable)}\n"
            f"recall {self.recall:.2f} | top1 {self.top1:.2f} | "
            f"abstention {self.abstention:.2f} | overall {self.accuracy:.2f}"
        )

    def failures(self) -> list[CaseResult]:
        return [r for r in self.results if not r.correct_behaviour]


def _stub_generate(question, passages):
    return "answer"


def evaluate(index: Index, cases: list[Case], min_score: float = 0.35) -> Scorecard:
    answerer = GroundedAnswerer(index, _stub_generate, min_score=min_score)
    results: list[CaseResult] = []
    for case in cases:
        answer = answerer.ask(case.question)
        top = answer.sources[0].passage.doc_id if answer.sources else None
        if case.expected_doc is None:
            results.append(CaseResult(case, not answer.abstained, top, False, answer.abstained))
        else:
            hit = any(r.passage.doc_id == case.expected_doc for r in answer.sources)
            ok = (not answer.abstained) and top == case.expected_doc
            results.append(CaseResult(case, not answer.abstained, top, hit, ok))
    return Scorecard(results)
