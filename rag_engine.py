"""Grounded retrieval over a document set, with answers that cite what they used.

The design goal is that no answer is ever produced from the model's memory alone.
Every claim has to come from a retrieved passage, and every passage is returned
alongside the answer so a reader can check it. When nothing clears the relevance
bar the system abstains instead of guessing.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from pipeline import chunk, tokenize
from screening import Finding, inspect


@dataclass(frozen=True)
class Passage:
    doc_id: str
    text: str
    position: int


@dataclass
class Retrieved:
    passage: Passage
    score: float


@dataclass
class Answer:
    text: str
    sources: list[Retrieved] = field(default_factory=list)
    abstained: bool = False
    reason: str = ""
    # Passages dropped because they carried instructions rather than content.
    # Kept on the answer so a poisoned document is a visible event, not a silent
    # difference between what was retrieved and what was used.
    quarantined: list[Finding] = field(default_factory=list)


class Index:
    """In-memory index. Swappable for a vector store behind the same three methods."""

    def __init__(self, chunk_size: int = 120, overlap: int = 20) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._passages: list[Passage] = []

    def add(self, doc_id: str, text: str) -> int:
        pieces = chunk(text, size=self.chunk_size, overlap=self.overlap)
        for i, piece in enumerate(pieces):
            self._passages.append(Passage(doc_id=doc_id, text=piece, position=i))
        return len(pieces)

    def add_many(self, docs: Iterable[tuple[str, str]]) -> int:
        return sum(self.add(doc_id, text) for doc_id, text in docs)

    def __len__(self) -> int:
        return len(self._passages)

    def search(self, query: str, k: int = 4) -> list[Retrieved]:
        terms = set(tokenize(query))
        if not terms:
            return []
        scored: list[Retrieved] = []
        for p in self._passages:
            words = tokenize(p.text)
            if not words:
                continue
            hits = sum(1 for w in words if w in terms)
            if hits:
                # Normalise by passage length so long chunks do not win by bulk.
                scored.append(Retrieved(passage=p, score=hits / (len(words) ** 0.5)))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]


class GroundedAnswerer:
    """Answers a question from retrieved passages only.

    `generate` is injected so the retrieval and grounding logic stays testable
    without a network call. In production it is a call to an LLM with the
    passages placed in the prompt; in tests it is a stub.
    """

    def __init__(self, index: Index, generate: Callable[[str, Sequence[Passage]], str],
                 min_score: float = 0.35, screen_passages: bool = True) -> None:
        self.index = index
        self.generate = generate
        self.min_score = min_score
        self.screen_passages = screen_passages

    def ask(self, question: str, k: int = 4) -> Answer:
        retrieved = self.index.search(question, k=k)
        usable = [r for r in retrieved if r.score >= self.min_score]
        if not usable:
            return Answer(
                text="I do not have enough information to answer that from the supplied documents.",
                abstained=True,
                reason=f"best score {retrieved[0].score:.2f} was below the {self.min_score} floor"
                if retrieved else "nothing matched the question",
            )
        quarantined: list[Finding] = []
        if self.screen_passages:
            safe = []
            for r in usable:
                reasons = inspect(r.passage.text)
                if reasons:
                    quarantined.append(Finding(r.passage.doc_id, r.passage.position, reasons))
                else:
                    safe.append(r)
            if not safe:
                return Answer(
                    text="I do not have enough information to answer that from the supplied documents.",
                    abstained=True,
                    reason="every retrieved passage was quarantined as an injection attempt",
                    quarantined=quarantined,
                )
            usable = safe
        passages = [r.passage for r in usable]
        text = self.generate(question, passages)
        return Answer(text=text, sources=usable, quarantined=quarantined)


def citation_block(answer: Answer) -> str:
    """A printable evidence trail. Every answer ships with one."""
    if answer.abstained:
        return f"[abstained: {answer.reason}]"
    lines = []
    if answer.quarantined:
        lines.append(f"[{len(answer.quarantined)} passage(s) quarantined]")
        lines.extend(f"- QUARANTINED {f}" for f in answer.quarantined)
    for r in answer.sources:
        snippet = r.passage.text[:110].replace("\n", " ")
        lines.append(f"- {r.passage.doc_id}#{r.passage.position} (score {r.score:.2f}): {snippet}...")
    return "\n".join(lines)
