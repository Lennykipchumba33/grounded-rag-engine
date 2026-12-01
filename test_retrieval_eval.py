"""Tests for the hand-labelled retrieval evaluation.

These pin the *measurement*, not the retriever: a metric that silently returns
1.00 is worse than no metric. Each test constructs a case where the right answer
is known by hand, so a change in scoring shows up here rather than in a README.
"""

from __future__ import annotations

import json

import pytest

from rag_engine import Index
from retrieval_eval import (
    LabelledQuery,
    QueryScore,
    RetrievalReport,
    evaluate_labelled,
    load_labelled,
    main,
    score_query,
)

CORPUS = [
    ("alpha", "The inverter carries a five year warranty from the installation date."),
    ("beta", "A refund takes five to ten working days to reach the original payment method."),
    ("gamma", "Express delivery is completed on the next working day after pickup."),
]


def _index(corpus=CORPUS) -> Index:
    index = Index(chunk_size=40, overlap=10)
    index.add_many(corpus)
    return index


# --- the labelled file itself ------------------------------------------------


def test_the_committed_label_file_loads_and_is_consistent():
    corpus, queries = load_labelled()
    assert len(corpus) >= 8
    assert len(queries) >= 20
    assert any(q.unanswerable for q in queries)
    assert any(len(q.relevant) > 1 for q in queries)
    assert len({q.query_id for q in queries}) == len(queries)


def test_a_label_pointing_at_a_document_that_does_not_exist_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({
        "corpus": [{"id": "a", "text": "text"}],
        "queries": [{"id": "q", "question": "?", "relevant": ["missing"]}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown documents"):
        load_labelled(path)


def test_an_answerable_query_with_no_labels_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({
        "corpus": [{"id": "a", "text": "text"}],
        "queries": [{"id": "q", "question": "?"}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="needs at least one relevant document"):
        load_labelled(path)


def test_an_unanswerable_query_with_labels_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({
        "corpus": [{"id": "a", "text": "text"}],
        "queries": [{"id": "q", "question": "?", "relevant": ["a"], "unanswerable": True}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot have relevant documents"):
        load_labelled(path)


# --- ranking metrics ---------------------------------------------------------


def test_the_right_document_ranks_first_and_mrr_is_one():
    q = LabelledQuery("q", "how long is the inverter warranty", ("alpha",))
    score = score_query(_index(), q)
    assert score.doc_rank == 1
    assert score.chunk_rank == 1
    assert score.reciprocal_rank == 1.0


def test_a_document_found_at_rank_two_is_not_scored_as_a_hit_at_one():
    # 'inverter' appears in alpha and 'refund' in beta: one hit each, and alpha
    # wins on length normalisation, so the labelled document lands at rank 2.
    q = LabelledQuery("q", "refund warranty inverter", ("beta",))
    score = score_query(_index(), q)
    assert score.doc_rank == 2
    assert score.reciprocal_rank == pytest.approx(0.5)


def test_a_question_with_no_overlap_is_not_retrieved_and_scores_zero():
    q = LabelledQuery("q", "zzz qqq", ("alpha",))
    score = score_query(_index(), q)
    assert score.doc_rank is None
    assert score.reciprocal_rank == 0.0
    assert score.best_score == 0.0


def test_documents_are_counted_once_however_many_chunks_match():
    long_doc = " ".join(["refund"] * 120)
    index = _index([("long", long_doc), ("other", "nothing relevant here at all")])
    q = LabelledQuery("q", "refund", ("other",))
    score = score_query(index, q)
    # 'other' has no overlap, so it is absent rather than ranked second.
    assert score.doc_rank is None
    assert score.returned == ["long"]


def test_recall_at_k_is_monotone_and_mrr_sits_between_zero_and_one():
    corpus, queries = load_labelled()
    report = evaluate_labelled(corpus, queries)
    assert 0.0 <= report.recall_at(1) <= report.recall_at(3) <= report.recall_at(5) <= 1.0
    assert 0.0 <= report.mrr <= 1.0


def test_missed_lists_exactly_the_queries_with_no_relevant_document_retrieved():
    corpus, queries = load_labelled()
    report = evaluate_labelled(corpus, queries)
    missed_ids = {s.query_id for s in report.missed()}
    assert missed_ids == {s.query_id for s in report.answerable if s.doc_rank is None}


# --- the floor sweep ---------------------------------------------------------


def _score(query_id, unanswerable, best):
    return QueryScore(query_id, unanswerable, best, None, None, [])


def test_precision_is_one_when_only_answerable_questions_clear_the_floor():
    report = RetrievalReport([
        _score("a1", False, 0.9),
        _score("a2", False, 0.9),
        _score("u1", True, 0.1),
    ])
    row = report.sweep((0.5,))[0]
    assert row["answer_rate"] == 1.0
    assert row["wrong_answers"] == 0.0
    assert row["precision"] == 1.0


def test_precision_falls_when_an_unanswerable_question_clears_the_floor():
    report = RetrievalReport([
        _score("a1", False, 0.9),
        _score("u1", True, 0.8),
    ])
    row = report.sweep((0.5,))[0]
    assert row["wrong_answers"] == 1.0
    assert row["precision"] == pytest.approx(0.5)


def test_a_floor_that_answers_nothing_has_zero_precision_not_one():
    # The failure mode that makes precision alone a misleading metric.
    report = RetrievalReport([_score("a1", False, 0.2), _score("u1", True, 0.1)])
    row = report.sweep((0.9,))[0]
    assert row["answer_rate"] == 0.0
    assert row["precision"] == 0.0


def test_the_sweep_never_lets_answer_rate_rise_as_the_floor_rises():
    corpus, queries = load_labelled()
    rows = evaluate_labelled(corpus, queries).sweep((0.2, 0.3, 0.35, 0.5, 0.9))
    rates = [row["answer_rate"] for row in rows]
    assert rates == sorted(rates, reverse=True)


# --- the CI gate -------------------------------------------------------------


def test_the_gate_fails_when_recall_is_below_the_requested_floor(capsys):
    assert main(["--min-recall", "1.01"]) == 1
    assert "below" in capsys.readouterr().out


def test_the_gate_passes_at_the_measured_values(capsys):
    corpus, queries = load_labelled()
    report = evaluate_labelled(corpus, queries)
    code = main(["--min-recall", f"{report.recall_at(3):.2f}", "--min-mrr", f"{report.mrr:.2f}"])
    assert code == 0
    capsys.readouterr()


def test_json_output_round_trips(tmp_path):
    out = tmp_path / "report.json"
    assert main(["--json", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["answerable"] + data["unanswerable"] == data["queries"]
    assert len(data["per_query"]) == data["queries"]
