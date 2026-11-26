from eval_suite import Case, evaluate
from rag_engine import Index

DOCS = [
    (
        "returns-policy",
        (
            "Customers may return unopened items within thirty days of delivery. "
            "Opened items are accepted only if faulty. Refunds go to the original payment method."
        ),
    ),
    (
        "delivery-policy",
        (
            "Standard delivery takes three to five working days. "
            "Cash on delivery is available for orders under fifty thousand."
        ),
    ),
    (
        "warranty-policy",
        "Solar panels carry a ten year product warranty. Inverters carry five years.",
    ),
]


def build():
    index = Index(chunk_size=40, overlap=10)
    index.add_many(DOCS)
    return index


CASES = [
    Case("unopened items thirty days", "returns-policy"),
    Case("cash on delivery fifty thousand", "delivery-policy"),
    Case("solar panel warranty years", "warranty-policy"),
    Case("who won the football league", None, "nothing in the corpus covers this"),
]


def test_scorecard_shape():
    card = evaluate(build(), CASES)
    assert len(card.results) == 4
    assert len(card.answerable) == 3
    assert len(card.unanswerable) == 1


def test_recall_and_top1_on_clear_cases():
    card = evaluate(build(), CASES)
    assert card.recall >= 0.99
    assert card.top1 >= 0.99


def test_unanswerable_question_is_declined():
    card = evaluate(build(), CASES)
    assert card.abstention == 1.0


def test_rates_are_bounded():
    card = evaluate(build(), CASES)
    for value in (card.recall, card.top1, card.abstention, card.accuracy):
        assert 0.0 <= value <= 1.0


def test_report_mentions_every_metric():
    text = evaluate(build(), CASES).report()
    for key in ("recall", "top1", "abstention", "overall"):
        assert key in text


def test_high_floor_forces_abstention_and_shows_in_scores():
    card = evaluate(build(), CASES, min_score=99.0)
    assert card.abstention == 1.0
    assert card.top1 == 0.0
    assert card.failures()


def test_empty_case_list_does_not_divide_by_zero():
    card = evaluate(build(), [])
    assert card.recall == 0.0 and card.abstention == 0.0
