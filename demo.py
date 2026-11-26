"""Run the pipeline end to end on a small support-desk corpus.

    python demo.py

Prints the scorecard first, then answers a few questions with their evidence
trail, then shows what an abstention looks like.
"""

from eval_suite import Case, evaluate
from rag_engine import GroundedAnswerer, Index, citation_block

CORPUS = [
    (
        "returns-policy",
        (
            "Customers may return unopened items within thirty days of delivery. "
            "Opened items are accepted only if faulty. Refunds go to the original payment "
            "method and take five to ten working days to appear."
        ),
    ),
    (
        "delivery-policy",
        (
            "Standard delivery takes three to five working days. Express delivery is next day. "
            "Cash on delivery is available for orders under fifty thousand."
        ),
    ),
    (
        "warranty-policy",
        (
            "Solar panels carry a ten year product warranty. Inverters carry five years. "
            "Warranty claims require the original invoice."
        ),
    ),
    (
        "refund-escalation",
        (
            "If a refund has not arrived after ten working days, the support desk opens a "
            "payment trace with finance. The trace is reviewed every two working days."
        ),
    ),
]

CASES = [
    Case("how many days to return unopened items", "returns-policy"),
    Case("express delivery next day", "delivery-policy"),
    Case("inverter warranty length", "warranty-policy"),
    Case("refund not arrived payment trace", "refund-escalation"),
    Case("who is the chief executive officer", None, "not in the corpus"),
]


def stub_model(question, passages):
    """Placeholder for the LLM call. The retrieval and citation logic is what is under test."""
    joined = " ".join(p.text for p in passages)
    return f"Grounded on {len(passages)} passage(s) totalling {len(joined.split())} words."


def main():
    index = Index(chunk_size=40, overlap=10)
    index.add_many(CORPUS)

    card = evaluate(index, CASES)
    print("== scorecard ==")
    print(card.report())
    print()

    answerer = GroundedAnswerer(index, stub_model)
    print("== answers with evidence ==")
    for question in ("how many days to return unopened items", "who is the chief executive officer"):
        answer = answerer.ask(question)
        print(f"\nQ: {question}")
        print(f"A: {answer.text}")
        print(citation_block(answer))


if __name__ == "__main__":
    main()
