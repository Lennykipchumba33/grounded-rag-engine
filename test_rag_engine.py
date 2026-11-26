
from rag_engine import Answer, GroundedAnswerer, Index, citation_block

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
]


def build_index(size=40, overlap=10):
    index = Index(chunk_size=size, overlap=overlap)
    index.add_many(DOCS)
    return index


def make_answerer(min_score=0.2, size=40):
    index = build_index(size=size)
    seen = {}

    def fake_llm(question, passages):
        seen["passages"] = list(passages)
        return "Answer drawn from " + str(len(passages)) + " passage(s)."

    return GroundedAnswerer(index, fake_llm, min_score=min_score), seen


def test_index_chunks_documents():
    assert len(build_index(size=6, overlap=2)) > 2


def test_search_ranks_the_relevant_document_first():
    index = build_index()
    hits = index.search("unopened items thirty days", k=2)
    assert hits, "expected at least one hit"
    assert hits[0].passage.doc_id == "returns-policy"


def test_search_scores_are_ordered():
    hits = build_index().search("delivery working days cash", k=4)
    assert hits
    assert [r.score for r in hits] == sorted((r.score for r in hits), reverse=True)


def test_answer_carries_its_sources():
    answerer, _ = make_answerer()
    answer = answerer.ask("can I return an unopened item")
    assert isinstance(answer, Answer)
    assert not answer.abstained
    assert answer.sources, "a non-abstained answer must cite at least one passage"


def test_generate_receives_only_passages_above_the_floor():
    answerer, seen = make_answerer(min_score=0.5)
    answerer.ask("cash on delivery under fifty thousand")
    assert seen["passages"]
    # The returns document shares no distinctive terms, so anything passed to
    # the model must have cleared the relevance floor on its own merit.
    assert all(p.doc_id == "delivery-policy" for p in seen["passages"])


def test_abstains_when_nothing_clears_the_bar():
    answerer, seen = make_answerer(min_score=0.99)
    answer = answerer.ask("unopened items")
    assert answer.abstained
    assert answer.sources == []
    assert "passages" not in seen, "the model must not be called when retrieval fails"


def test_abstains_on_empty_question():
    answerer, _ = make_answerer()
    assert answerer.ask("").abstained


def test_citation_block_lists_every_source():
    answerer, _ = make_answerer()
    answer = answerer.ask("unopened items within thirty days")
    block = citation_block(answer)
    for r in answer.sources:
        assert f"{r.passage.doc_id}#{r.passage.position}" in block


def test_citation_block_marks_abstention():
    answerer, _ = make_answerer(min_score=0.99)
    assert citation_block(answerer.ask("unopened items")).startswith("[abstained:")


def test_unknown_terms_return_no_hits():
    assert build_index().search("zzzz qqqq") == []
