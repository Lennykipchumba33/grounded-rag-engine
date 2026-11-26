from pipeline import chunk, clean, tokenize


def test_tokenize_lowercases():
    assert tokenize("Payment Failed") == ["payment", "failed"]

def test_tokenize_strips_punctuation():
    assert tokenize("Where is my order?!!") == ["where", "order"]

def test_tokenize_drops_stopwords():
    assert "the" not in tokenize("the parcel and the rider")

def test_clean_collapses_whitespace():
    assert clean("  hello \n\n world  ") == "hello world"

def test_chunk_respects_size():
    text = " ".join(f"word{i}" for i in range(120))
    chunks = chunk(text, size=30, overlap=5)
    assert all(len(c.split()) <= 30 for c in chunks)

def test_chunk_overlap_repeats_context():
    text = " ".join(f"w{i}" for i in range(40))
    chunks = chunk(text, size=10, overlap=3)
    first_tail = chunks[0].split()[-3:]
    second_head = chunks[1].split()[:3]
    assert first_tail == second_head

def test_chunk_covers_everything():
    text = " ".join(f"t{i}" for i in range(37))
    joined = " ".join(chunk(text, size=10, overlap=0))
    assert joined.split() == text.split()
