import re

STOPWORDS = {"the","a","an","and","or","is","are","was","were","to","of","in","on","for","with","my"}

def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()

def tokenize(text):
    words = re.findall(r"[a-z0-9']+", clean(text).lower())
    return [w for w in words if w not in STOPWORDS]

def chunk(text, size=120, overlap=20):
    words = clean(text).split()
    if not words:
        return []
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]
