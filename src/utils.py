import re

def clean_whitespace(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def chunk_text(text: str, chunk_words=420, overlap_words=80):
    words = text.split()
    chunks = []
    i = 0
    step = max(1, chunk_words - overlap_words)
    while i < len(words):
        chunk = " ".join(words[i:i+chunk_words])
        chunks.append(chunk)
        i += step
    return chunks
