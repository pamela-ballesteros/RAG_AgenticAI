import os
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI

load_dotenv(override=True)
llm = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

PERSIST_DIR = "index/chroma"
MODEL = "gpt-4o-mini"
st = SentenceTransformer("all-MiniLM-L6-v2")

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "be", "being", "been", "by", "as", "at",
    "from", "that", "this", "these", "those", "it", "its", "into", "over",
    "about", "what", "which", "who", "whom", "why", "how", "do", "does",
    "did", "can", "could", "should", "would", "may", "might", "your",
}

CAUSE_KEYWORDS = [
    "cause", "causes", "risk factor", "risk factors", "due to", "caused by",
    "results from", "linked to", "increases the risk", "risk of",
]

def tokenize(text: str):
    return [t for t in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split()
            if t and t not in STOPWORDS and len(t) > 2]

def needs_causes(question: str):
    ql = question.lower()
    return any(k in ql for k in ["cause", "causes", "risk", "risks", "why"])

def score_context(question: str, context):
    q_tokens = set(tokenize(question))
    text = f"{context['title']} {context['text']}".lower()
    c_tokens = set(tokenize(text))
    overlap = len(q_tokens & c_tokens)

    keyword_boost = 0
    if needs_causes(question):
        for kw in CAUSE_KEYWORDS:
            if kw in text:
                keyword_boost += 2
    return overlap + keyword_boost

def retrieve(query: str, k=4):
    q_emb = st.encode([query]).tolist()[0]
    db = chromadb.PersistentClient(path=PERSIST_DIR)
    col = db.get_collection("medline")
    res = col.query(query_embeddings=[q_emb], n_results=k)

    ctx = []
    for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
        ctx.append({"text": doc, "title": meta["title"], "url": meta["url"]})
    return ctx

def build_queries(question: str):
    q = question.strip()
    ql = q.lower()
    queries = [q]

    if "cause" not in ql:
        queries.append(f"{q} causes")
        queries.append(f"causes of {q}")
    if "risk factor" not in ql and "risk factors" not in ql:
        queries.append(f"{q} risk factors")
        queries.append(f"risk factors for {q}")
    if "etiology" not in ql:
        queries.append(f"{q} etiology")
    if "prevention" not in ql:
        queries.append(f"{q} prevention")

    if "cardiovascular" in ql or "heart disease" in ql:
        queries.extend([
            "cardiovascular disease causes",
            "cardiovascular disease risk factors",
            "heart disease causes",
            "heart disease risk factors",
            "heart disease prevention",
        ])

    seen = set()
    out = []
    for item in queries:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out

def retrieve_multi(question: str, queries, k=4):
    contexts = []
    for q in queries:
        contexts.extend(retrieve(q, k=k))

    seen = set()
    dedup = []
    for c in contexts:
        key = (c["title"], c["url"])
        if key not in seen:
            seen.add(key)
            dedup.append(c)
    # rerank by keyword/overlap
    dedup.sort(key=lambda c: score_context(question, c), reverse=True)
    return dedup

def answer(question: str):
    queries = build_queries(question)
    contexts = retrieve_multi(question, queries, k=6)
    if not contexts:
        contexts = retrieve_multi(question, [question + " MedlinePlus"], k=6)

    # token-saving: clip each chunk
    evidence = "\n\n---\n\n".join(
        [f"TITLE: {c['title']}\nURL: {c['url']}\nEXCERPT:\n{c['text'][:1200]}" for c in contexts]
    )

    prompt = f"""
You are a helpful assistant. Answer using ONLY the evidence.
If evidence is insufficient, say what is missing.
If evidence includes causes or risk factors, list them explicitly.
Include a brief "Mechanism/Why it matters" section grounded in the evidence.
Include a brief "General guidance" section (non-diagnostic) grounded in the evidence.
Do not provide medical diagnosis; advise consulting a clinician for personal decisions.

QUESTION:
{question}

EVIDENCE:
{evidence}

Return:
1) Answer
2) Why it matters
3) General guidance
4) Evidence bullets with URL citations
""".strip()

    r = llm.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    return r.choices[0].message.content

if __name__ == "__main__":
    while True:
        q = input("\nAsk a health question (or 'quit'): ").strip()
        if q.lower() == "quit":
            break
        print(answer(q))
