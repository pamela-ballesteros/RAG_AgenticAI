import os, json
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

def retrieve(query: str, k=3):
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

def retrieve_multi(question: str, queries, k=3):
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

def rewrite_question(question: str, history):
    prompt = f"""
Rewrite the user's latest question into a standalone question using the
conversation history. Keep it concise and medically precise.
Return JSON only:
{{
  "standalone": "..."
}}
HISTORY:
{history}

LATEST QUESTION:
{question}
""".strip()

    r = llm.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        response_format={"type": "json_object"}
    )
    return json.loads(r.choices[0].message.content).get("standalone", question).strip()

def plan_queries(question: str):
    prompt = f"""
You are planning retrieval queries for MedlinePlus encyclopedia content.
Return JSON only:
{{
  \"queries\": [\"query1\", \"query2\"],
  \"k\": 1-4
}}
If the question asks about causes or risk factors, include at least one query
explicitly containing \"causes\" or \"risk factors\".
Question: {question}
""".strip()

    r = llm.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        response_format={"type": "json_object"}
    )
    return json.loads(r.choices[0].message.content)

def judge(question: str, contexts):
    evidence = "\n\n".join([f"{c['title']} | {c['url']}\n{c['text'][:900]}" for c in contexts])
    ql = question.lower()
    needs_causes_flag = any(k in ql for k in ["cause", "causes", "risk", "risks", "why"])
    prompt = f"""
Decide if evidence is sufficient.
Return JSON only:
{{
  \"sufficient\": true/false,
  \"refine\": \"better query or empty\"
}}
QUESTION: {question}
NEEDS_CAUSES: {str(needs_causes_flag).lower()}
If NEEDS_CAUSES is true, only mark sufficient if evidence explicitly states causes
or risk factors (e.g., "causes", "risk factors", "due to", "caused by", "results from",
"linked to", "increases the risk").

EVIDENCE:
{evidence}
""".strip()

    r = llm.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        response_format={"type": "json_object"}
    )
    return json.loads(r.choices[0].message.content)

def final_answer(question: str, contexts):
    # token-saving: cap total contexts
    contexts = contexts[:6]

    evidence = "\n\n---\n\n".join(
        [f"TITLE: {c['title']}\nURL: {c['url']}\nEXCERPT:\n{c['text'][:1200]}" for c in contexts]
    )

    prompt = f"""
Answer using ONLY the evidence.
If evidence is insufficient, say so.
If evidence includes causes or risk factors, list them explicitly.
Include a brief "Mechanism/Why it matters" section grounded in the evidence.
Include a brief "General guidance" section (non-diagnostic) grounded in the evidence.
Include a brief "When to consult a clinician" section (non-diagnostic) grounded in the evidence.
No diagnosis; advise consulting a clinician for personal decisions.

QUESTION:
{question}

EVIDENCE:
{evidence}

Return with section labels and '----' separators, e.g.:
Answer ----
Mechanism/Why it matters ----
General guidance ----
When to consult a clinician ----
Evidence bullets ----
""".strip()

    r = llm.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    return r.choices[0].message.content

def answer(question: str, history=None):
    if history:
        question = rewrite_question(question, history)

    plan = plan_queries(question)
    k = int(plan.get("k", 3))
    contexts = []

    plan_queries_list = plan.get("queries", [])[:2]
    extra_queries = build_queries(question)
    combined_queries = plan_queries_list + extra_queries

    for q in combined_queries[:6]:
        contexts.extend(retrieve(q, k=max(k, 5)))

    # de-dup by (title,url)
    seen = set()
    dedup = []
    for c in contexts:
        key = (c["title"], c["url"])
        if key not in seen:
            seen.add(key)
            dedup.append(c)
    dedup.sort(key=lambda c: score_context(question, c), reverse=True)
    contexts = dedup

    verdict = judge(question, contexts)
    if not verdict.get("sufficient", False):
        refine = verdict.get("refine")
        if not refine:
            refine = f"{question} causes risk factors MedlinePlus"
        contexts.extend(retrieve(refine, k=5))
        # re-rerank after refinement
        seen = set()
        dedup = []
        for c in contexts:
            key = (c["title"], c["url"])
            if key not in seen:
                seen.add(key)
                dedup.append(c)
        dedup.sort(key=lambda c: score_context(question, c), reverse=True)
        contexts = dedup

    return final_answer(question, contexts)

def history_to_text(history):
    return "\n".join([f"User: {h['user']}\nAssistant: {h['assistant']}" for h in history])


if __name__ == "__main__":
    history = []
    while True:
        q = input("\nAsk a health question (or 'quit'): ").strip()
        if q.lower() == "quit":
            break
        result = answer(q, history=history_to_text(history) if history else None)
        print(result)
        history.append({"user": q, "assistant": result})
