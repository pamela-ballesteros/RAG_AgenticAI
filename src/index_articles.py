import json
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from utils import chunk_text

IN_FILE = "data/cleaned_jsonl/articles.jsonl"
PERSIST_DIR = "index/chroma"

def main():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    col = client.get_or_create_collection("medline")

    ids, docs, metas = [], [], []
    with open(IN_FILE, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            chunks = chunk_text(rec["text"])
            for j, ch in enumerate(chunks):
                ids.append(f"{rec['id']}::chunk{j}")
                docs.append(ch)
                metas.append({"title": rec["title"], "url": rec["url"], "chunk": j})

    batch = 128
    for i in tqdm(range(0, len(docs), batch), desc="Indexing chunks"):
        sub_docs = docs[i:i+batch]
        embs = model.encode(sub_docs, show_progress_bar=False).tolist()
        col.upsert(
            ids=ids[i:i+batch],
            documents=sub_docs,
            metadatas=metas[i:i+batch],
            embeddings=embs
        )

    print("Vector index built at:", PERSIST_DIR)

if __name__ == "__main__":
    main()
