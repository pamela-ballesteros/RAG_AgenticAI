# AI Medline Assistant (RAG on MedlinePlus)

Evidence-grounded medical Q&A built on MedlinePlus encyclopedia content. The system scrapes, cleans, indexes, and retrieves relevant excerpts, then answers questions with citations and structured sections. Two modes are supported:

- Vanilla RAG: single-turn question answering.
- Agentic RAG: follow-up questions using conversational context.

## Highlights

- End-to-end pipeline from raw MedlinePlus pages to a local vector index.
- Transparent evidence excerpts included in responses.
- Streamlit UI with a clean, professional layout and quick prompts.
- Follow-up mode that rewrites questions using prior conversation.

## Architecture (high level)

1. Scrape MedlinePlus encyclopedia pages (`src/scrape_medline.py`).
2. Clean and normalize into JSONL (`src/build_index.py`).
3. Chunk and embed text into Chroma (`src/index_articles.py`).
4. Retrieve and answer with OpenAI (`src/rag_vanilla.py`, `src/rag_agentic.py`).
5. UI for interaction (`app.py`).

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create `.env` with your keys:

```text
OPENAI_API_KEY=your_key_here
HF_TOKEN=optional_huggingface_token
```

### Build the index (first time)

```powershell
python src\scrape_medline.py --letters ABC --limit 50
python src\build_index.py
python src\index_articles.py
```

Remove `--limit` and expand `--letters` once the pipeline works.

### Run the UI

```powershell
streamlit run app.py
```

If PowerShell script execution is blocked, you can still run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Run the CLI (agentic follow-up)

```powershell
python src\rag_agentic.py
```

## Notes

- Data and vector indexes are not committed. Build them locally with the steps above.
- The Hugging Face warning about unauthenticated requests is expected if you do not set `HF_TOKEN`.
- The `UNEXPECTED` keys warning from `sentence-transformers` can be ignored for this model.

## Repo Structure

- `app.py` Streamlit UI
- `src/rag_vanilla.py` Vanilla RAG pipeline
- `src/rag_agentic.py` Agentic RAG pipeline with follow-ups
- `src/scrape_medline.py` Scraper
- `src/build_index.py` Cleaner
- `src/index_articles.py` Vector index builder
- `data/` Local data (ignored by git)
- `index/` Local vector index (ignored by git)

## Limitations

- Responses are limited to the indexed MedlinePlus content and may be incomplete.
- The system does not provide medical diagnosis. Consult a clinician for personal decisions.
