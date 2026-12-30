# Supply Chain Policy Q&A Copilot

A backend-only RAG project for answering procurement policy questions. It extracts PDF text, chunks it, embeds passages with Hugging Face, retrieves from Chroma, and generates cited answers through Groq.

## Local setup

Use Python 3.11 or newer. Install the dependencies and set `GROQ_API_KEY` in a local `.env` file. Never commit the key.

```powershell
python -m pip install -r requirements.txt
python -m app.ingest
python -m app.pipeline "Who approves purchases above USD 50,000?"
python -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs for the API documentation. The local index is generated during ingestion and is excluded from Git.

## Extended evaluation

The fictional 10-page policy and 45 reference questions are in `data/`. See [RAGAS_GUIDE.md](RAGAS_GUIDE.md) for indexing, generation and scoring commands.

RAGAS scores are LLM judgments and may vary. Groq usage limits can interrupt scoring. The evaluation runner saves generated samples and reports locally.

## Security

Keep API keys in environment variables or an ignored `.env`. Generated databases and evaluation reports are excluded from Git. Groq receives questions and retrieved policy excerpts.
