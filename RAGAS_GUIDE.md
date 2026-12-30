# Extended policy evaluation

RAGAS uses an LLM judge to estimate faithfulness, context precision and context recall. The judge can make mistakes. Review individual scores and answers.

From the project root in the existing environment:

    python -m pip install --dry-run -r requirements-ragas.txt
    python -m pip install -r requirements-ragas.txt
    python -m app.ragas_eval index
    python -m app.ragas_eval generate --limit 3
    python -m app.ragas_eval score --limit 3

The dry run helps review dependency changes in the shared environment. Existing dependency conflicts may remain. The full run uses:

    python -m app.ragas_eval generate
    python -m app.ragas_eval score

Generation overwrites samples.json. Scoring overwrites scores and summary files. Save a copy of previous reports before comparing runs. Outputs are in evaluation_results/ragas_extended/. The original policy index is unchanged; the extended policy uses a separate Chroma collection.

Generation and scoring send policy excerpts and questions to Groq. Scoring may make multiple API calls per metric per question. Check your Groq limits and costs. Five unanswerable questions omit context precision and recall because no reference evidence exists. Missing or failed scores are recorded as null, with errors where available.
