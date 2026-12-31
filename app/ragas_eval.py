"""Index, generate and score the extended policy with RAGAS 0.3.8."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import pymupdf
from langchain_chroma import Chroma

from app.chunker import chunk_text
from app.embeddings import DB_PATH, get_embeddings
from app.rag import generate_answer
from app.llm import get_judge_llm, get_judge_model_name

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "evaluation_results" / "ragas_extended"
COLLECTION = "supply_chain_extended"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def store():
    return Chroma(collection_name=COLLECTION, persist_directory=str(DB_PATH),
                  embedding_function=get_embeddings())


def index():
    pdf = DATA / "policy_extended.pdf"
    texts, metadata, ids = [], [], []
    with pymupdf.open(pdf) as doc:
        for page_number, page in enumerate(doc, 1):
            for i, text in enumerate(chunk_text(page.get_text(), chunk_size=600, overlap=80), 1):
                texts.append(text)
                metadata.append({"source": pdf.name, "page": page_number, "chunk": i})
                ids.append(hashlib.sha256(f"{pdf.name}:{page_number}:{i}:{text}".encode()).hexdigest())
    if not texts:
        raise SystemExit("No text extracted from policy.")
    db = store()
    previous = set(db.get(where={"source": pdf.name})["ids"])
    db.add_texts(texts, metadatas=metadata, ids=ids)
    stale = list(previous - set(ids))
    if stale:
        db.delete(ids=stale)
    print(f"Indexed {len(texts)} chunks in {COLLECTION}.")


def generate(k, limit):
    db = store()
    if not db.get(limit=1)["ids"]:
        raise SystemExit("Extended index is empty. Run the index command first.")
    cases = json.loads((DATA / "ragas_questions.json").read_text(encoding="utf-8"))
    if limit:
        cases = cases[:limit]
    rows = []
    for case in cases:
        row = dict(case)
        start = time.perf_counter()
        try:
            docs = db.similarity_search(case["question"], k=k)
            row["retrieved_contexts"] = [d.page_content for d in docs]
            row["metadata"] = [d.metadata for d in docs]
            row["response"] = generate_answer(case["question"], docs)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["latency_seconds"] = round(time.perf_counter() - start, 3)
        rows.append(row)
        save(OUT / "samples.json", rows)
        print(f"Generated {len(rows)}/{len(cases)} {case['id']}", flush=True)
    print(f"Saved {OUT / 'samples.json'}")


def score(limit):
    from ragas import SingleTurnSample
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall
    from ragas.run_config import RunConfig

    import re
    judge_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", get_judge_model_name())
    score_out = OUT / ("judge_" + judge_name)
    rows = json.loads((OUT / "samples.json").read_text(encoding="utf-8"))
    judge = LangchainLLMWrapper(get_judge_llm(), run_config=RunConfig(timeout=180, max_retries=3, max_workers=1))
    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "context_precision": LLMContextPrecisionWithReference(llm=judge),
        "context_recall": LLMContextRecall(llm=judge),
    }
    output = []
    for row in rows[:limit] if limit else rows:
        result = {"id": row["id"], "question": row["question"], "latency_seconds": row["latency_seconds"]}
        if "error" in row or "response" not in row:
            result["error"] = row.get("error", "No generated response")
        else:
            sample = SingleTurnSample(user_input=row["question"], response=row["response"],
                                      reference=row["reference"], retrieved_contexts=row["retrieved_contexts"])
            for name, metric in metrics.items():
                if row["page"] is None and name in ("context_precision", "context_recall"):
                    result[name] = None  # No relevant reference evidence exists.
                    continue
                try:
                    value = float(metric.single_turn_score(sample))
                    result[name] = value if math.isfinite(value) else None
                except Exception as exc:
                    result[name] = None
                    result[name + "_error"] = f"{type(exc).__name__}: {exc}"
        output.append(result)
        save(score_out / "scores.json", output)
        print(f"Scored {len(output)}: {result['id']}", flush=True)
    summary = {}
    for name in metrics:
        values = [r[name] for r in output if isinstance(r.get(name), (float, int))]
        summary[name] = {"mean": round(sum(values) / len(values), 4) if values else None,
                         "scored": len(values), "missing": len(output) - len(values)}
    save(score_out / "summary.json", summary)
    fields = sorted({key for row in output for key in row})
    with (score_out / "scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    print(json.dumps(summary, indent=2))
    print(f"Reports saved in {score_out}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("index")
    gen = sub.add_parser("generate")
    gen.add_argument("--k", type=int, default=3)
    gen.add_argument("--limit", type=int)
    scoring = sub.add_parser("score")
    scoring.add_argument("--limit", type=int)
    args = parser.parse_args()
    if getattr(args, "limit", None) is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.command == "index":
        index()
    elif args.command == "generate":
        if args.k < 1:
            parser.error("--k must be positive")
        generate(args.k, args.limit)
    else:
        score(args.limit)


if __name__ == "__main__":
    main()
