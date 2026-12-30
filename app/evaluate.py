"""Evaluate the local policy RAG system. Run from the project root with python -m app.evaluate."""
import argparse
import csv
import json
import math
import re
import statistics
import time
from pathlib import Path

from app.embeddings import load_vector_store
from app.rag import generate_answer

# Each entry contains a question, a short evidence anchor, and required answer patterns.
# Anchors label relevant indexed chunks. Empty anchors denote unanswerable questions.
CASES = [
    ("Who owns the procurement policy?", "Procurement owns the policy", [r"procurement"]),
    ("How quickly must suppliers report a likely delay?", "within 2 business days", [r"\b(2|two)\b", r"business days"]),
    ("What happens when a delivery delay exceeds 10 days?", "request a written recovery plan", [r"recovery plan", r"alternative suppliers|approved alternatives"]),
    ("Who approves partial deliveries?", "Partial deliveries require written approval", [r"inventory planner", r"writ(?:ten|ing)", r"before dispatch"]),
    ("What must be recorded for partial deliveries?", "record the approved quantity", [r"quantity", r"revised delivery date"]),
    ("What are standard payment terms?", "Standard payment terms are net 30", [r"\b30\b", r"invoice", r"acceptance|goods accepted"]),
    ("Who approves payment-term exceptions?", "Payment-term exceptions require written approval", [r"finance controller", r"writ(?:ten|ing)"]),
    ("Who approves a USD 8,000 purchase?", "Purchases up to and including USD 10,000", [r"buyer"]),
    ("Who approves a USD 25,000 purchase?", "Purchases above USD 10,000", [r"procurement manager"]),
    ("Who approves a USD 60,000 purchase?", "Purchases above USD 50,000", [r"procurement director"]),
    ("What should Accounts Payable do with a disputed invoice?", "Accounts Payable must place a disputed invoice", [r"hold", r"notify|inform", r"\b(3|three)\b", r"business days"]),
    ("Who approves cancellation before dispatch?", "A buyer may request cancellation before dispatch", [r"procurement manager", r"writ(?:ten|ing)"]),
    ("Can a purchase order be cancelled after dispatch?", "After dispatch, cancellation requires", [r"agreement|negotiat", r"supplier", r"procurement manager"]),
    ("Who approves an unlisted supplier?", "An unlisted supplier requires", [r"procurement director", r"qualification", r"writ(?:ten|ing)"]),
    ("How long must procurement records be retained?", "supplier correspondence for 7 years", [r"\b(7|seven)\b", r"years", r"closure|closed"]),
    ("What is Northstar's annual revenue?", "", []),
    ("What is the employee salary policy?", "", []),
    ("What interest rate applies to late payments?", "", []),
]
ABSTAIN = r"not (?:specified|provided|available|mentioned|stated|addressed|contain)|no (?:information|policy|rate|details)|cannot (?:determine|find)|does(?:n't| not) (?:contain|provide|specify|state|mention)|unknown|unavailable|insufficient"
CITATION = re.compile(r"\[(\d+)\]|【(\d+)】")


def norm(text):
    return " ".join(text.casefold().split())


def percentile(values, fraction):
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(fraction * len(values)) - 1)]


def mean(values):
    return round(statistics.mean(values), 4) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    store = load_vector_store()
    indexed = store.get()
    indexed_docs = dict(zip(indexed["ids"], indexed["documents"]))
    if not indexed_docs:
        raise SystemExit("Index is empty. Run python -m app.ingest first.")
    rows = []
    for number, (question, anchor, patterns) in enumerate(CASES, 1):
        gold = {key for key, text in indexed_docs.items() if anchor and norm(anchor) in norm(text or "")}
        row = {"id": number, "question": question, "answerable": bool(anchor),
               "gold_chunks": len(gold), "gold_mapped": bool(gold) if anchor else None}
        start = time.perf_counter()
        try:
            hits = store.similarity_search_with_score(question, k=args.k)
            retrieval_time = time.perf_counter() - start
            # Match by exact text because LangChain versions may omit document IDs.
            gold_texts = {norm(indexed_docs[key]) for key in gold}
            relevant = [norm(doc.page_content) in gold_texts for doc, _ in hits]
            row.update(retrieval_ms=round(retrieval_time * 1000, 2),
                       retrieved=len(hits), relevant_ranks=[i for i, yes in enumerate(relevant, 1) if yes])
            if gold:
                n = sum(relevant)
                row.update(precision_at_k=n / args.k, recall_at_k=n / len(gold),
                           hit_at_k=int(n > 0), reciprocal_rank=next((1 / i for i, yes in enumerate(relevant, 1) if yes), 0))
            if not args.retrieval_only:
                gen_start = time.perf_counter()
                answer = generate_answer(question, [doc for doc, _ in hits])
                row.update(answer=answer, generation_ms=round((time.perf_counter() - gen_start) * 1000, 2))
                normalized = norm(answer)
                abstained = bool(re.search(ABSTAIN, normalized))
                row["abstained"] = abstained
                row["answer_correct_proxy"] = (all(re.search(p, normalized) for p in patterns) if anchor else abstained)
                cites = {int(a or b) for a, b in CITATION.findall(answer)}
                valid = {i for i in cites if 1 <= i <= len(hits)}
                row["citations"] = sorted(cites)
                row["valid_citation_fraction"] = len(valid) / len(cites) if cites else None
                if anchor and gold:
                    row["citation_support_proxy"] = sum(relevant[i - 1] for i in valid) / len(cites) if cites else 0
                    row["has_supported_citation"] = int(any(relevant[i - 1] for i in valid))
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["total_ms"] = round((time.perf_counter() - start) * 1000, 2)
        rows.append(row)
        print(f"{number}/{len(CASES)} {'ERROR' if 'error' in row else 'OK'} {question}", flush=True)

    def metric(key):
        return mean([r[key] for r in rows if key in r and r[key] is not None])

    times = [r["total_ms"] for r in rows if "error" not in r]
    summary = {"questions": len(rows), "k": args.k, "retrieval_only": args.retrieval_only,
               "errors": sum("error" in r for r in rows),
               "answerable_cases": sum(r["answerable"] for r in rows),
               "mapped_answerable_cases": sum(r["gold_mapped"] is True for r in rows),
               "precision_at_k": metric("precision_at_k"), "recall_at_k": metric("recall_at_k"),
               "hit_rate_at_k": metric("hit_at_k"), "mrr_at_k": metric("reciprocal_rank"),
               "answer_accuracy_proxy": metric("answer_correct_proxy"),
               "abstention_accuracy_unanswerable": mean([r["abstained"] for r in rows if not r["answerable"] and "abstained" in r]),
               "valid_citation_fraction": metric("valid_citation_fraction"),
               "citation_support_proxy": metric("citation_support_proxy"),
               "supported_citation_rate": metric("has_supported_citation"),
               "mean_retrieval_ms": metric("retrieval_ms"), "mean_generation_ms": metric("generation_ms"),
               "mean_total_ms": mean(times), "p50_total_ms": percentile(times, .50), "p95_total_ms": percentile(times, .95)}
    out = Path("evaluation_results")
    out.mkdir(exist_ok=True)
    (out / "report.json").write_text(json.dumps({"summary": summary, "cases": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "report.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    print("Reports saved to evaluation_results/report.json and report.csv")


if __name__ == "__main__":
    main()
