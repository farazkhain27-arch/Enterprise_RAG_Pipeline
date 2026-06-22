"""
Evaluation Framework — Batch eval over a test set.

Usage:
    python evaluate.py

Runs a predefined Q&A test set through the RAG pipeline
and reports aggregate faithfulness + relevance scores.
"""

import sys
import os
import json
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

from graph import run_rag


# ─── Test Dataset ────────────────────────────────────────────────────────────
# Replace these with domain-specific questions after ingesting your PDFs

TEST_CASES = [
    {
        "id": "TC001",
        "query": "What is the main topic of the document?",
        "notes": "General comprehension"
    },
    {
        "id": "TC002",
        "query": "Summarize the key findings or conclusions.",
        "notes": "Summarization"
    },
    {
        "id": "TC003",
        "query": "What recommendations or next steps are mentioned?",
        "notes": "Actionability"
    },
    {
        "id": "TC004",
        "query": "Are there any risks or concerns mentioned?",
        "notes": "Risk identification"
    },
    {
        "id": "TC005",
        "query": "What data or evidence is provided to support the claims?",
        "notes": "Evidence grounding"
    },
]


# ─── Run Evals ────────────────────────────────────────────────────────────────

def run_evaluation():
    print(f"\n{'='*60}")
    print("  ENTERPRISE RAG — EVALUATION SUITE")
    print(f"{'='*60}")
    print(f"  Running {len(TEST_CASES)} test cases...\n")

    results = []

    for tc in TEST_CASES:
        print(f"▶ [{tc['id']}] {tc['query'][:60]}...")
        result = run_rag(tc["query"])

        scores = result.get("eval_scores", {})
        entry = {
            "id": tc["id"],
            "query": tc["query"],
            "notes": tc["notes"],
            "answer_preview": result["answer"][:200] + "...",
            "faithfulness": scores.get("faithfulness", None),
            "relevance": scores.get("relevance", None),
            "reasoning": scores.get("reasoning", ""),
            "num_sources": len(result["sources"]),
        }
        results.append(entry)
        print(f"   Faithfulness: {entry['faithfulness']}  Relevance: {entry['relevance']}\n")

    # ─── Aggregate Metrics ───────────────────────────────────────────────────
    valid = [r for r in results if r["faithfulness"] is not None]
    avg_faith = sum(r["faithfulness"] for r in valid) / len(valid) if valid else 0
    avg_rel = sum(r["relevance"] for r in valid) / len(valid) if valid else 0

    print(f"\n{'='*60}")
    print("  AGGREGATE RESULTS")
    print(f"{'='*60}")
    print(f"  Test cases run  : {len(results)}")
    print(f"  Avg Faithfulness: {avg_faith:.2f}")
    print(f"  Avg Relevance   : {avg_rel:.2f}")
    print(f"{'='*60}\n")

    # ─── Save Report ─────────────────────────────────────────────────────────
    report = {
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "total_cases": len(results),
            "avg_faithfulness": round(avg_faith, 3),
            "avg_relevance": round(avg_rel, 3),
        },
        "results": results,
    }

    report_path = os.path.join(os.path.dirname(__file__), "eval_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"📄 Report saved to: {report_path}")
    return report


if __name__ == "__main__":
    run_evaluation()
