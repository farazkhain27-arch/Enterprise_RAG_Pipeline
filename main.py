"""
Enterprise RAG Pipeline — Entry Point

Usage:
    python main.py --query "What are the key financial risks?"
    python main.py --interactive
"""

import argparse
import sys
import os

# Allow imports from src/
sys.path.insert(0, os.path.dirname(__file__))

from graph import run_rag


def print_result(result: dict):
    print(f"\n{'='*60}")
    print("  ANSWER")
    print(f"{'='*60}")
    print(result["answer"])

    print(f"\n{'='*60}")
    print("  SOURCES")
    print(f"{'='*60}")
    for source in result["sources"]:
        print(f"  • {source}")

    scores = result.get("eval_scores", {})
    if scores:
        print(f"\n{'='*60}")
        print("  EVALUATION")
        print(f"{'='*60}")
        print(f"  Faithfulness : {scores.get('faithfulness', 'N/A')}")
        print(f"  Relevance    : {scores.get('relevance', 'N/A')}")
        print(f"  Reasoning    : {scores.get('reasoning', 'N/A')}")
    print()


def interactive_mode():
    print("\n🚀 Enterprise RAG Pipeline — Interactive Mode")
    print("   Type 'exit' to quit\n")

    while True:
        query = input("❓ Query: ").strip()
        if query.lower() in ("exit", "quit", "q"):
            print("Goodbye.")
            break
        if not query:
            continue

        result = run_rag(query)
        print_result(result)


def main():
    parser = argparse.ArgumentParser(description="Enterprise RAG Pipeline")
    parser.add_argument("--query", type=str, help="Single query to run")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")

    args = parser.parse_args()

    if args.interactive:
        interactive_mode()
    elif args.query:
        result = run_rag(args.query)
        print_result(result)
    else:
        # Default to interactive if no args given
        interactive_mode()


if __name__ == "__main__":
    main()
