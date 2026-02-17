#!/usr/bin/env python3

import argparse
import json
import os
import io
import contextlib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = PROJECT_ROOT / "data" / "golden_dataset.json"


def load_golden_dataset() -> list[dict]:
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and isinstance(data.get("test_cases"), list):
        return data["test_cases"]

    raise ValueError("golden_dataset.json has an unexpected format (missing 'test_cases').")


def _norm_title(s: str) -> str:
    return (s or "").strip().lower()


def precision_recall_f1_at_k(
    retrieved_titles: list[str], relevant_titles: list[str], k: int
) -> tuple[float, float, float]:
    if k <= 0:
        return 0.0, 0.0, 0.0

    retrieved_set = {_norm_title(t) for t in retrieved_titles[:k]}
    relevant_set = {_norm_title(t) for t in relevant_titles}

    relevant_retrieved = len(retrieved_set.intersection(relevant_set))

    precision = relevant_retrieved / k

    total_relevant = len(relevant_set)
    recall = (relevant_retrieved / total_relevant) if total_relevant > 0 else 0.0

    f1 = 0.0 if (precision + recall) == 0 else (2 * (precision * recall) / (precision + recall))
    return precision, recall, f1


def main():
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit

    print(f"k={limit}\n")

    # Delay imports so we can keep output clean
    from lib.search_utils import load_movies
    from lib.hybrid_search import HybridSearch

    documents = load_movies()

    # Suppress HF/ST model-load chatter during init
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        hs = HybridSearch(documents)

    tests = load_golden_dataset()

    for test in tests:
        query = test.get("query", "")
        relevant = test.get("relevant_docs", [])

        results = hs.rrf_search(query, k=60, limit=limit)[:limit]
        retrieved_titles = [r.get("title", "") for r in results]

        precision, recall, f1 = precision_recall_f1_at_k(retrieved_titles, relevant, limit)

        print(f"- Query: {query}")
        print(f"  - Precision@{limit}: {precision:.4f}")
        print(f"  - Recall@{limit}: {recall:.4f}")
        print(f"  - F1 Score: {f1:.4f}")
        print(f"  - Retrieved: {', '.join(retrieved_titles)}")
        print(f"  - Relevant: {', '.join(relevant)}\n")


if __name__ == "__main__":
    main()
