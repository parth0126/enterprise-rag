
import json
import sys
from pathlib import Path
from statistics import mean

# Ensure project root is importable when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval import DenseRetriever
from src.bm25_retriever import BM25Retriever
from src.hybrid_search import HybridRetriever


BENCHMARK_PATH = PROJECT_ROOT / "evals" / "retrieval_benchmark.json"
TOP_K = 5


def get_unique_doc_ids(results):
    """Return unique document IDs, preserving retrieval order."""
    doc_ids = []
    seen = set()

    for result in results:
        doc_id = result.get("metadata", {}).get("doc_id")

        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            doc_ids.append(doc_id)

    return doc_ids


def calculate_metrics(retrieved_doc_ids, relevant_doc_ids, k=TOP_K):
    """Calculate document-level retrieval metrics."""
    retrieved = retrieved_doc_ids[:k]
    relevant = set(relevant_doc_ids)

    if not relevant:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "reciprocal_rank": 0.0,
            "hit": 0.0
        }

    relevant_retrieved = [
        doc_id for doc_id in retrieved if doc_id in relevant
    ]

    precision = len(relevant_retrieved) / k
    recall = len(relevant_retrieved) / len(relevant)

    reciprocal_rank = 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            reciprocal_rank = 1.0 / rank
            break

    hit = 1.0 if relevant_retrieved else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "reciprocal_rank": reciprocal_rank,
        "hit": hit
    }


def evaluate_retriever(name, retriever, queries):
    """Evaluate one retrieval strategy across all benchmark queries."""
    query_metrics = []

    print(f"\nEvaluating {name}...")

    for item in queries:
        results = retriever.search(
            query=item["query"],
            role=item["role"],
            top_k=TOP_K
        )

        retrieved_doc_ids = get_unique_doc_ids(results)

        metrics = calculate_metrics(
            retrieved_doc_ids,
            item["relevant_doc_ids"]
        )

        query_metrics.append(metrics)

        print(
            f"{item['id']} | "
            f"Precision@5={metrics['precision']:.3f} | "
            f"Recall@5={metrics['recall']:.3f} | "
            f"RR={metrics['reciprocal_rank']:.3f} | "
            f"Hit={int(metrics['hit'])}"
        )

    return {
        "Precision@5": mean(m["precision"] for m in query_metrics),
        "Recall@5": mean(m["recall"] for m in query_metrics),
        "MRR": mean(m["reciprocal_rank"] for m in query_metrics),
        "Hit Rate@5": mean(m["hit"] for m in query_metrics)
    }


def main():
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as file:
        benchmark = json.load(file)

    queries = benchmark["queries"]

    dense = DenseRetriever()
    bm25 = BM25Retriever()
    hybrid = HybridRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25
    )

    retrievers = [
        ("Dense", dense),
        ("BM25", bm25),
        ("Hybrid RRF", hybrid)
    ]

    results = {}

    for name, retriever in retrievers:
        results[name] = evaluate_retriever(name, retriever, queries)

    print("\n" + "=" * 65)
    print("RETRIEVAL BENCHMARK RESULTS")
    print("=" * 65)

    print(
        f"{'Method':<15}"
        f"{'Precision@5':>14}"
        f"{'Recall@5':>12}"
        f"{'MRR':>10}"
        f"{'Hit Rate@5':>14}"
    )

    for name, metrics in results.items():
        print(
            f"{name:<15}"
            f"{metrics['Precision@5']:>14.3f}"
            f"{metrics['Recall@5']:>12.3f}"
            f"{metrics['MRR']:>10.3f}"
            f"{metrics['Hit Rate@5']:>14.3f}"
        )

    output_path = PROJECT_ROOT / "evals" / "retrieval_benchmark_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
