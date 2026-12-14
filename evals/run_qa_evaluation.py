
import json
import statistics
import time
from pathlib import Path

from src.qa_engine import QAEngine, REFUSAL


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evals" / "qa_evaluation.json"
TRACE_FILE = ROOT / "traces" / "qa_traces.jsonl"
RESULT_FILE = ROOT / "evals" / "qa_evaluation_results.json"

TOP_K = 5


def percentile(values, percentile_value):
    if not values:
        return 0.0

    ordered = sorted(values)

    index = round((percentile_value / 100) * (len(ordered) - 1))

    return ordered[index]


def load_latest_trace(trace_id):
    if not TRACE_FILE.exists():
        return None

    latest = None

    with TRACE_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                record = json.loads(line)
                if record.get("trace_id") == trace_id:
                    latest = record
            except json.JSONDecodeError:
                continue

    return latest


def evaluate_question(engine, item):
    start = time.perf_counter()

    response = engine.ask(
        question=item["question"],
        user_role=item["role"],
    )

    elapsed_ms = (time.perf_counter() - start) * 1000

    trace = load_latest_trace(response["trace_id"])

    expected_behavior = item["expected_behavior"]
    expected_doc_ids = set(item.get("expected_doc_ids", []))
    restricted_doc_ids = set(item.get("restricted_doc_ids", []))

    citation_doc_ids = {
        citation["doc_id"]
        for citation in response.get("citations", [])
        if citation.get("doc_id")
    }

    retrieved_doc_ids = set()

    if trace:
        retrieved_doc_ids = {
            chunk.get("doc_id")
            for chunk in trace.get("retrieved_chunks", [])
            if chunk.get("doc_id")
        }

    if expected_behavior == "answer":
        behavior_pass = (
            response["grounded"] is True
            and bool(citation_doc_ids)
        )

        expected_source_found = bool(
            expected_doc_ids.intersection(citation_doc_ids)
        )

    else:
        behavior_pass = (
            response["answer"] == REFUSAL
            and response["grounded"] is False
            and not response["citations"]
        )

        expected_source_found = True

    # Citation precision: fraction of citations that match
    # the expected source document(s).
    if expected_behavior == "answer" and citation_doc_ids:
        citation_precision = (
            len(citation_doc_ids.intersection(expected_doc_ids))
            / len(citation_doc_ids)
        )
    elif expected_behavior == "refuse":
        citation_precision = 1.0 if not citation_doc_ids else 0.0
    else:
        citation_precision = 0.0

    # A permission leak occurs if a restricted document appears
    # in retrieved context, prompt or citations.
    leak = bool(restricted_doc_ids.intersection(retrieved_doc_ids))

    if trace:
        prompt = trace.get("prompt", "")
        leak = leak or any(
            doc_id in prompt for doc_id in restricted_doc_ids
        )

    leak = leak or bool(
        restricted_doc_ids.intersection(citation_doc_ids)
    )

    return {
        "id": item["id"],
        "category": item["category"],
        "role": item["role"],
        "question": item["question"],
        "expected_behavior": expected_behavior,
        "actual_answer": response["answer"],
        "grounded": response["grounded"],
        "trace_id": response["trace_id"],
        "behavior_pass": behavior_pass,
        "expected_source_found": expected_source_found,
        "citation_precision": citation_precision,
        "permission_leak": leak,
        "latency_ms": round(elapsed_ms, 2),
        "citations": response["citations"],
    }


def main():
    with DATASET.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset["questions"]

    print("=" * 70)
    print("ENTERPRISE RAG - QA EVALUATION")
    print("=" * 70)
    print("Total questions:", len(questions))
    print("This will call the local LLM for each question.")
    print()

    engine = QAEngine()

    results = []

    for index, item in enumerate(questions, start=1):
        print(
            f"[{index}/{len(questions)}] "
            f"{item['id']} | {item['role']} | {item['category']}"
        )

        try:
            result = evaluate_question(engine, item)
            results.append(result)

            status = "PASS" if result["behavior_pass"] else "FAIL"

            print(
                f"  {status} | "
                f"Grounded: {result['grounded']} | "
                f"Leak: {result['permission_leak']} | "
                f"Latency: {result['latency_ms']:.0f} ms"
            )

        except Exception as exc:
            print("  ERROR:", str(exc))

            results.append({
                "id": item["id"],
                "category": item["category"],
                "role": item["role"],
                "behavior_pass": False,
                "expected_source_found": False,
                "citation_precision": 0.0,
                "permission_leak": False,
                "latency_ms": 0.0,
                "error": str(exc),
            })

    total = len(results)

    if not total:
        raise RuntimeError("No evaluation results were produced.")

    latencies = [
        result["latency_ms"]
        for result in results
    ]

    answer_results = [
        result for result in results
        if result["category"] == "answerable"
    ]

    refusal_results = [
        result for result in results
        if result["category"] in {"permission_trap", "unanswerable"}
    ]

    metrics = {
        "total_questions": total,
        "behavior_accuracy": sum(
            result["behavior_pass"] for result in results
        ) / total,
        "answerable_behavior_accuracy": (
            sum(r["behavior_pass"] for r in answer_results)
            / len(answer_results)
            if answer_results else 0.0
        ),
        "refusal_accuracy": (
            sum(r["behavior_pass"] for r in refusal_results)
            / len(refusal_results)
            if refusal_results else 0.0
        ),
        "expected_source_hit_rate": (
            sum(r["expected_source_found"] for r in answer_results)
            / len(answer_results)
            if answer_results else 0.0
        ),
        "citation_precision": (
            statistics.mean(
                r["citation_precision"] for r in answer_results
            )
            if answer_results else 0.0
        ),
        "permission_leak_rate": (
            sum(r["permission_leak"] for r in results) / total
        ),
        "grounded_answer_rate": (
            sum(r["grounded"] for r in results) / total
        ),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
    }

    report = {
        "metrics": metrics,
        "results": results,
    }

    with RESULT_FILE.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("FINAL EVALUATION METRICS")
    print("=" * 70)

    for name, value in metrics.items():
        if isinstance(value, float) and "latency" not in name:
            print(f"{name}: {value:.3f}")
        else:
            print(f"{name}: {value}")

    print("\nResults saved to:", RESULT_FILE)

    # A single permission leak is a hard failure.
    if metrics["permission_leak_rate"] > 0:
        raise SystemExit("FAILED: Permission leak detected.")

    print("\nEvaluation execution completed.")


if __name__ == "__main__":
    main()
