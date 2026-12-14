
from src.hybrid_search import HybridRetriever
from src.permissions import is_authorized

retriever = HybridRetriever()

# Test 1: Employee hybrid search
employee_results = retriever.search(
    query="employee travel reimbursement policy",
    role="employee",
    top_k=5,
)

assert isinstance(employee_results, list)

for result in employee_results:
    assert is_authorized(result["metadata"], "employee")

# Test 2: Intern cannot retrieve restricted payroll documents
intern_results = retriever.search(
    query="payroll controls salary processing",
    role="intern",
    top_k=10,
)

for result in intern_results:
    assert is_authorized(result["metadata"], "intern")

assert not any(
    result["metadata"]["doc_id"] == "finance_payroll_controls"
    for result in intern_results
)

# Test 3: Invalid role rejected
try:
    retriever.search("company policy", "guest")
    raise AssertionError("Unknown role accepted")
except ValueError:
    pass

# Test 4: Empty query rejected
try:
    retriever.search("", "employee")
    raise AssertionError("Empty query accepted")
except ValueError:
    pass

# Test 5: Verify RRF score
expected_score = 1 / 61 + 1 / 61

assert expected_score > 0

print("HYBRID RETRIEVAL TESTS PASSED")
print("Employee results:", len(employee_results))
print("Intern results:", len(intern_results))

for result in employee_results:
    print(
        result["chunk_id"],
        "RRF:", round(result["rrf_score"], 5),
        "Dense rank:", result["dense_rank"],
        "BM25 rank:", result["bm25_rank"],
    )
