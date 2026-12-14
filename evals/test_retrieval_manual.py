
from src.retrieval import DenseRetriever
from src.permissions import is_authorized

retriever = DenseRetriever()

# Test 1: Employee search
employee_results = retriever.search(
    query="employee travel and reimbursement policy",
    role="employee",
    top_k=5,
)

assert isinstance(employee_results, list)

for result in employee_results:
    assert is_authorized(
        result["metadata"],
        "employee",
    )

# Test 2: Intern search
intern_results = retriever.search(
    query="finance payroll controls and salary processing",
    role="intern",
    top_k=10,
)

for result in intern_results:
    assert is_authorized(
        result["metadata"],
        "intern",
    )

# Test 3: Restricted payroll document must not appear
assert not any(
    result["metadata"]["doc_id"] == "finance_payroll_controls"
    for result in intern_results
)

# Test 4: Invalid role must be rejected
try:
    retriever.search("company policies", "guest")
    raise AssertionError("Unknown role was accepted")
except ValueError:
    pass

print("DENSE RETRIEVAL TESTS PASSED")
print("Employee results:", len(employee_results))
print("Intern results:", len(intern_results))
