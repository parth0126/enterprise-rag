
from src.bm25_retriever import BM25Retriever
from src.permissions import is_authorized

retriever = BM25Retriever()

# 1. Employee keyword search
employee_results = retriever.search(
    "employee travel reimbursement policy",
    role="employee",
    top_k=5,
)

for result in employee_results:
    assert is_authorized(result["metadata"], "employee")

# 2. Intern cannot access restricted payroll
intern_results = retriever.search(
    "payroll controls salary processing",
    role="intern",
    top_k=10,
)

for result in intern_results:
    assert is_authorized(result["metadata"], "intern")

assert not any(
    result["metadata"]["doc_id"] == "finance_payroll_controls"
    for result in intern_results
)

# 3. Empty query rejection
try:
    retriever.search("", "employee")
    raise AssertionError("Empty query accepted")
except ValueError:
    pass

# 4. Invalid role rejection
try:
    retriever.search("company policy", "guest")
    raise AssertionError("Unknown role accepted")
except ValueError:
    pass

# 5. No matching terms
assert retriever.search(
    "xyzabc987654",
    "employee",
) == []

print("BM25 RETRIEVAL TESTS PASSED")
print("Employee results:", len(employee_results))
print("Intern results:", len(intern_results))
