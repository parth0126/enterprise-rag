
from src.permissions import (
    validate_role,
    build_role_filter,
    is_authorized,
)

metadata = {
    "classification": "internal",
    "allowed_roles": "employee,finance_manager,executive",
    "allow_employee": True,
    "allow_intern": False,
    "allow_finance_manager": True,
    "allow_executive": True,
}

# Test 1: Valid role
assert validate_role("employee") == "employee"

# Test 2: ChromaDB filter
assert build_role_filter("employee") == {
    "allow_employee": True
}

# Test 3: Employee access
assert is_authorized(metadata, "employee") is True

# Test 4: Intern denied
assert is_authorized(metadata, "intern") is False

# Test 5: Unknown role denied
assert is_authorized(metadata, "guest") is False

# Test 6: Missing metadata denied
assert is_authorized({}, "employee") is False

# Test 7: Inconsistent permissions denied
bad_metadata = metadata.copy()
bad_metadata["allow_employee"] = False

assert is_authorized(bad_metadata, "employee") is False

print("ALL PERMISSION TESTS PASSED")
