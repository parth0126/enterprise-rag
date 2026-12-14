
from typing import Any

from config import KNOWN_ROLES


VALID_CLASSIFICATIONS = {
    "public",
    "internal",
    "confidential",
    "restricted",
}


def validate_role(role: str) -> str:
    """
    Validate a user's role against the application's known roles.

    Unknown roles are rejected rather than granted default access.
    """
    if not isinstance(role, str):
        raise ValueError("Role must be a string")

    normalized_role = role.strip().lower()

    if normalized_role not in KNOWN_ROLES:
        raise ValueError(f"Unknown role: {role}")

    return normalized_role


def build_role_filter(role: str) -> dict[str, Any]:
    """
    Build a ChromaDB metadata filter for the specified role.

    This filter is applied during vector retrieval,
    before document content is returned.
    """
    validated_role = validate_role(role)

    return {
        f"allow_{validated_role}": True
    }


def is_authorized(metadata: dict[str, Any], role: str) -> bool:
    """
    Check whether a role is authorized to access a document.

    Fail closed if metadata is missing, malformed,
    or inconsistent.
    """
    try:
        validated_role = validate_role(role)

        if not isinstance(metadata, dict):
            return False

        classification = metadata.get("classification")

        if classification not in VALID_CLASSIFICATIONS:
            return False

        allowed_roles = metadata.get("allowed_roles")

        if not isinstance(allowed_roles, str):
            return False

        parsed_roles = {
            item.strip()
            for item in allowed_roles.split(",")
            if item.strip()
        }

        # Both permission representations must agree.
        if validated_role not in parsed_roles:
            return False

        if metadata.get(f"allow_{validated_role}") is not True:
            return False

        return True

    except (ValueError, AttributeError, TypeError):
        return False
