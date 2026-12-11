# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Label groups ("families") for the decision model's keep questions.

Each family has its own keep question (see ``questions.py``): a concrete value, the name of a person or
organization, a location, or a personal attribute. A label outside the default set (a custom or coined label)
is treated as a concrete value.
"""

from __future__ import annotations

from anonymizer.engine.constants import DEFAULT_ENTITY_LABELS, ENTITY_LABEL_EXAMPLES

LABEL_FAMILIES: dict[str, tuple[str, ...]] = {
    "value": (
        "certificate_license_number",
        "date_of_birth",
        "ssn",
        "medical_record_number",
        "password",
        "unique_id",
        "phone_number",
        "national_id",
        "swift_bic",
        "license_plate",
        "tax_id",
        "employee_id",
        "pin",
        "email",
        "date_time",
        "api_key",
        "biometric_identifier",
        "credit_debit_card",
        "coordinate",
        "device_identifier",
        "postcode",
        "bank_routing_number",
        "vehicle_identifier",
        "health_plan_beneficiary_number",
        "url",
        "ipv4",
        "cvv",
        "customer_id",
        "date",
        "user_name",
        "street_address",
        "ipv6",
        "account_number",
        "time",
        "fax_number",
        "mac_address",
        "http_cookie",
        "monetary_amount",
    ),
    "name": (
        "first_name",
        "last_name",
        "company_name",
        "organization_name",
        "university",
        "court_name",
        "prison_detention_facility",
    ),
    "location": ("country", "state", "city", "county", "place_name", "landmark"),
    "attribute": (
        "occupation",
        "age",
        "gender",
        "sexuality",
        "political_view",
        "race_ethnicity",
        "religious_belief",
        "language",
        "blood_type",
        "employment_status",
        "education_level",
        "nationality",
        "degree",
        "field_of_study",
    ),
}

_FAMILY_OF: dict[str, str] = {label: family for family, labels in LABEL_FAMILIES.items() for label in labels}

if _FAMILY_OF.keys() != set(DEFAULT_ENTITY_LABELS):
    _missing = set(DEFAULT_ENTITY_LABELS) - _FAMILY_OF.keys()
    _extra = _FAMILY_OF.keys() - set(DEFAULT_ENTITY_LABELS)
    raise ValueError(
        f"LABEL_FAMILIES is out of sync with ENTITY_LABEL_EXAMPLES: missing={sorted(_missing)}, extra={sorted(_extra)}"
    )


def family_of(label: str) -> str:
    """The label's family; a label outside the default set is treated as a concrete value."""
    return _FAMILY_OF.get(label, "value")


def label_criteria(labels: list[str], examples: dict[str, list[str]] | None = None) -> dict[str, str]:
    """Options for the label question: ``label -> "label name (e.g. ex1, ex2, ex3)"``.

    ``examples`` (configured per run) take precedence over the default examples for the same label.
    """
    examples = examples or {}
    out: dict[str, str] = {}
    for label in labels:
        shown = (examples.get(label) or ENTITY_LABEL_EXAMPLES.get(label) or [])[:3]
        name = label.replace("_", " ")
        out[label] = f"{name} (e.g. {', '.join(shown)})" if shown else name
    return out
