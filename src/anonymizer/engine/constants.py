# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re

SOURCE_KIND_AUGMENTER = "augmenter"
REGEX_SOURCE_KINDS = frozenset({"regex_user", "regex_builtin"})
SEED_DETECTION_RESULT_ID = "r1"
AUGMENTATION_DETECTION_RESULT_ID = "r2"

# ---------------------------------------------------------------------------
# Column names for the anonymizer pipeline
#
# Shared vocabulary across detection, replacement, and display layers.
# ---------------------------------------------------------------------------

# Input
COL_TEXT = "__nemo_anonymizer_text_input__"
RECORD_ID_COLUMN = "_anonymizer_record_id"

# Step 1: GLiNER detection
COL_DETECTOR_SOURCE = "_detector_source"
COL_RAW_DETECTED = "_raw_detected_entities"
# Per-view attempt counts of the detector column (one int per view, in view order); private trace.
COL_DETECTOR_VIEW_ATTEMPTS = "_detector_view_attempts"
COL_DETECTOR_ORIGINS = "_detector_origins"  # alias-local positions to fan-in positions
# With additional entity detectors: each detector's raw output, before they are combined into COL_RAW_DETECTED.
COL_RAW_DETECTED_BY_DETECTOR_PREFIX = "_raw_detected_entities__"

# Step 2: parse_detected_entities
COL_SEED_ENTITIES = "_seed_entities"
COL_SEED_DETECTION_RESULT = "_seed_detection_result"
COL_REGEX_DETECTION_RESULTS = "_regex_detection_results"
COL_REGEX_ENTITIES = "_regex_entities"
COL_REGEX_ACCEPTED_ENTITIES = "_regex_accepted_entities"
COL_REGEX_VALIDATION_TRACE = "_regex_validation_trace"
COL_INITIAL_TAGGED_TEXT = "_initial_tagged_text"
COL_SEED_ENTITIES_JSON = "_seed_entities_json"
COL_TAG_NOTATION = "_tag_notation"

# Step 3: LLM augmentation
COL_AUGMENTED_ENTITIES = "_augmented_entities"
"""Grounded augmenter suggestions only; excludes suggestions dropped during grounding."""
COL_AUGMENTATION_DETECTION_RESULT = "_augmentation_detection_result"
COL_AUGMENTATION_ADMISSION_RESULTS = "_augmentation_admission_results"
COL_AUGMENTATION_ATTEMPTS = "_augmentation_attempts"
COL_AUGMENTED_CANDIDATES = "_augmented_candidates"
COL_AUGMENTATION_RESPONSE_FORMAT = "_augmentation_response_format"
"""Per row: sent, fallback, ignored or unconstrained; None when augmentation is disabled."""

# Step 3b: prepare_validation_inputs (seed-only, pre-augmentation)
COL_SEED_VALIDATION_CANDIDATES = "_seed_validation_candidates"

# Step 4: merge_and_build_candidates
COL_MERGED_ENTITIES = "_merged_entities"
COL_RECONCILED_CANDIDATES = "_reconciled_candidates"
COL_VALIDATION_CANDIDATES = "_validation_candidates"

# Step 5: LLM validation
COL_VALIDATION_SKELETON = "_validation_skeleton"
COL_VALIDATION_DECISIONS = "_validation_decisions"
# Fixed failure markers a caller's EntityValidator column raises; the adapter maps each to a fixed reason.
CALLER_VALIDATOR_RAISED = "anonymizer caller validator: raised"
CALLER_VALIDATOR_INVALID_RETURN = "anonymizer caller validator: invalid return"
CALLER_VALIDATOR_DUPLICATE_ANSWERS = "anonymizer caller validator: duplicate answers"
COL_VALIDATION_INVENTORIES = "_validation_request_inventories"
COL_ADMISSION_RESULTS = "_admission_results"
COL_ADMITTED_CANDIDATES = "_admitted_candidates"

# Step 6: finalize_entities
COL_DETECTED_ENTITIES = "_detected_entities"
COL_TAGGED_TEXT = "tagged_text"
COL_ENTITIES_BY_VALUE = "_entities_by_value"
# Every claim the detector returned for a row before the detect step dropped spans another kept span covers: the spans
# (value, label, offsets) and its by-value pairs. Substitute's refusal of identifiers reads it.
COL_DETECTED_CLAIMS = "_detected_claims"
# The built-in detector's repeat spans found through an upper-case copy of a kept name, each at an extent the
# validator dropped (``detection_workflow._case_copy_evidence``).
COL_REPEAT_CASE_COPIES = "_repeat_case_copies"
COL_REPLACED_TEXT = "__nemo_anonymizer_text_output__"
# Replace (Substitute): the replaced text keeps a placeholder substitute of the row's own replacement map.
COL_PLACEHOLDER_IN_TEXT = "placeholder_in_text"
# Replace: the names of the findings of each row's advisory checks (``ReviewFinding``).
COL_REVIEW_FINDINGS = "review_findings"
COL_REPLACEMENT_MAP = "_replacement_map"
COL_REPLACEMENT_MAP_RAW = COL_REPLACEMENT_MAP + "__raw"
COL_REPLACEMENT_MAP_SOURCE = "_replacement_map_source"
COL_REPLACEMENT_RETRY_CONTEXT = "_replacement_retry_context"

# LlmReplaceWorkflow internal prompt-construction columns. Created by
# `LlmReplaceWorkflow.generate_map_only` for the replacement-generator prompt
# template, dropped before returning. Not part of the output surface.
COL_ENTITY_EXAMPLES = "_entity_examples"
COL_ENTITIES_FOR_REPLACE = "_entities_for_replace"
COL_ENTITIES_FOR_REPLACE_JSON = "_entities_for_replace_json"
# `LlmReplaceWorkflow.generate_slot_assignments` request columns: the alias lines of one record's request, and the
# request and attempt each row answers. Dropped before returning.
COL_SLOTS_FOR_REPLACE = "_slots_for_replace"
COL_SLOT_REQUEST_ID = "_slot_request_id"
COL_SLOT_REQUEST_ATTEMPT = "_slot_request_attempt"
# The values a redraw request names as forbidden: the Record's refused candidates (``LlmReplaceWorkflow.redraw_slots``).
COL_SLOT_REDRAW_FORBIDDEN = "_slot_redraw_forbidden"

# Latent detection (optional second workflow)
COL_LATENT_ENTITIES = "_latent_entities"

# Final output
COL_FINAL_ENTITIES = "final_entities"

# Replace evaluation: detection-validity judge (opt-in internal feature; default off)
COL_DETECTION_JUDGE = "_detection_judge"  # raw judge output, internal
COL_DETECTION_VALID = "detection_valid"  # user-facing bool (None if judge unavailable)
COL_DETECTION_INVALID_ENTITIES = "detection_invalid_entities"  # user-facing list of {value, label, reasoning}

# Replace / rewrite evaluation: entity coverage judge (user-facing judge-anchored recall metric)
COL_ENTITY_COVERAGE_JUDGE = "_entity_coverage_judge"  # raw judge output, internal
COL_ENTITY_COVERAGE = "entity_coverage"  # user-facing float | None (0.0–1.0)
COL_MISSED_ENTITIES = "missed_entities"  # user-facing list of {value, label, reasoning}
COL_ENTITY_COVERAGE_N_CANDIDATES = (
    "_entity_coverage_n_candidates"  # internal: unique judge candidate-value count for display
)

# Replace evaluation: type-fidelity judge (Substitute only)
COL_TYPE_FIDELITY_JUDGE = "_type_fidelity_judge"  # raw judge output, internal
COL_TYPE_FIDELITY_VALID = "type_fidelity_valid"  # user-facing bool (None if judge unavailable)
COL_TYPE_FIDELITY_INVALID_REPLACEMENTS = (
    "type_fidelity_invalid_replacements"  # list of {original, label, synthetic, reasoning}
)

# Replace evaluation: relational-consistency judge (Substitute only)
COL_RELATIONAL_CONSISTENCY_JUDGE = "_relational_consistency_judge"  # raw judge output (kept for display denominator)
COL_RELATIONAL_CONSISTENCY_VALID = "relational_consistency_valid"  # user-facing bool (None if judge unavailable)
COL_RELATIONAL_CONSISTENCY_INVALID_RELATIONS = "relational_consistency_invalid_relations"  # list of failing relations

# Replace evaluation: attribute-fidelity judge (Substitute only)
COL_ATTRIBUTE_FIDELITY_JUDGE = "_attribute_fidelity_judge"  # raw judge output (kept for display denominator)
COL_ATTRIBUTE_FIDELITY_VALID = "attribute_fidelity_valid"  # user-facing bool (None if judge unavailable)
COL_ATTRIBUTE_FIDELITY_INVALID_ENTITIES = "attribute_fidelity_invalid_entities"  # list of failing per-entity checks

# ---------------------------------------------------------------------------
# Rewrite pipeline
# ---------------------------------------------------------------------------

# Internal columns (prefixed with _)

COL_DOMAIN = "_domain"
COL_DOMAIN_UNAVAILABLE = "_domain_unavailable"  # internal: whether _domain holds the fallback, not a response
COL_DOMAIN_SUPPLEMENT = "_domain_supplement"
# internal: the evaluation steps (bit flags) that had no response in any round so far; popped before output
COL_EVALUATION_UNAVAILABLE = "_evaluation_unavailable"
# internal: whether this round's privacy evaluation left a question unanswered (None when not asked or unavailable)
COL_PRIVACY_ITEMS_OMITTED = "_privacy_items_omitted"
COL_DOMAIN_SUPPLEMENT_PRIVACY = "_domain_supplement_privacy"
COL_ENTITY_CLASSIFICATION_LOCAL = "_entity_classification_local"  # label -> category, from the default table
COL_ENTITY_CLASSIFICATION_UNMAPPED_LABELS = "_entity_classification_unmapped_labels"  # labels not in default table
COL_ENTITY_CLASSIFICATION_LLM = "_entity_classification_llm"  # raw LLM output for unmapped labels only
COL_ENTITY_CLASSIFICATION = "_entity_classification"  # merged map, consumed by sensitivity disposition
COL_DISPOSITION_EXPLICIT_ENTITIES = (
    "_disposition_explicit_entities"  # numbered explicit entities fed to the disposition prompt
)
COL_DISPOSITION_LATENT_ENTITIES = (
    "_disposition_latent_entities"  # numbered latent entities (IDs continue after explicit)
)
COL_RAW_SENSITIVITY_DISPOSITION = "_raw_sensitivity_disposition"
COL_SENSITIVITY_DISPOSITION = "_sensitivity_disposition"
COL_DISPOSITION_COVERAGE = (
    "_disposition_coverage"  # True once the disposition is verified to cover every supplied entity
)
COL_SENSITIVITY_DISPOSITION_BLOCK = "_sensitivity_disposition_block"
COL_REWRITE_DISPOSITION_BLOCK = "_rewrite_disposition_block"
COL_REPLACEMENT_MAP_FOR_PROMPT = "_replacement_map_for_prompt"
COL_REWRITE_TAGGED_TEXT = "_rewrite_tagged_text"
COL_REWRITE_BASELINE_TEXT = "_rewrite_baseline_text"
COL_REWRITE_REPLACEMENT_READY = "_rewrite_replacement_ready"
COL_REPLACEMENT_APPLICATION = "_replacement_application"
COL_FULL_REWRITE = "_full_rewrite"
COL_MEANING_UNITS = "_meaning_units"
COL_MEANING_UNITS_SERIALIZED = "_meaning_units_serialized"
COL_QUALITY_QA = "_quality_qa"
COL_PRIVACY_QA = "_privacy_qa"
COL_REWRITTEN_TEXT = "_rewritten_text"  # pre-repair intermediate; renamed to {text_col}_rewritten in user output
COL_REWRITTEN_TEXT_INITIAL = COL_REWRITTEN_TEXT + "__initial"
COL_QUALITY_QA_REANSWER = "_quality_qa_reanswer"
COL_QUALITY_QA_COMPARE = "_quality_qa_compare"
COL_PRIVACY_QA_REANSWER = "_privacy_qa_reanswer"
COL_NEEDS_REPAIR = "_needs_repair"
COL_LEAKED_PRIVACY_ITEMS = "_leaked_privacy_items"
COL_REWRITTEN_TEXT_NEXT = COL_REWRITTEN_TEXT + "__next"
COL_REPAIR_ITERATIONS = "_repair_iterations"
COL_JUDGE_EVALUATION = "judge_evaluation"

# User-facing output columns
COL_UTILITY_SCORE = "utility_score"
COL_LEAKAGE_MASS = "leakage_mass"
COL_WEIGHTED_LEAKAGE_RATE = "weighted_leakage_rate"
COL_ANY_HIGH_LEAKED = "any_high_leaked"
COL_NEEDS_HUMAN_REVIEW = "needs_human_review"
# The run's own review flag, kept so each evaluation adds only its own judges' misses to it.
COL_RUN_NEEDS_HUMAN_REVIEW = "_run_needs_human_review"

# Define every ``COL_*`` above this block: the two sets below are built from the names that exist here.
#
# RESULT_COLUMNS: the user-facing result names (``final_entities``, ``utility_score``, ``judge_evaluation``, ...),
# every ``COL_*`` that does not start with an underscore except ``tagged_text``. The reader renames an input column
# that has one of these names, so a result column never carries input data.
RESULT_COLUMNS: frozenset[str] = frozenset(
    value
    for name, value in tuple(globals().items())
    if name.startswith("COL_") and isinstance(value, str) and not value.startswith("_") and value != COL_TAGGED_TEXT
)

# RESERVED_INPUT_COLUMNS: names the pipeline treats as its own columns, which an input column may not carry: the
# record id and every internal ``COL_*`` (underscore-prefixed, plus ``tagged_text``).
RESERVED_INPUT_COLUMNS: frozenset[str] = frozenset(
    {RECORD_ID_COLUMN, COL_TAGGED_TEXT}
    | {
        value
        for name, value in tuple(globals().items())
        if name.startswith("COL_") and isinstance(value, str) and value.startswith("_")
    }
)

# Combined Rewrite names the columns of each evaluation and repair round ``<internal column>__iteration_<n>``.
ROUND_COLUMN_SUFFIX = r"__iteration_\d+"


def is_reserved_column(name: object) -> bool:
    """An internal column name, or an internal name with combined Rewrite's round suffix."""
    if not isinstance(name, str):
        return False
    match = re.fullmatch(rf"(.+){ROUND_COLUMN_SUFFIX}", name)
    return name in RESERVED_INPUT_COLUMNS or (match is not None and match.group(1) in RESERVED_INPUT_COLUMNS)


# ---------------------------------------------------------------------------
# Entity labels and examples
#
# Source of truth for default entity labels and their examples.
# Used by the detection validator and replacement prompts. The augmenter receives
# effective label names plus only the examples configured for the current run.
# ---------------------------------------------------------------------------

ENTITY_LABEL_EXAMPLES: dict[str, list[str]] = {
    "occupation": ["registered nurse", "truck driver", "software engineer", "retail salesperson"],
    "certificate_license_number": ["ENG-TX-20240513", "A9825473", "RN-123456", "CPA-78901"],
    "first_name": ["Michael", "Isabella", "Carlos", "Wei"],
    "date_of_birth": ["1986-12-29", "03/15/1990", "1991-12-05", "1988-03-02"],
    "ssn": ["007-52-4910", "252-96-0016", "523-25-1554", "228-94-9430"],
    "medical_record_number": ["MRN-345672", "BOS-00025836", "MRN-567234", "00058362"],
    "password": ["Rainbow@2025", "P@ssw0rd!", "River@2025", "River2025!"],
    "unique_id": ["2e008d4415b57d036b51", "d2b796a8-161f-4d0c-b3e5-2c9f8a1b3c92", "987654321"],
    "phone_number": ["949-307-5488", "(212) 555-7890", "+254 712 345 678", "+1-800-555-0199"],
    "national_id": ["128456189092325", "45789-0123-456", "AB123456C", "JQ 12 54 26 7"],
    "swift_bic": ["QWERTUS45ZYX", "BOFAUS3N", "DEUTDEFF", "XPLAAU6RZ"],
    "company_name": ["VerdantBio", "Hartford Construction Group", "MediaPulse", "Lumina Entertainment"],
    "country": ["United States", "Japan", "Russia", "United Kingdom"],
    "license_plate": ["JXK-732", "KTP-9837", "IRB 5721", "D SZ 5814"],
    "tax_id": ["489-32-1765", "16-3189372", "781534867390", "EIN 98-7654321"],
    "employee_id": ["MK4567", "21MKT347Z", "EMP-001234", "SM345"],
    "pin": ["358495", "1634", "248593", "9404"],
    "state": ["Texas", "California", "Gyeonggi", "Krasnodar Krai"],
    "email": ["derez_lester94@icloud.com", "clayton.burke@hotmail.com", "amina.e@sudanlinklogistics.com"],
    "date_time": ["2023-07-31T16:34:56", "2024-08-08T10:21:02", "March 15, 2024 2:30 PM"],
    "api_key": ["a1b2c3d4-e5f6-78g9-h0i1-j2k3l4m5n6o7", "sk-abc123def456"],
    "biometric_identifier": ["BIO-5739126845", "M49283715672", "BIO-782654913"],
    "credit_debit_card": ["4920 1254 5278 9812", "5412 3656 9820 1634", "5123 3587 8301 2745"],
    "coordinate": ["47.6062, -122.3321", "36.7783, -119.4179", "51.207812, 4.429671"],
    "device_identifier": ["a1b2c3d4e5f6g7h8", "IMEI:123456789012345", "490154203237518"],
    "city": ["Houston", "San Diego", "Doha", "Lahore"],
    "postcode": ["77450", "92101", "SW1A 1AA", "50630-100"],
    "bank_routing_number": ["061102356", "801232597", "012745278"],
    "vehicle_identifier": ["WBA4J52K9MJ129456", "VSK5G71F34R000153", "SCF4K3L5J9M212645"],
    "health_plan_beneficiary_number": ["AET-7820-1264-15", "FL123496719", "WA-0003284668"],
    "url": ["https://shopify.com", "https://internal.corp.net/dashboard", "https://bestbuy.com?auth=6589"],
    "ipv4": ["192.168.1.1", "195.150.21.234", "157.200.130.19", "194.126.23.77"],
    "last_name": ["Smith", "Rodriguez", "McKenzie", "Nakamura"],
    "cvv": ["161", "884", "447", "760"],
    "customer_id": ["CUS439012", "SM-19382", "CUST-00012345", "SM-78321"],
    "date": ["07/15/2024", "2023-09-15", "March 15, 2024", "15/07/2024", "March", "2024", "March 2024", "the 15th"],
    "user_name": ["jeffreymoon87", "stacy.flynn", "e.sullivan", "Henry1985"],
    "street_address": ["661 NE Regents Dr", "739 Main St", "4/87 Collins Street", "22 Boulevard Haussmann"],
    "ipv6": ["2001:0db8:85a3:0000:0000:8a2e:0370:7334", "2a02:4d60:1031::85e1:7341:9203:4c56"],
    "account_number": ["FR72-1534-5678-9082-3156-28", "230915-872513", "125456289"],
    "time": ["7:23 AM", "18:30", "18:23:45", "10h30"],
    "age": ["76", "51", "35", "41"],
    "fax_number": ["326-316-9410", "(512) 876-4321", "(212) 555-6789", "+1-800-555-0123"],
    "county": ["Los Angeles County", "Harris County", "Cook County", "Clark County"],
    "gender": ["female", "male", "transgender", "non-binary"],
    "sexuality": ["homosexual", "heterosexual", "gay", "lesbian"],
    "political_view": ["Republican", "Democrat", "Blue Dog Democrat", "Tea Party"],
    "race_ethnicity": ["white", "African-American", "Korean", "Hispanic"],
    "religious_belief": ["Christian", "Protestant", "Church of England", "Buddhist"],
    "language": ["English", "Spanish", "Mandarin", "Tagalog"],
    "blood_type": ["A+", "B+", "O positive", "AB-"],
    "mac_address": ["49:FD:EE:1A:3B:7C", "23:14:B5:67:89:AB", "A9:A5:CC:12:54:56"],
    "http_cookie": ["session_id=abc123xyz", "jwt_token=...; Path=/auth"],
    "employment_status": ["full-time", "part-time", "self-employed", "contractor"],
    "education_level": ["high school", "bachelor's degree", "some college", "graduate level"],
    "university": ["Stanford University", "University of Oxford", "National University of Singapore", "UCLA"],
    "court_name": [
        "U.S. District Court for the Northern District of California",
        "Supreme Court of the United Kingdom",
        "European Court of Human Rights",
        "Los Angeles County Superior Court",
    ],
    "prison_detention_facility": [
        "San Quentin State Prison",
        "Rikers Island Correctional Facility",
        "ADX Florence Supermax Prison",
        "Cook County Jail",
    ],
    "nationality": ["American", "Japanese", "Brazilian", "Nigerian"],
    "degree": ["Bachelor of Science", "Master of Arts", "Doctor of Philosophy", "Juris Doctor", "B.S.", "Ph.D."],
    "field_of_study": ["Computer Science", "Mechanical Engineering", "International Relations", "Public Health"],
    "place_name": ["Brooklyn", "Lake Tahoe", "Silicon Valley", "Downtown Seattle"],
    "landmark": ["Eiffel Tower", "Golden Gate Bridge", "Statue of Liberty", "Big Ben"],
    "organization_name": [
        "World Health Organization",
        "Amnesty International",
        "OpenAI",
        "International Monetary Fund",
    ],
    "monetary_amount": ["$125", "$18,400", "$1.2 million", "€245,000", "200 PLN", "50 EUR", "CAD 36,000", "¥850,000"],
}

DEFAULT_ENTITY_LABELS: list[str] = list(ENTITY_LABEL_EXAMPLES.keys())

# Labels of fixed-taxonomy detectors (OpenAI Privacy Filter, perplexity-ai/PII-Tracer) mapped to Anonymizer labels.
# Applied when additional entity detectors' outputs are combined; a label not listed is kept as reported. A full
# person name maps to first_name: Anonymizer has no full-name label, and the validator may reclassify the span.
DETECTOR_LABEL_MAP: dict[str, str] = {
    "private_person": "first_name",
    "private_email": "email",
    "private_phone": "phone_number",
    "private_address": "street_address",
    "private_url": "url",
    "private_date": "date",
    "secret": "password",
    "other_pii": "unique_id",
}


# ---------------------------------------------------------------------------
# Entity label -> category mapping (rewrite mode only)
#
# Direct/quasi-identifier taxonomy for the default entity labels above.
# Used by EntityClassificationWorkflow (engine/rewrite/entity_classification.py)
# to resolve category locally, without an LLM call, for labels covered here.
# Only labels outside this table (custom user-supplied entity_labels) go
# through the LLM classification fallback.
#
# Values match anonymizer.engine.schemas.EntityCategory ("direct_identifier" /
# "quasi_identifier"); kept as plain strings here to avoid importing the
# schemas package into this zero-dependency constants module.
# ---------------------------------------------------------------------------

DEFAULT_ENTITY_LABEL_CATEGORY: dict[str, str] = {
    # Direct identifiers: uniquely identify an individual (or their account/device) on their own.
    "first_name": "direct_identifier",
    "last_name": "direct_identifier",
    "ssn": "direct_identifier",
    "email": "direct_identifier",
    "phone_number": "direct_identifier",
    "fax_number": "direct_identifier",
    "national_id": "direct_identifier",
    "tax_id": "direct_identifier",
    "account_number": "direct_identifier",
    "medical_record_number": "direct_identifier",
    "certificate_license_number": "direct_identifier",
    "unique_id": "direct_identifier",
    "password": "direct_identifier",
    "api_key": "direct_identifier",
    "biometric_identifier": "direct_identifier",
    "credit_debit_card": "direct_identifier",
    "cvv": "direct_identifier",
    "pin": "direct_identifier",
    "device_identifier": "direct_identifier",
    "mac_address": "direct_identifier",
    "http_cookie": "direct_identifier",
    "vehicle_identifier": "direct_identifier",
    "license_plate": "direct_identifier",
    "health_plan_beneficiary_number": "direct_identifier",
    "employee_id": "direct_identifier",
    "customer_id": "direct_identifier",
    "street_address": "direct_identifier",
    "ipv4": "direct_identifier",
    "ipv6": "direct_identifier",
    "user_name": "direct_identifier",
    "coordinate": "direct_identifier",
    # Quasi-identifiers: narrow identity only in combination with other facts.
    "date_of_birth": "quasi_identifier",
    "occupation": "quasi_identifier",
    "swift_bic": "quasi_identifier",
    "company_name": "quasi_identifier",
    "country": "quasi_identifier",
    "state": "quasi_identifier",
    "date_time": "quasi_identifier",
    "city": "quasi_identifier",
    "postcode": "quasi_identifier",
    "bank_routing_number": "quasi_identifier",
    "url": "quasi_identifier",
    "date": "quasi_identifier",
    "time": "quasi_identifier",
    "age": "quasi_identifier",
    "county": "quasi_identifier",
    "gender": "quasi_identifier",
    "sexuality": "quasi_identifier",
    "political_view": "quasi_identifier",
    "race_ethnicity": "quasi_identifier",
    "religious_belief": "quasi_identifier",
    "language": "quasi_identifier",
    "blood_type": "quasi_identifier",
    "employment_status": "quasi_identifier",
    "education_level": "quasi_identifier",
    "university": "quasi_identifier",
    "court_name": "quasi_identifier",
    "prison_detention_facility": "quasi_identifier",
    "nationality": "quasi_identifier",
    "degree": "quasi_identifier",
    "field_of_study": "quasi_identifier",
    "place_name": "quasi_identifier",
    "landmark": "quasi_identifier",
    "organization_name": "quasi_identifier",
    "monetary_amount": "quasi_identifier",
}

if DEFAULT_ENTITY_LABEL_CATEGORY.keys() != set(DEFAULT_ENTITY_LABELS):
    _missing = set(DEFAULT_ENTITY_LABELS) - DEFAULT_ENTITY_LABEL_CATEGORY.keys()
    _extra = DEFAULT_ENTITY_LABEL_CATEGORY.keys() - set(DEFAULT_ENTITY_LABELS)
    raise ValueError(
        "DEFAULT_ENTITY_LABEL_CATEGORY is out of sync with ENTITY_LABEL_EXAMPLES: "
        f"missing={sorted(_missing)}, extra={sorted(_extra)}"
    )


# ---------------------------------------------------------------------------
# Prompt utilities
# ---------------------------------------------------------------------------


def _jinja(col: str, *, key: str | None = None) -> str:
    """Wrap a DataFrame column name in Jinja2 template syntax for NDD prompts.

    Use this for any DataFrame column reference inside an NDD prompt
    template — it keeps column references grep-able. Local Jinja loop
    variables (e.g. `entity.value` inside `{% for entity in ... %}`) are
    scoped to the prompt and should *not* go through this helper.

    When `key` is given the expression becomes `{{ col['key'] }}`,
    providing a single grep-able call site for nested schema access.
    """
    expr = col if key is None else f"{col}['{key}']"
    return "{{ " + expr + " }}"
