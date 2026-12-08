# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import Counter
from typing import Any

from anonymizer.measurement._coerce import _coerce_bool, _coerce_float


def _rewrite_record_fields(row: Any, *, columns: set[str]) -> dict[str, Any]:
    from anonymizer.engine.constants import (
        COL_ANY_HIGH_LEAKED,
        COL_LEAKAGE_MASS,
        COL_NEEDS_HUMAN_REVIEW,
        COL_NEEDS_REPAIR,
        COL_UTILITY_SCORE,
        COL_WEIGHTED_LEAKAGE_RATE,
    )

    return {
        "utility_score": _coerce_float(row.get(COL_UTILITY_SCORE)) if COL_UTILITY_SCORE in columns else None,
        "leakage_mass": _coerce_float(row.get(COL_LEAKAGE_MASS)) if COL_LEAKAGE_MASS in columns else None,
        "weighted_leakage_rate": (
            _coerce_float(row.get(COL_WEIGHTED_LEAKAGE_RATE)) if COL_WEIGHTED_LEAKAGE_RATE in columns else None
        ),
        "any_high_leaked": _coerce_bool(row.get(COL_ANY_HIGH_LEAKED)) if COL_ANY_HIGH_LEAKED in columns else None,
        "needs_human_review": (
            _coerce_bool(row.get(COL_NEEDS_HUMAN_REVIEW)) if COL_NEEDS_HUMAN_REVIEW in columns else None
        ),
        "needs_repair": _coerce_bool(row.get(COL_NEEDS_REPAIR)) if COL_NEEDS_REPAIR in columns else None,
    }


def _original_value_leak_record_fields(
    row: Any,
    *,
    columns: set[str],
    final_entities: list[dict[str, Any]],
) -> dict[str, Any]:
    output_column = _output_text_column(columns)
    if output_column is None:
        return {
            "original_value_leak_unique_value_count": None,
            "original_value_leak_source_entity_occurrence_count": None,
            "original_value_leak_source_entity_occurrence_label_counts": {},
        }
    output_text = str(row.get(output_column, ""))
    leaking = _values_in_output(
        output_text, {str(entity.get("value")) for entity in final_entities if entity.get("value")}
    )
    leaked = [entity for entity in final_entities if entity.get("value") and str(entity.get("value")) in leaking]
    return {
        # v2 names make the two cardinalities explicit. Label counts are source
        # occurrence counts, so repeated spans remain visible.
        "original_value_leak_unique_value_count": len({str(entity["value"]) for entity in leaked}),
        "original_value_leak_source_entity_occurrence_count": len(leaked),
        "original_value_leak_source_entity_occurrence_label_counts": dict(
            sorted(Counter(str(entity.get("label") or "") for entity in leaked if entity.get("label")).items())
        ),
    }


def _output_contains_original_value(output_text: str, value: str) -> bool:
    """Whether ``value`` occurs in ``output_text`` (``_values_in_output`` for one value)."""
    return value in _values_in_output(output_text, {value})


def _values_in_output(output_text: str, values: set[str]) -> set[str]:
    """The ``values`` that occur in ``output_text`` as whole words under the matcher's ``MatchMode.FOLDED`` rule.

    The leak count is an audit, so it uses the rule the matching contract (``engine/value_matching.py``) gives to
    audits and advisories, as ``AnonymizerResult.leftovers()`` does: case, accents and invisible format characters are
    folded. The output is folded once and every judged value matched in one call. A value the matcher cannot judge (a
    one-character key in an unspaced script) counts when it occurs at all.
    """
    from anonymizer.engine.value_matching import MatchMode, matcher

    rule = matcher(MatchMode.FOLDED)
    judged = {value for value in values if value and rule.judges(value)}
    found = rule.match(judged, "", output_text) if judged else {}
    present: set[str] = set()
    for value in values:
        if value in judged:
            hit = found.get(rule.key(value))
            if hit is not None and hit.output:
                present.add(value)
        elif value and value in output_text:
            present.add(value)
    return present


def _output_text_column(columns: set[str]) -> str | None:
    from anonymizer.engine.constants import COL_REPLACED_TEXT, COL_REWRITTEN_TEXT

    if COL_REPLACED_TEXT in columns:
        return COL_REPLACED_TEXT
    if COL_REWRITTEN_TEXT in columns:
        return COL_REWRITTEN_TEXT
    return None
