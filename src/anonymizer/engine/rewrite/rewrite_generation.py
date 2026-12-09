# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import re
from bisect import bisect_right
from collections import Counter
from itertools import accumulate
from typing import Any

from data_designer.config import custom_column_generator
from data_designer.config.column_configs import CustomColumnConfig
from data_designer.config.column_types import ColumnConfigT

from anonymizer.config.models import RewriteModelSelection
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.engine.constants import (
    COL_FINAL_ENTITIES,
    COL_FULL_REWRITE,
    COL_REPLACEMENT_APPLICATION,
    COL_REPLACEMENT_MAP,
    COL_REPLACEMENT_MAP_FOR_PROMPT,
    COL_REWRITE_BASELINE_TEXT,
    COL_REWRITE_DISPOSITION_BLOCK,
    COL_REWRITE_REPLACEMENT_READY,
    COL_REWRITE_TAGGED_TEXT,
    COL_REWRITTEN_TEXT,
    COL_SENSITIVITY_DISPOSITION,
    COL_TAG_NOTATION,
    COL_TAGGED_TEXT,
    COL_TEXT,
    _jinja,
)
from anonymizer.engine.detection.postprocess import EntitySpan, build_tagged_text
from anonymizer.engine.edits import Edits
from anonymizer.engine.ndd.model_loader import resolve_model_alias
from anonymizer.engine.ndd.model_response import no_response
from anonymizer.engine.prompt_utils import jinja_literal, substitute_placeholders, user_instructions_section
from anonymizer.engine.replace.strategies import (
    ReplacementEntry,
    _parse_replacements,
    apply_replacements_to_spans,
    replacement_edits,
)
from anonymizer.engine.rewrite.parsers import parse_sensitivity_disposition
from anonymizer.engine.schemas import (
    EntitiesSchema,
    EntitySchema,
    RewriteOutputSchema,
)
from anonymizer.engine.spans import Span, within
from anonymizer.engine.workflow_columns.response.config import ResponseColumnConfig

logger = logging.getLogger("anonymizer.rewrite.generation")


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


def _get_rewrite_prompt(
    privacy_goal: PrivacyGoal, data_summary: str | None = None, instructions: str | None = None
) -> str:
    """Build the full rewrite prompt with XML section headers.

    ``instructions`` is the user's ``Rewrite.instructions``. It goes into the generation and repair prompts only,
    never into the evaluator or the judges, which score the result.
    """
    data_context_section = ""
    if data_summary and data_summary.strip():
        data_context_section = (
            "\n<data_context>\nDataset description: " + jinja_literal(data_summary.strip()) + "\n</data_context>\n"
        )

    prompt = """You are an expert writer. You excel at rewriting, paraphrasing, rewording, and following instructions.

<instructions>
Your task is to rewrite the text below so that it protects the privacy of the entities described,
following the entity protection rules and replacement map provided. The rewrite must read naturally as
plain, fluent text — no tags, brackets, or annotation artifacts.

Apply each protection decision consistently across ALL occurrences of the same entity value.
Do not add justification text or commentary in the output. Only output the rewritten text.
</instructions>

<privacy_goal>
<<PRIVACY_GOAL>>
</privacy_goal>
<<DATA_CONTEXT>><<USER_INSTRUCTIONS>>
<input>
The text below contains inline entity tags marking identified entities.
{% if <<TAG_NOTATION>> == 'bracket' %}Tags use the format [[entity_value|entity_label]]. Remove all [[...]] tags.
{% elif <<TAG_NOTATION>> == 'xml' %}Tags use the format <entity_label>entity_value</entity_label>. Remove all XML entity tags.
{% elif <<TAG_NOTATION>> == 'paren' %}Tags use the format ((SENSITIVE:entity_label|entity_value)). Remove all ((SENSITIVE:...)) tags.
{% elif <<TAG_NOTATION>> == 'sentinel' %}Tags use the format <<SENSITIVE:entity_label>>entity_value<</SENSITIVE:entity_label>>. Remove all <<SENSITIVE:...>> tags.
{% endif %}
The rewritten text must read like normal prose with no tags remaining.

Tagged text:
<<TAGGED_TEXT>>
</input>

<sensitivity_disposition>
Protection decisions for each entity that needs protection:
{% for entity in <<REWRITE_DISPOSITION_BLOCK>> %}
- {{ entity.entity_label }}: "{{ entity.entity_value }}"
  Sensitivity: {{ entity.sensitivity }}
  Protection method: {{ entity.protection_method_suggestion }}
{% endfor %}

Entities NOT listed above may be kept as-is.
</sensitivity_disposition>

{% if <<REPLACEMENT_MAP_COL>>.replacements %}
<replacement_map>
Synthetic replacement values for entities with protection_method "replace":
<<REPLACEMENT_MAP>>
</replacement_map>
{% endif %}
<output_requirements>
Apply each protection method as follows:
- "replace": Substitute the entity value with the corresponding synthetic value from the replacement map.
  Use the synthetic value consistently for every occurrence.
- "generalize": Replace with a broader category or range
  (e.g., a specific city → "a city in the Pacific Northwest", exact age → "in their late 30s").
- "remove": Omit the detail entirely. Rewrite the surrounding sentence so it reads naturally without it.
- "suppress_inference": Modify the text so the attribute cannot be reliably inferred by a motivated reader.

Rules:
1. ALL entity tags (as described above) must be removed. Output must be plain text.
2. Apply changes consistently — the same entity value must be treated the same way everywhere it appears.
3. Entities with protection_method_suggestion="leave_as_is" should be retained verbatim (tags removed only).
4. The rewritten text must flow naturally and preserve the meaning and narrative structure of the original.
5. Do not introduce new identifying details not present in the original.
</output_requirements>"""
    return substitute_placeholders(
        prompt,
        {
            "<<PRIVACY_GOAL>>": jinja_literal(privacy_goal.to_prompt_string()),
            "<<DATA_CONTEXT>>": data_context_section,
            "<<USER_INSTRUCTIONS>>": user_instructions_section(instructions, jinja=True),
            "<<TAG_NOTATION>>": COL_TAG_NOTATION,
            "<<TAGGED_TEXT>>": _jinja(COL_REWRITE_TAGGED_TEXT),
            "<<REWRITE_DISPOSITION_BLOCK>>": COL_REWRITE_DISPOSITION_BLOCK,
            "<<REPLACEMENT_MAP_COL>>": COL_REPLACEMENT_MAP_FOR_PROMPT,
            "<<REPLACEMENT_MAP>>": _jinja(COL_REPLACEMENT_MAP_FOR_PROMPT),
        },
    )


# ---------------------------------------------------------------------------
# Custom column generators (pure Python, no LLM)
# ---------------------------------------------------------------------------


@custom_column_generator(required_columns=[COL_SENSITIVITY_DISPOSITION])
def _format_rewrite_disposition_block(row: dict[str, Any]) -> dict[str, Any]:
    """Pre-filter and serialize protected entities (protection_method_suggestion != "leave_as_is") for the rewrite prompt."""
    if no_response(row.get(COL_SENSITIVITY_DISPOSITION)):
        row[COL_REWRITE_DISPOSITION_BLOCK] = None  # no disposition: the rewrite is not asked for
        return row
    disposition = parse_sensitivity_disposition(row[COL_SENSITIVITY_DISPOSITION])
    block = []
    for e in disposition.sensitivity_disposition:
        if not e.needs_protection:
            continue
        d = e.model_dump(mode="json")
        block.append(
            {
                "entity_label": d["entity_label"],
                "entity_value": d["entity_value"],
                "sensitivity": d["sensitivity"],
                "protection_method_suggestion": d["protection_method_suggestion"],
            }
        )
    row[COL_REWRITE_DISPOSITION_BLOCK] = block
    return row


@custom_column_generator(required_columns=[COL_REPLACEMENT_MAP, COL_REWRITE_DISPOSITION_BLOCK])
def _filter_replacement_map_for_prompt(row: dict[str, Any]) -> dict[str, Any]:
    """Keep only replacement entries for entities with protection_method_suggestion='replace'."""
    disposition_block: list[dict] = row.get(COL_REWRITE_DISPOSITION_BLOCK) or []
    replace_pairs = {
        (str(e.get("entity_value", "")), str(e.get("entity_label", "")))
        for e in disposition_block
        if e.get("protection_method_suggestion") == "replace"
    }
    raw_map = row.get(COL_REPLACEMENT_MAP)
    if raw_map is None:
        if replace_pairs:
            logger.warning(
                "COL_REPLACEMENT_MAP is None but entities require replacement; prompt will have no replacements."
            )
        row[COL_REPLACEMENT_MAP_FOR_PROMPT] = {"replacements": []}
        return row
    filtered = [
        {"original": replacement.original, "label": replacement.label, "synthetic": replacement.synthetic}
        for replacement in _parse_replacements(raw_map)
        if (replacement.original, replacement.label) in replace_pairs
    ]
    row[COL_REPLACEMENT_MAP_FOR_PROMPT] = {"replacements": filtered}
    return row


@custom_column_generator(
    required_columns=[
        COL_TEXT,
        COL_FINAL_ENTITIES,
        COL_REPLACEMENT_MAP,
        COL_REWRITE_DISPOSITION_BLOCK,
        COL_TAG_NOTATION,
        COL_TAGGED_TEXT,
    ],
    side_effect_columns=[
        COL_REPLACEMENT_APPLICATION,
        COL_REWRITE_REPLACEMENT_READY,
        COL_REWRITE_BASELINE_TEXT,
    ],
)
def _prepare_rewrite_tagged_text(row: dict[str, Any]) -> dict[str, Any]:
    """Apply strict, label-aware replacements before the LLM sees rewrite input."""
    entities = EntitiesSchema.from_raw(row.get(COL_FINAL_ENTITIES, {}))
    replace_pairs = _replace_pairs(row.get(COL_REWRITE_DISPOSITION_BLOCK, []))
    target_entities = EntitiesSchema(entities=[e for e in entities.entities if (e.value, e.label) in replace_pairs])
    replacements = _parse_replacements(row.get(COL_REPLACEMENT_MAP))
    text = str(row.get(COL_TEXT, ""))
    baseline, application = apply_replacements_to_spans(text, target_entities, replacements, allow_value_fallback=False)
    metrics: dict[str, Any] = application.to_metrics()
    row[COL_REPLACEMENT_APPLICATION] = metrics
    admitted_pairs = {(entity.value, entity.label) for entity in target_entities.entities}
    placed = None
    # Ready when every entity to replace has a substitute. Of two overlapping ones the earlier, and at one start the
    # outer, stands (replacement_edits); the other is skipped as Replace skips it, and the substitute that stands
    # covers it. On Anonymizer's paths a straddling pair never gets here: the detect step fails its record. A value to
    # replace with no span of its own (one the fold put inside an outer span) is covered only when every occurrence
    # of it lies inside a substitute; otherwise the row is not ready and the replacement check reads the output.
    unique = _unique_replacements(replacements)
    if all(_has_substitute(text, e, unique) for e in target_entities.entities):
        substitutes, _ = replacement_edits(
            text,
            tuple((e.start_position, e.end_position, e.value, e.label) for e in target_entities.entities),
            replacements,
            allow_value_fallback=False,
        )
        if all(_within_substitutes(text, value, substitutes) for value, _ in replace_pairs - admitted_pairs):
            placed = _placed_entities(text, entities, replace_pairs, substitutes)
    row[COL_REWRITE_REPLACEMENT_READY] = placed is not None
    if placed is None:
        # Use the original tagged text so the rewrite can protect unresolved entities;
        # retain the readiness flag for diagnostics and human review.
        row[COL_REWRITE_TAGGED_TEXT] = row.get(COL_TAGGED_TEXT, "")
        row[COL_REWRITE_BASELINE_TEXT] = None
        return row
    row[COL_REWRITE_BASELINE_TEXT] = baseline
    row[COL_REWRITE_TAGGED_TEXT] = build_tagged_text(
        baseline, placed, notation=str(row.get(COL_TAG_NOTATION, "bracket"))
    )
    return row


def _replace_pairs(disposition_block: object) -> set[tuple[str, str]]:
    if not isinstance(disposition_block, list):
        return set()
    return {
        (str(item.get("entity_value", "")), str(item.get("entity_label", "")))
        for item in disposition_block
        if isinstance(item, dict) and item.get("protection_method_suggestion") == "replace"
    }


def _has_substitute(text: str, entity: EntitySchema, unique: dict[tuple[str, str], str]) -> bool:
    """Whether replacement can apply to ``entity``: its range is a non-empty range of ``text`` holding its value, and
    its value and label have exactly one substitute in ``unique`` (from ``_unique_replacements``)."""
    span = entity.span_in(text)
    return span is not None and text[span.slice] == entity.value and (entity.value, entity.label) in unique


def _within_substitutes(text: str, value: str, substitutes: Edits) -> bool:
    """Whether ``value`` occurs in ``text`` and every occurrence lies inside one of ``substitutes``."""
    starts = [match.start() for match in re.finditer(re.escape(value), text)] if value else []
    return bool(starts) and all(
        any(edit.span.start <= start and start + len(value) <= edit.span.end for edit in substitutes)
        for start in starts
    )


def _placed_entities(
    text: str,
    entities: EntitiesSchema,
    replace_pairs: set[tuple[str, str]],
    substitutes: Edits,
) -> list[EntitySpan]:
    """Each entity's span in the baseline text: a replaced entity at its substitute, the others at their own text.

    ``substitutes`` are the edits the baseline applied, so they always stand. Every other entity, a replaced entity
    that a substitute overlapping it displaced included, is placed by moving its ends past the substitutes before it:
    one that holds a substitute whole spans it, and one with an end inside a substitute gets no tag, since the baseline
    no longer holds its text. Where tags still overlap, ``build_tagged_text`` keeps one. An entity whose range is not
    in ``text`` gets no tag; an empty range stays an insertion, as in tagged text.
    """
    applied = Counter((edit.span, edit.label) for edit in substitutes)
    others: list[tuple[EntitySchema, Span]] = []
    for entity, span in within(len(text), entities.entities):
        if (entity.value, entity.label) in replace_pairs and applied[(span, entity.label)] > 0:
            applied[(span, entity.label)] -= 1  # this entity is the substitute's own
        else:
            others.append((entity, span))
    baseline = substitutes.apply()
    ends = [edit.span.end for edit in substitutes]
    shifts = list(accumulate((len(edit.replacement) - edit.span.length for edit in substitutes), initial=0))

    def moved(position: int) -> int | None:
        """``position`` in the baseline; ``None`` inside a substitute."""
        before = bisect_right(ends, position)  # the substitutes that end at or before it
        if before < len(ends) and substitutes[before].span.start < position:
            return None
        return position + shifts[before]

    placed = [EntitySpan("", e.replacement, e.label, e.span.start, e.span.end, 0.0, "") for e in substitutes.applied()]
    for entity, span in others:
        start, end = moved(span.start), moved(span.end)
        if start is not None and end is not None:
            placed.append(EntitySpan("", baseline[start:end], entity.label, start, end, 0.0, ""))
    return placed


def _unique_replacements(replacements: list[ReplacementEntry]) -> dict[tuple[str, str], str]:
    grouped: dict[tuple[str, str], set[str]] = {}
    for replacement in replacements:
        grouped.setdefault((replacement.original, replacement.label), set()).add(replacement.synthetic)
    return {key: next(iter(values)) for key, values in grouped.items() if len(values) == 1}


@custom_column_generator(required_columns=[COL_FULL_REWRITE, COL_REWRITE_REPLACEMENT_READY])
def _extract_rewritten_text(row: dict[str, Any]) -> dict[str, Any]:
    """Extract rewritten_text from the LLM structured output.

    Sets ``COL_REWRITTEN_TEXT`` to ``None`` on failure or blank output, so the
    run's evaluation, repair and human-review flagging treat the rewrite as
    missing. ``Anonymizer.evaluate()``'s final judge still renders it as text.
    """
    if not row.get(COL_REWRITE_REPLACEMENT_READY, True):
        logger.warning("Required rewrite replacement was unavailable; retaining generated rewrite for evaluation.")
    if no_response(row.get(COL_FULL_REWRITE)):
        row[COL_REWRITTEN_TEXT] = None  # the response column has already logged why
        return row
    try:
        full_rewrite = row[COL_FULL_REWRITE]
        if hasattr(full_rewrite, "model_dump"):
            full_rewrite = full_rewrite.model_dump(mode="python")
        text = str(full_rewrite["rewritten_text"])
        if not text.strip():
            logger.warning("LLM returned blank rewritten_text; marking as unavailable.")
            row[COL_REWRITTEN_TEXT] = None
        else:
            row[COL_REWRITTEN_TEXT] = text
    except Exception:
        logger.warning("Failed to extract rewritten_text from COL_FULL_REWRITE; marking as unavailable.")
        row[COL_REWRITTEN_TEXT] = None
    return row


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------


class RewriteGenerationWorkflow:
    """Column factory for the rewrite generation step.

    Returns column configs for disposition-block formatting,
    replacement-map filtering, LLM rewrite, and text extraction.
    The orchestrator (``RewriteWorkflow``) collects these alongside
    domain/disposition/QA columns for a single adapter call.
    """

    def columns(
        self,
        *,
        selected_models: RewriteModelSelection,
        privacy_goal: PrivacyGoal,
        data_summary: str | None = None,
        instructions: str | None = None,
    ) -> list[ColumnConfigT]:
        rewriter_alias = resolve_model_alias("rewriter", selected_models)
        return [
            CustomColumnConfig(
                name=COL_REWRITE_DISPOSITION_BLOCK,
                generator_function=_format_rewrite_disposition_block,
            ),
            CustomColumnConfig(
                name=COL_REPLACEMENT_MAP_FOR_PROMPT,
                generator_function=_filter_replacement_map_for_prompt,
            ),
            CustomColumnConfig(
                name=COL_REWRITE_TAGGED_TEXT,
                generator_function=_prepare_rewrite_tagged_text,
            ),
            # A rewrite response that never parses keeps the row with no rewritten text, which is never released.
            ResponseColumnConfig(
                name=COL_FULL_REWRITE,
                prompt=_get_rewrite_prompt(privacy_goal, data_summary, instructions),
                model_alias=rewriter_alias,
                output_format=RewriteOutputSchema,
                ask_only_if=[COL_REWRITE_DISPOSITION_BLOCK],
            ),
            CustomColumnConfig(
                name=COL_REWRITTEN_TEXT,
                generator_function=_extract_rewritten_text,
            ),
        ]
