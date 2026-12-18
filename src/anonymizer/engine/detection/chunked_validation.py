# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chunked LLM validation for the entity detection pipeline.

Partition a row's validation candidates into chunks, build a small tagged
excerpt around each chunk, render the validation prompt per chunk, and
dispatch each chunk to an alias selected round-robin from a configured
validator pool. Each response is bound to its request inventory and written to
``COL_VALIDATION_INVENTORIES`` and ``COL_VALIDATION_DECISIONS`` for admission.

Plugin columns call :func:`chunked_validate_row_async` directly.

Failure contract. Each chunk attempts its round-robin primary first and
fails over sequentially to the rest of the pool; a chunk only fails when
every pool member has raised. The first failing chunk re-raises out of
the generator, DataDesigner drops the row, and
``NddAdapter.run_workflow`` source-position accounting surfaces it as a ``FailedRecord``.
Raw text never silently leaks through as unscrubbed output.

Concurrency. Async plugin execution dispatches chunks with ``asyncio.gather``
and ``facade.agenerate()``. Per-alias concurrency is
enforced downstream by DataDesigner's request-admission layer, so the optional
row-level cap only bounds local fan-out pressure.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import count
from typing import Any

from data_designer.engine.models.recipes.response_recipes import PydanticResponseRecipe
from jinja2 import BaseLoader, Environment, StrictUndefined
from pydantic import BaseModel, Field

from anonymizer.config.entity_labels import normalize_entity_label
from anonymizer.engine.constants import (
    COL_TAG_NOTATION,
    COL_TEXT,
    COL_VALIDATION_DECISIONS,
    COL_VALIDATION_INVENTORIES,
    COL_VALIDATION_SKELETON,
)
from anonymizer.engine.detection.admission import find_duplicate_assigned_aliases
from anonymizer.engine.detection.backend import load_seed_detection_results
from anonymizer.engine.detection.postprocess import (
    EntitySpan,
    TagNotation,
    build_tagged_text,
    conflict_group_ids,
    group_marker,
    group_overlapping_spans,
)
from anonymizer.engine.schemas import (
    AdmissionRoute,
    DetectionResult,
    DetectionResultBatch,
    EffectiveLabelPolicy,
    Observation,
    RawValidationDecisionsSchema,
    SourceView,
    ValidationInventoryEntry,
    ValidationRequestDecisionSet,
    ValidationRequestDecisionSets,
    ValidationRequestInventory,
)
from anonymizer.engine.spans import Span

logger = logging.getLogger("anonymizer.detection.chunked_validation")

# Prompt variable only; its request-specific excerpt is never stored as a row column.
VALIDATION_EXCERPT_VAR = "_seed_tagged_text"


class _SemanticValidationResponseError(RuntimeError):
    """A parsed response violates its dispatched request inventory."""


# Jinja2 environment used to render the per-chunk validation prompt.
# The template mirrors the production prompt exactly: we substitute the same
# placeholders (``_seed_tagged_text``, ``_validation_skeleton``,
# ``_tag_notation``) but with per-chunk values.
_PROMPT_ENV = Environment(
    loader=BaseLoader(),
    autoescape=False,
    undefined=StrictUndefined,
    keep_trailing_newline=True,
)


@functools.lru_cache(maxsize=4)
def _compile_template(template: str) -> Any:
    """Return a compiled Jinja2 template, cached by source string."""
    return _PROMPT_ENV.from_string(template)


class ChunkedValidationParams(BaseModel):
    """Parameters for :func:`chunked_validate_row_async`.

    Attributes:
        pool: Ordered list of validator model aliases. Chunk ``i`` is dispatched
            to ``pool[i % len(pool)]`` as its primary; on any terminal exception
            from that alias the chunk fails over through the rest of the pool
            (starting from the next position, wrapping around). Must be
            non-empty and every alias must be present in the model registry.
        max_entities_per_call: Target upper bound on candidates per chunk.
            An overlapping conflict group larger than this is sent alone,
            intact, with a warning.
        excerpt_window_chars: Chars of surrounding raw text included in each
            chunk's excerpt on either side of the chunk span.
        max_parallel_chunks: Optional row-local cap on concurrently dispatched
            chunks. Plugin generators derive a default cap from validator model
            capacity.
        max_conversation_restarts: Full conversation restarts allowed per alias.
        max_correction_steps: Correction rounds allowed per conversation.
        single_chunk_full_text: If True, a row with one validation chunk sees
            the full tagged document. If False, even a single chunk uses the
            excerpt window. The default preserves production parity with the
            pre-chunking validation path; benchmarks may disable it to probe
            compact validation prompts.
        prompt_template: Jinja2 source for the validation prompt (with
            ``_seed_tagged_text``, ``_validation_skeleton``, ``_tag_notation``
            placeholders). Typically produced by ``_get_validation_prompt``.
        system_prompt: Optional system prompt forwarded to each chunk call.

    ``prompt_template`` and ``system_prompt`` are marked ``repr=False`` because
    DataDesigner's pre-generation logger f-strings this model
    (``generator_params: {params}``) and our validation prompt is multi-kB of
    entity rules; a non-trivial system prompt would compound that. Hiding
    them from ``__str__``/``__repr__`` keeps setup logs readable without
    touching serialization — ``model_dump()`` still carries both, so the
    generator receives them unchanged.
    """

    pool: list[str] = Field(min_length=1)
    max_entities_per_call: int = Field(gt=0)
    excerpt_window_chars: int = Field(gt=0)
    max_parallel_chunks: int | None = Field(default=None, gt=0)
    max_conversation_restarts: int = Field(default=0, ge=0)
    max_correction_steps: int = Field(default=0, ge=0)
    single_chunk_full_text: bool = True
    prompt_template: str = Field(repr=False)
    system_prompt: str | None = Field(default=None, repr=False)
    allowed_entity_labels: list[str] | None = None
    excluded_entity_labels: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class _PreparedValidationRequest:
    inventory: ValidationRequestInventory
    prompt: str


# ---------------------------------------------------------------------------
# Pure helpers (no DataDesigner, no LLM). Tested directly.
# ---------------------------------------------------------------------------


def render_chunk_prompt(
    *,
    template: str,
    excerpt: str,
    skeleton: dict[str, Any],
    notation: TagNotation,
) -> str:
    """Render the validation prompt for a single chunk via Jinja2.

    The template and context match the production ``LLMStructuredColumnConfig``
    call: dicts are rendered with Python ``str()`` (Jinja2 default), which is
    how the existing prompt has always served ``{{ _validation_skeleton }}``.
    """
    compiled = _compile_template(template)
    return compiled.render(
        **{
            VALIDATION_EXCERPT_VAR: excerpt,
            COL_VALIDATION_SKELETON: skeleton,
            COL_TAG_NOTATION: notation.value,
        }
    )


def build_validation_conflict_groups(
    observations: Sequence[Observation],
) -> list[tuple[Observation, ...]]:
    """Build source-ordered connected components of overlapping observations."""
    ordered = sorted(
        (observation for observation in observations if observation.admission_route is AdmissionRoute.llm_validation),
        key=lambda item: (
            item.start_position,
            item.end_position,
            normalize_entity_label(item.label),
            item.detection_result_id,
            item.observation_id,
        ),
    )
    return group_overlapping_spans(ordered, span=lambda observation: observation.span)


def chunk_validation_conflict_groups(
    groups: Sequence[tuple[Observation, ...]],
    max_entities_per_call: int,
) -> list[list[tuple[Observation, ...]]]:
    """Pack whole conflict groups, sending an oversized group alone with a warning."""
    chunks: list[list[tuple[Observation, ...]]] = []
    current: list[tuple[Observation, ...]] = []
    current_size = 0
    for group in groups:
        group_size = len(group)
        if group_size > max_entities_per_call:
            if current:
                chunks.append(current)
                current = []
                current_size = 0
            logger.warning(
                "Validation conflict group has %d candidates, exceeding the configured target %d; "
                "sending the group alone to keep overlapping alternatives together",
                group_size,
                max_entities_per_call,
            )
            chunks.append([group])
            continue
        if current and current_size + group_size > max_entities_per_call:
            chunks.append(current)
            current = []
            current_size = 0
        current.append(group)
        current_size += group_size
    if current:
        chunks.append(current)
    return chunks


def build_inventory_entries(
    chunk: Sequence[tuple[Observation, ...]],
) -> tuple[list[str | None], list[ValidationInventoryEntry]]:
    """One request's inventory entries, with request-local aliases ``c1..``, and each group's conflict group ID
    (None for a group of one). Shared by the LLM validator and a caller's validator."""
    aliases = (f"c{n}" for n in count(1))
    group_ids = conflict_group_ids()
    conflict_ids: list[str | None] = []
    entries: list[ValidationInventoryEntry] = []
    for group in chunk:
        conflict_group_id = next(group_ids) if len(group) > 1 else None
        conflict_ids.append(conflict_group_id)
        entries.extend(
            ValidationInventoryEntry(
                alias=next(aliases),
                conflict_group_id=conflict_group_id,
                observation_ref=observation.ref,
                value=observation.value,
                label=observation.label,
                start_position=observation.start_position,
                end_position=observation.end_position,
            )
            for observation in group
        )
    return conflict_ids, entries


def prepare_validation_requests(
    *,
    detection_result: DetectionResult | DetectionResultBatch,
    canonical_text: str,
    max_entities_per_call: int,
    excerpt_window_chars: int,
    single_chunk_full_text: bool,
    notation: TagNotation,
    prompt_template: str,
    effective_label_policy: EffectiveLabelPolicy,
) -> list[_PreparedValidationRequest]:
    """Create immutable request inventories and conflict-aware prompts.

    Only observations assigned to the request are tagged. Neighboring
    observations in its source excerpt remain plain text without label hints.
    Prompt offsets are relative to the untagged excerpt; inventory offsets
    remain canonical source positions.
    """
    groups = build_validation_conflict_groups(detection_result.observations)
    chunks = chunk_validation_conflict_groups(groups, max_entities_per_call)
    prepared: list[_PreparedValidationRequest] = []
    view = detection_result.source_view.span
    for request_index, chunk in enumerate(chunks, start=1):
        if len(chunks) == 1 and single_chunk_full_text:
            context = view
        else:
            covered = Span.cover(observation.span for group in chunk for observation in group)
            context = Span(
                max(view.start, covered.start - excerpt_window_chars),
                min(view.end, covered.end + excerpt_window_chars),
            )

        conflict_ids, entries = build_inventory_entries(chunk)
        prompt_markers: list[EntitySpan] = []
        for group, conflict_group_id in zip(chunk, conflict_ids, strict=True):
            if conflict_group_id is None:
                observation = group[0]
                marker = observation.span.shifted(-context.start)
                prompt_markers.append(
                    EntitySpan(
                        entity_id=observation.observation_id,
                        value=observation.value,
                        label=observation.label,
                        start_position=marker.start,
                        end_position=marker.end,
                        score=observation.native_score or 0.0,
                        source="validation_prompt",
                    )
                )
            else:
                spans = (observation.span for observation in group)
                prompt_markers.append(
                    group_marker(
                        conflict_group_id, canonical_text, spans, source="validation_prompt", offset=context.start
                    )
                )

        context_view = SourceView(
            source_text_ref=detection_result.source_view.source_text_ref,
            start_position=context.start,
            end_position=context.end,
        )
        source_context = canonical_text[context.slice]
        inventory = ValidationRequestInventory(
            request_id=f"validation-request-{request_index}",
            source_text_ref=detection_result.source_view.source_text_ref,
            context_view=context_view,
            source_context=source_context,
            effective_label_policy=effective_label_policy,
            entries=tuple(entries),
        )
        tagged_context = build_tagged_text(
            source_context,
            prompt_markers,
            notation=notation,
        )
        skeleton = {
            "decisions": [
                {
                    "id": entry.alias,
                    "conflict_group_id": entry.conflict_group_id,
                    "value": entry.value,
                    "label": entry.label,
                    "start_position": entry.start_position - context.start,
                    "end_position": entry.end_position - context.start,
                    "decision": None,
                    "proposed_label": None,
                    "reason": None,
                }
                for entry in inventory.entries
            ]
        }
        prepared.append(
            _PreparedValidationRequest(
                inventory=inventory,
                prompt=render_chunk_prompt(
                    template=prompt_template,
                    excerpt=tagged_context,
                    skeleton=skeleton,
                    notation=notation,
                ),
            )
        )
    return prepared


def serialize_inventory_decisions(
    chunk_results: list[RawValidationDecisionsSchema],
    requests: list[_PreparedValidationRequest],
) -> dict[str, Any]:
    """Bind every parsed response to the immutable request that authorized it."""
    return ValidationRequestDecisionSets(
        responses=tuple(
            ValidationRequestDecisionSet(
                request_id=request.inventory.request_id,
                decisions=tuple(result.decisions),
            )
            for result, request in zip(chunk_results, requests, strict=True)
        )
    ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# Chunk dispatch. Testable by passing fake ``models``.
# ---------------------------------------------------------------------------


async def _dispatch_chunk_async(
    *,
    facades: list[tuple[str, Any]],
    prompt: str,
    system_prompt: str | None,
    chunk_index: int,
    max_conversation_restarts: int,
    max_correction_steps: int,
    assigned_aliases: tuple[str, ...],
) -> RawValidationDecisionsSchema:
    """Dispatch a chunk with sequential failover through the validator pool.

    A one-member pool gets two attempts on its member; the second runs only when the
    first response repeats assigned aliases. A larger pool gets one attempt per member,
    in pool order. Any other failure moves to the next member, and the last failure
    is raised.
    """
    if not facades:
        raise RuntimeError(
            "_dispatch_chunk_async was called with an empty facades list; "
            "this violates the caller contract (a non-empty validator pool)."
        )
    recipe = PydanticResponseRecipe(data_type=RawValidationDecisionsSchema)
    final_prompt = recipe.apply_recipe_to_user_prompt(prompt)
    final_system = recipe.apply_recipe_to_system_prompt(system_prompt)

    # Each attempt: (facade, retry the same member on duplicate aliases, pool members left after it).
    if len(facades) == 1:
        only = facades[0][1]
        attempts = [(only, True, 0), (only, False, 0)]
    else:
        attempts = [(facade, False, len(facades) - index - 1) for index, (_, facade) in enumerate(facades)]

    for attempt_index, (facade, retry_on_duplicates, remaining) in enumerate(attempts):
        try:
            output, _ = await facade.agenerate(
                prompt=final_prompt,
                parser=recipe.parse,
                system_prompt=final_system,
                purpose=f"entity-validation-chunk-{chunk_index}-attempt-{attempt_index}",
                max_conversation_restarts=max_conversation_restarts,
                max_correction_steps=max_correction_steps,
            )
        except Exception as exc:
            failure = exc
        else:
            duplicate_aliases = find_duplicate_assigned_aliases(
                decisions=output.decisions,
                assigned_aliases=assigned_aliases,
            )
            if not duplicate_aliases:
                if attempt_index > 0:
                    logger.info(
                        "validator chunk %d: recovered after %d prior attempt(s)",
                        chunk_index,
                        attempt_index,
                    )
                return output
            failure = _SemanticValidationResponseError(
                f"validator response contains duplicate assigned aliases {duplicate_aliases}"
            )
            if retry_on_duplicates:
                logger.warning(
                    "validator chunk %d: response repeated assigned aliases; retrying same request",
                    chunk_index,
                )
                continue
        if remaining == 0:
            break
        logger.warning(
            "validator chunk %d: request failed; failing over to next pool member (%d remaining)",
            chunk_index,
            remaining,
        )
    logger.error(
        "validator chunk %d: request failed; pool exhausted — row will be dropped",
        chunk_index,
    )
    raise failure


def _build_lifecycle_dispatch_kwargs(
    row: dict[str, Any],
    params: ChunkedValidationParams,
    models: dict[str, Any],
) -> tuple[list[_PreparedValidationRequest], list[dict[str, Any]]]:
    missing_aliases = [alias for alias in params.pool if alias not in models]
    if missing_aliases:
        raise KeyError(
            f"Validator pool aliases {missing_aliases} not present in models dict. "
            "Ensure the configured validation pool matches the available models."
        )

    text = str(row.get(COL_TEXT, ""))
    detection_result = load_seed_detection_results(row)
    notation_raw = row.get(COL_TAG_NOTATION) or TagNotation.sentinel.value
    notation = TagNotation(str(notation_raw))
    requests = prepare_validation_requests(
        detection_result=detection_result,
        canonical_text=text,
        max_entities_per_call=params.max_entities_per_call,
        excerpt_window_chars=params.excerpt_window_chars,
        single_chunk_full_text=params.single_chunk_full_text,
        notation=notation,
        prompt_template=params.prompt_template,
        effective_label_policy=EffectiveLabelPolicy.from_labels(
            allowed_labels=params.allowed_entity_labels,
            excluded_labels=params.excluded_entity_labels,
        ),
    )

    dispatch_kwargs_per_chunk: list[dict[str, Any]] = []
    for chunk_index, request in enumerate(requests):
        start = chunk_index % len(params.pool)
        rotated_aliases = [params.pool[(start + offset) % len(params.pool)] for offset in range(len(params.pool))]
        dispatch_kwargs_per_chunk.append(
            {
                "facades": [(alias, models[alias]) for alias in rotated_aliases],
                "prompt": request.prompt,
                "system_prompt": params.system_prompt,
                "chunk_index": chunk_index,
                "max_conversation_restarts": params.max_conversation_restarts,
                "max_correction_steps": params.max_correction_steps,
                "assigned_aliases": tuple(entry.alias for entry in request.inventory.entries),
            }
        )
    return requests, dispatch_kwargs_per_chunk


def _chunk_worker_count(params: ChunkedValidationParams, chunk_count: int) -> int:
    if chunk_count == 0:
        return 0
    if params.max_parallel_chunks is None:
        return chunk_count
    return min(chunk_count, params.max_parallel_chunks)


async def _bounded_dispatch_chunk_async(
    semaphore: asyncio.Semaphore,
    failed: asyncio.Event,
    kwargs: dict[str, Any],
) -> RawValidationDecisionsSchema:
    """One chunk once a slot is free; a chunk still queued when another has failed is cancelled unsent, since the row
    is dropped anyway (an invalid key, say, would fail every request)."""
    async with semaphore:
        if failed.is_set():
            raise asyncio.CancelledError
        try:
            return await _dispatch_chunk_async(**kwargs)
        except BaseException:
            failed.set()
            raise


async def chunked_validate_row_async(
    row: dict[str, Any],
    params: ChunkedValidationParams,
    models: dict[str, Any],
) -> dict[str, Any]:
    """Async-native chunked validation for plugin column generators."""
    requests, dispatch_kwargs_per_chunk = _build_lifecycle_dispatch_kwargs(row, params, models)
    if not dispatch_kwargs_per_chunk:
        chunk_results: list[RawValidationDecisionsSchema] = []
    else:
        semaphore = asyncio.Semaphore(_chunk_worker_count(params, len(dispatch_kwargs_per_chunk)))
        failed = asyncio.Event()
        tasks = [
            asyncio.create_task(_bounded_dispatch_chunk_async(semaphore, failed, kwargs))
            for kwargs in dispatch_kwargs_per_chunk
        ]
        try:
            chunk_results = await asyncio.gather(*tasks)
        except BaseException:
            # gather may report the first failed chunk while siblings still use
            # DD clients. Wait for them before releasing the row.
            drained = asyncio.gather(*tasks, return_exceptions=True)
            while not drained.done():
                try:
                    await asyncio.shield(drained)
                except asyncio.CancelledError:
                    continue
            raise

    row[COL_VALIDATION_INVENTORIES] = [request.inventory.model_dump(mode="json") for request in requests]
    row[COL_VALIDATION_DECISIONS] = serialize_inventory_decisions(chunk_results, requests)
    return row
