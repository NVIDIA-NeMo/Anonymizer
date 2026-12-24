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
every pool member has raised. A lone validator retries a failed chunk once
unless the request was refused. The first failing chunk re-raises out of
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
from dataclasses import dataclass, field
from itertools import count
from typing import Any

from data_designer.engine.models.errors import (
    ModelAuthenticationError,
    ModelBadRequestError,
    ModelContextWindowExceededError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelQuotaExceededError,
    ModelRequestRejectedError,
    ModelUnprocessableEntityError,
    ModelUnsupportedCapabilityError,
    ModelUnsupportedParamsError,
)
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
from anonymizer.engine.detection.admission import seed_twins
from anonymizer.engine.detection.backend import load_seed_detection_results
from anonymizer.engine.detection.postprocess import (
    EntitySpan,
    TagNotation,
    build_tagged_text,
    conflict_group_ids,
    group_marker,
    group_overlapping_spans,
)
from anonymizer.engine.ndd.context_budget import PreparedAttempt, guarded_agenerate, prepare_attempt, reject_oversize
from anonymizer.engine.prompt_utils import estimate_prompt_tokens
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

VALIDATOR_PROMPT_TOKEN_BUDGET = 15_640
"""Estimated tokens (:func:`estimate_prompt_tokens`) one validator request may carry as sent, with the response-schema
instructions and any system prompt; a request over it is split. Sized for a 32,768-token window that reserves 16,384
tokens for the reply, with a 5% margin on the measured English prompts: at the worst measured ratio of reported to
estimated tokens (0.995), 15,640 estimated tokens are at most 15,565 real ones, 95% of 16,384. Of the 106 measured
English requests (48 distinct prompts), 3 are over it (one 100-candidate prompt, estimated at 15,818) and split. Text
that is mostly digits is the measured exception (see :func:`estimate_prompt_tokens`)."""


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
            chunk's excerpt on either side of the chunk span. It widens the
            excerpt and bounds nothing; the request size is bounded by
            ``VALIDATOR_PROMPT_TOKEN_BUDGET``.
        max_parallel_chunks: Optional row-local cap on concurrently dispatched
            chunks. Plugin generators derive a default cap from validator model
            capacity.
        max_conversation_restarts: Full conversation restarts allowed per alias.
        max_correction_steps: Correction rounds allowed per conversation.
        single_chunk_full_text: If True, a row with one validation chunk sees
            the full tagged document when that request fits
            ``VALIDATOR_PROMPT_TOKEN_BUDGET``, and an excerpt otherwise. If False, even a single chunk uses the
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
    options: dict[str, Any] = field(repr=False)
    admissions: tuple[PreparedAttempt, ...] = field(repr=False)


def _validation_options(
    recipe: PydanticResponseRecipe, prompt: str, system_prompt: str | None, restarts: int, corrections: int
) -> dict[str, Any]:
    return dict(
        prompt=recipe.apply_recipe_to_user_prompt(prompt),
        parser=recipe.parse,
        system_prompt=recipe.apply_recipe_to_system_prompt(system_prompt),
        max_conversation_restarts=restarts,
        max_correction_steps=corrections,
    )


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
    """Build source-ordered connected components of overlapping observations; a seed twin (``seed_twins``) is left
    out, since its seed's decision rules it."""
    twins = seed_twins(observations)
    ordered = sorted(
        (
            observation
            for observation in observations
            if observation.admission_route is AdmissionRoute.llm_validation and observation.ref not in twins
        ),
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
    system_prompt: str | None = None,
    prompt_token_budget: int = VALIDATOR_PROMPT_TOKEN_BUDGET,
    facades: Sequence[Any] = (),
    max_conversation_restarts: int = 0,
    max_correction_steps: int = 0,
) -> list[_PreparedValidationRequest]:
    """Create immutable request inventories and conflict-aware prompts.

    Only observations assigned to the request are tagged. Neighboring
    observations in its source excerpt remain plain text without label hints.
    Prompt offsets are relative to the untagged excerpt; inventory offsets
    remain canonical source positions.

    For aliases without a deployment contract, plan for ``prompt_token_budget`` estimated tokens
    (:func:`estimate_prompt_tokens`) over the prompt as sent: the rendered
    template, the response-schema instructions and ``system_prompt``. A single
    chunk that would carry the full text falls back to an excerpt when the
    full text is over; a request over it is split in two by conflict groups
    until each part fits. For known deployments shrink the excerpt around a single group before refusing a
    group no alias can serve. An estimate alone can only warn.
    """
    groups = build_validation_conflict_groups(detection_result.observations)
    chunks = chunk_validation_conflict_groups(groups, max_entities_per_call)
    view = detection_result.source_view.span
    recipe = PydanticResponseRecipe(data_type=RawValidationDecisionsSchema)

    def build(
        request_index: int, chunk: Sequence[tuple[Observation, ...]], context: Span
    ) -> _PreparedValidationRequest:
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
        prompt = render_chunk_prompt(
            template=prompt_template, excerpt=tagged_context, skeleton=skeleton, notation=notation
        )
        options = _validation_options(recipe, prompt, system_prompt, max_conversation_restarts, max_correction_steps)
        return _PreparedValidationRequest(
            inventory, prompt, options, tuple(prepare_attempt(facade, **options) for facade in facades)
        )

    prepared: list[_PreparedValidationRequest] = []

    def place(chunk: Sequence[tuple[Observation, ...]], full_text: bool) -> None:
        covered = Span.cover(observation.span for group in chunk for observation in group)

        def excerpt(margin: int) -> Span:
            return Span(max(view.start, covered.start - margin), min(view.end, covered.end + margin))

        margin = excerpt_window_chars
        context = view if full_text else excerpt(margin)
        while True:
            request = build(len(prepared) + 1, chunk, context)
            fits = [attempt.fits for attempt in request.admissions]
            estimate = None
            if not fits or None in fits:
                estimate = estimate_prompt_tokens(request.options["prompt"] + (request.options["system_prompt"] or ""))
            estimated_over = estimate is not None and estimate > prompt_token_budget
            if False not in fits and not estimated_over:
                break
            if full_text:
                full_text = False
                if excerpt(margin) != context:
                    context = excerpt(margin)
                    continue
            if len(chunk) > 1:
                middle = len(chunk) // 2
                place(chunk[:middle], False)
                place(chunk[middle:], False)
                return
            if False in fits:
                # Halving a clipped margin may leave the *same* source context for several steps.
                while margin and excerpt(margin) == context:
                    margin //= 2
                if excerpt(margin) != context:
                    context = excerpt(margin)
                    continue
                if all(fit is False for fit in fits):
                    reject_oversize(facades[0])
            if estimated_over:
                logger.warning(
                    "Validation request for one conflict group of %d candidates is estimated at %d tokens, "
                    "over the internal budget of %d; sending it alone as is",
                    len(chunk[0]),
                    estimate,
                    prompt_token_budget,
                )
            break
        prepared.append(request)

    for chunk in chunks:
        place(chunk, len(chunks) == 1 and single_chunk_full_text)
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
    chunk_index: int,
    prompt: str | _PreparedValidationRequest,
    system_prompt: str | None = None,
    max_conversation_restarts: int = 0,
    max_correction_steps: int = 0,
) -> RawValidationDecisionsSchema:
    """Dispatch a chunk with sequential failover through the validator pool.

    A lone validator gets one retry on failure after its own configured correction policy. A larger pool
    gets one attempt per member, in pool order; an exception moves to the next member, and the last failure is
    raised. A parsed response is returned as given: an alias answered more than once is resolved at admission, not
    retried here.
    """
    if not facades:
        raise RuntimeError(
            "_dispatch_chunk_async was called with an empty facades list; "
            "this violates the caller contract (a non-empty validator pool)."
        )
    attempts: list[tuple[Any, PreparedAttempt | None]]
    if isinstance(prompt, _PreparedValidationRequest):
        # Rotate aliases together with their admission decisions.
        options = prompt.options
        attempts = [(facade, proof) for (_, facade), proof in zip(facades, prompt.admissions, strict=True)]
        start = chunk_index % len(attempts)
        attempts = attempts[start:] + attempts[:start]
    else:
        # Standalone dispatch receives a raw prompt and the caller's ordered pool.
        options = _validation_options(
            PydanticResponseRecipe(data_type=RawValidationDecisionsSchema),
            prompt,
            system_prompt,
            max_conversation_restarts,
            max_correction_steps,
        )
        attempts = [(facade, None) for _, facade in facades]
    failure: Exception | None = None
    single = len(attempts) == 1
    if single:
        attempts.append((attempts[0][0], None))
    for attempt_index, (facade, admission) in enumerate(attempts):
        try:
            output, _ = await guarded_agenerate(
                facade,
                prepared=admission,
                purpose=f"entity-validation-chunk-{chunk_index}-attempt-{attempt_index}",
                **options,
            )
        except Exception as exc:
            failure = exc
            if single and isinstance(
                exc,
                (
                    ModelAuthenticationError,
                    ModelBadRequestError,
                    ModelContextWindowExceededError,
                    ModelNotFoundError,
                    ModelPermissionDeniedError,
                    ModelQuotaExceededError,
                    ModelRequestRejectedError,
                    ModelUnsupportedCapabilityError,
                    ModelUnprocessableEntityError,
                    ModelUnsupportedParamsError,
                ),
            ):
                break
        else:
            if attempt_index > 0:
                logger.info(
                    "validator chunk %d: recovered after %d prior attempt(s)",
                    chunk_index,
                    attempt_index,
                )
            return output
        remaining = len(attempts) - attempt_index - 1
        if remaining == 0:
            break
        if single:
            logger.warning("validator chunk %d: request failed; retrying once", chunk_index)
            continue
        logger.warning(
            "validator chunk %d: request failed; failing over to next pool member (%d remaining)",
            chunk_index,
            remaining,
        )
    logger.error(
        "validator chunk %d: request failed; pool exhausted — row will be dropped",
        chunk_index,
    )
    raise failure if failure is not None else RuntimeError("validator pool made no attempt")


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
        system_prompt=params.system_prompt,
        facades=[models[alias] for alias in params.pool],
        max_conversation_restarts=params.max_conversation_restarts,
        max_correction_steps=params.max_correction_steps,
        effective_label_policy=EffectiveLabelPolicy.from_labels(
            allowed_labels=params.allowed_entity_labels,
            excluded_labels=params.excluded_entity_labels,
        ),
    )

    pool = [(alias, models[alias]) for alias in params.pool]
    dispatch_kwargs_per_chunk = [
        {"facades": pool, "prompt": request, "chunk_index": chunk_index} for chunk_index, request in enumerate(requests)
    ]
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
    models: dict[str, Any] | None,
) -> dict[str, Any]:
    """Async-native chunked validation for plugin column generators."""
    if models is None:
        # Local plans still publish the ordinary validation lifecycle. Refuse
        # unexpected requests instead of treating them as locally approved.
        if build_validation_conflict_groups(load_seed_detection_results(row).observations):
            raise ValueError("Validation required in a local-only detection plan")
        requests, dispatch_kwargs_per_chunk = [], []
    else:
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
