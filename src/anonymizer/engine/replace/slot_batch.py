# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare bounded, tagged reads for one Substitute attempt and associate them with their logical rows."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import pandas as pd
from data_designer.config.column_configs import LLMStructuredColumnConfig

from anonymizer.engine.constants import (
    COL_FINAL_ENTITIES,
    COL_SLOT_REQUEST_ATTEMPT,
    COL_SLOT_REQUEST_ID,
    COL_TAG_NOTATION,
    COL_TAGGED_TEXT,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.postprocess import EntitySpan, build_tagged_text, get_tag_notation
from anonymizer.engine.detection.views import ViewRange, split_views, view_overlap_chars
from anonymizer.engine.graph_core.authoring import Datum
from anonymizer.engine.ndd.prompt_size import PROMPT_CHAR_LIMIT
from anonymizer.engine.replace.occurrence_plan import ProposalRequest
from anonymizer.engine.replace.packing import Packed, Part, pack
from anonymizer.engine.row_partitioning import ROW_ORDER_COL
from anonymizer.engine.schemas import EntitiesSchema

# Detector windows have their own width. Map reads share their boundary and overlap rules.
_MAP_VIEW_CHARS = 12_000
# With no tokenizer, subdivide dense groups conservatively. A singleton still goes to the guarded transport.
_ESTIMATED_ALIASES = 128


@dataclass(frozen=True)
class SlotInput:
    position: int
    request: ProposalRequest
    accepted: str | None = field(default=None, repr=False)
    forbidden: tuple[str, ...] = field(default=(), repr=False)
    windowed: bool = False


@dataclass(frozen=True)
class SlotBatch:
    packed: Packed
    frame: pd.DataFrame = field(repr=False)
    # Only split input rows need substitute workflow record IDs.
    split_ids: dict[str, int] = field(repr=False)
    refusals: dict[int, str]
    column: LLMStructuredColumnConfig | None = field(default=None, repr=False)


def _read(source: dict[str, object], target: Datum, view: ViewRange) -> dict[str, object]:
    """Keep ordinary short prompts verbatim. Rebuild a slice from complete original spans, never sliced markup."""
    start, end = view.read_start, view.read_end
    if start == 0 and end == len(target.text):
        return source
    text = target.text[start:end]
    entities = [
        EntitySpan(e.id, e.value, e.label, e.start_position - start, e.end_position - start, e.score, e.source)
        for e in EntitiesSchema.from_raw(source.get(COL_FINAL_ENTITIES)).entities
        if start <= e.start_position < e.end_position <= end
    ]
    notation = source.get(COL_TAG_NOTATION) or get_tag_notation(target.text)
    return {
        RECORD_ID_COLUMN: source[RECORD_ID_COLUMN],
        COL_TEXT: text,
        COL_TAGGED_TEXT: build_tagged_text(text, entities, notation=str(notation)),
    }


def prepare_batch(
    source: pd.DataFrame,
    inputs: list[SlotInput],
    fields: Callable[[SlotInput, ProposalRequest], dict[str, object]],
    fits: Callable[[dict[str, object]], bool | None],
    too_long: Callable[[dict[str, object]], str | None] | None = None,
    *,
    probe_long: bool = False,
    read_limit: int | None = None,
) -> SlotBatch:
    """Retain the exact prompt fields measured for each part, including retry or redraw context."""
    # Direct adapter callers may include optional lines. The stock planner only sends unresolved owners.
    requests = [replace(item.request, held=frozenset()) if item.request.held else item.request for item in inputs]
    originals = {item.position: source.iloc[item.position].to_dict() for item in inputs}
    reads: dict[tuple[int, ViewRange], dict[str, object]] = {}
    rows: dict[tuple[int, ViewRange, tuple[str, ...]], dict[str, object]] = {}

    sizes: dict[tuple[int, str], str] = {}

    def whole(parent: int, request: ProposalRequest, covers_source: bool) -> bool:
        # A retry cannot expand an earlier slice, even if a smaller alias list now fits.
        item = inputs[parent]
        if item.windowed or request.windowed:
            return False
        # Beyond the prior estimate, avoid reading gaps between distant owners. The packer also
        # authorizes a complete read when no individual view can contain an owner.
        if len(request.target.text) > 2 * _MAP_VIEW_CHARS and not (probe_long and covers_source):
            return False
        # Skip an obviously overlong read before building the prompt. The final renderer still
        # checks the entire template, including the alias lines, instructions and retry context.
        tagged = originals[item.position].get(COL_TAGGED_TEXT)
        # Bound speculative work even for a native renderer without a hard send limit.
        ceiling = read_limit if read_limit is not None else PROMPT_CHAR_LIMIT
        return len(request.target.text) <= ceiling and (not isinstance(tagged, str) or len(tagged) <= ceiling)

    def estimate(part: Part) -> bool:
        return (
            part.view.read_end - part.view.read_start <= 2 * _MAP_VIEW_CHARS and len(part.aliases) <= _ESTIMATED_ALIASES
        )

    def measure(part: Part) -> bool | None:
        identity = (part.parent, part.view, part.aliases)
        if len(part.aliases) == 1:
            # A rejected whole probe must not supply the diagnostic for a later slice.
            sizes.pop((part.parent, part.aliases[0]), None)
        item = inputs[part.parent]
        request = part.request
        key = (item.position, part.view)
        if key not in reads:
            reads[key] = _read(originals[item.position], request.target, part.view)
        row = {
            **reads[key],
            **fields(item, request),
            COL_SLOT_REQUEST_ID: request.request_id,
            COL_SLOT_REQUEST_ATTEMPT: request.attempt,
        }
        result = fits(row)
        # Required singleton reads survive unknown estimates, including a grapheme longer
        # than a normal window. A speculative row can only be sent if selected by pack.
        if result or (result is None and (len(part.aliases) == 1 or estimate(part))):
            rows[identity] = row
        elif result is False and len(part.aliases) == 1 and too_long is not None:
            if reason := too_long(row):
                sizes[part.parent, part.aliases[0]] = reason
        return result

    views: dict[Datum, list[ViewRange]] = {}
    for request in requests:
        target = request.target
        if target not in views:
            views[target] = split_views(
                target.text, max_chars=_MAP_VIEW_CHARS, overlap_chars=view_overlap_chars(_MAP_VIEW_CHARS)
            )

    packed = pack(
        requests, views, measure, estimate=estimate, whole=whole, max_shared_chars=_MAP_VIEW_CHARS if probe_long else 0
    )
    counts = Counter(inputs[p.parent].position for p in packed.parts)
    physical = []
    split_ids: dict[str, int] = {}
    occupied = set(source[RECORD_ID_COLUMN].astype(str))
    for index, part in enumerate(packed.parts):
        row = rows[part.parent, part.view, part.aliases]
        position = inputs[part.parent].position
        if counts[position] > 1:
            # Even adapters returning only identifiers can associate reordered or omitted replies.
            identifier = f"substitute-part-{index}"
            while identifier in occupied:
                identifier += "-"
            split_ids[identifier] = position
            row[RECORD_ID_COLUMN] = identifier
        row[ROW_ORDER_COL] = index
        physical.append(row)
    refused = {}
    for refusal in packed.refused:
        item = inputs[refusal.parent]
        request_kind = "retry request" if item.accepted is not None else "request"
        reason = f"Replacement map {request_kind} cannot be sent for an indivisible slot ({refusal.reason})"
        if refusal.reason == "over_limit":
            reason = sizes.get((refusal.parent, refusal.alias), reason)
        refused.setdefault(item.position, reason)
    return SlotBatch(packed, pd.DataFrame(physical), split_ids, refused)
