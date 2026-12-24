# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Partition one attempt's unresolved Substitute requests without changing slot ownership.

The planner supplies the source order, the canonical owner of each slot and the authorized views of each text.
Only the physical request changes here. Binding, admission, retry policy and publication stay with the caller.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal
from uuid import UUID, uuid4

from data_designer.config.column_configs import LLMStructuredColumnConfig
from data_designer.config.run_config import RunConfig
from data_designer.engine.column_generators.utils.errors import PromptTemplateRenderError
from data_designer.engine.column_generators.utils.prompt_renderer import (
    PromptType,
    RecordBasedPromptRenderer,
    create_response_recipe,
)
from data_designer.engine.models.facade import ModelFacade
from data_designer.engine.processing.ginja.exceptions import UserTemplateError
from data_designer.engine.processing.utils import TemplateContextPreparer

from anonymizer.engine.detection.views import ViewRange
from anonymizer.engine.graph_core.authoring import Datum, span_problem
from anonymizer.engine.ndd.context_budget import prepare_attempt
from anonymizer.engine.ndd.prompt_size import PROMPT_CHAR_LIMIT, prompt_char_limit, rendered_prompt_chars
from anonymizer.engine.ndd.slot_column import SlotColumn
from anonymizer.engine.replace.occurrence_plan import ProposalRequest, match_answers, mention_text


@dataclass(frozen=True)
class Part:
    """One physical row. The view and all mention offsets are in the original target's coordinates."""

    parent: int
    view: ViewRange
    aliases: tuple[str, ...]
    _source: ProposalRequest = field(repr=False)
    unknown_budget: bool = False
    branch: UUID = field(default_factory=uuid4, kw_only=True, repr=False, compare=False)

    @property
    def shared_view(self) -> ViewRange | None:
        return self._source.shared_view

    @property
    def request(self) -> ProposalRequest:
        """Build the row on demand so a split does not retain a full echo inventory per part."""
        source = self._source
        # A reply to a different partition must not bind even when aliases overlap.
        key = (
            self.branch.hex,
            source.request_id,
            self.view.index,
            self.view.read_start,
            self.view.read_end,
            self.aliases,
        )
        return replace(source.subset(self.aliases, source.attempt), request_id="part:" + json.dumps(key))


@dataclass(frozen=True)
class Refusal:
    """An unsent owner. The caller decides how its Record fails or a redraw falls back."""

    parent: int
    alias: str
    reason: Literal["no_complete_view", "over_limit", "unrenderable"]


@dataclass(frozen=True)
class Answers:
    """Matched aliases of a logical request, with workflow omissions separate from model diagnostics."""

    answers: dict[str, str] = field(repr=False)
    problems: tuple[tuple[str, str], ...] = field(repr=False)
    missing_parts: tuple[int, ...]


@dataclass(frozen=True)
class Packed:
    parts: tuple[Part, ...]
    refused: tuple[Refusal, ...]
    _parents: tuple[ProposalRequest, ...] = field(repr=False)

    def gather(
        self,
        rows: Iterable[tuple[int, Mapping[str, object]]],
        *,
        on_duplicate: Callable[[Mapping[str, object], set[str]], dict[str, str]] | None = None,
    ) -> tuple[Answers, ...]:
        """Match physical row positions, ids and attempts, then restore logical alias order.

        A missing workflow row is distinct from a returned stale row. Repeated envelopes cannot supply an
        answer, even if one looks valid. Only the caller's completeness retry may opt into its existing
        duplicate-answer recovery. Omissions and unsent owners remain the caller's responsibility.
        """
        received: dict[int, Mapping[str, object] | None] = {}
        for position, response in rows:
            if type(position) is not int or not 0 <= position < len(self.parts):
                raise ValueError(f"Unknown physical row {position!r}")
            received[position] = None if position in received else response

        answers: list[dict[str, str]] = [{} for _ in self._parents]
        problems: list[list[tuple[str, str]]] = [[] for _ in self._parents]
        missing: list[list[int]] = [[] for _ in self._parents]
        for index, part in enumerate(self.parts):
            parent = part.parent
            if index not in received:
                missing[parent].append(index)
                continue
            row = received[index]
            if (
                not isinstance(row, Mapping)
                or not isinstance(row.get("request_id"), str)
                or type(row.get("attempt")) is not int
            ):
                problems[parent].append(("stale", ""))
                continue
            bound, found = match_answers(part.request, row)
            problems[parent].extend(found)
            duplicates = {alias for kind, alias in found if kind == "duplicate"}
            if duplicates and on_duplicate is not None and row["attempt"] == 1:
                # A malformed id on another item (including a list) is never a recovery candidate.
                items = row.get("replacements")
                candidates = (
                    [
                        item
                        for item in items
                        if isinstance(item, Mapping) and isinstance(item.get("id"), str) and item["id"] in duplicates
                    ]
                    if isinstance(items, list)
                    else []
                )
                for alias, value in on_duplicate({"replacements": candidates}, duplicates).items():
                    if alias in duplicates:
                        bound[alias] = value
                        problems[parent].append(("duplicate_first_answer", alias))
            answers[parent].update(bound)
        return tuple(
            Answers({a: row[a] for a in request.entries if a in row}, tuple(found), tuple(absent))
            for request, row, found, absent in zip(self._parents, answers, problems, missing, strict=True)
        )


def _owners(request: ProposalRequest, views: Sequence[ViewRange]) -> Iterable[tuple[str, ViewRange | None]]:
    """Choose one complete read per alias, preferring the view owning the start of the shown spelling."""
    stops: list[int] = []
    end = 0
    length = len(request.target.text)
    for index, view in enumerate(views):
        if (
            view.index != index
            or view.own_start != end
            or not 0 <= view.read_start <= view.own_start < view.own_end <= view.read_end <= length
        ):
            raise ValueError(f"Invalid Substitute view partition at view {index}")
        end = view.own_end
        stops.append(end)
    if end != length:
        raise ValueError(f"Substitute views cover {end} of {length} characters")

    for alias, (_, mentions, shown) in request.entries.items():
        occurrences = sorted((m for m in mentions if mention_text(m) == shown), key=lambda m: m.span.start)
        if not occurrences:
            raise ValueError("Slot has no source occurrence for its shown spelling")
        # A later occurrence can supply the read only for the very same owner, spelling and label.
        selected = None
        for m in occurrences:
            if span_problem(request.target.text, m.span.start, m.span.end, m.label, claimed=shown):
                raise ValueError("Invalid Substitute source occurrence")
            if m.label != occurrences[0].label:
                continue
            owner = views[bisect_right(stops, m.span.start)]
            selected = (
                owner
                if m.span.end <= owner.read_end
                else next((v for v in views if v.read_start <= m.span.start and m.span.end <= v.read_end), None)
            )
            if selected is not None:
                break
        yield alias, selected


class _RenderFailure(ValueError):
    """A row cannot be rendered, independently of the tokenizer or deployment limit."""


def slot_fits(
    facade: ModelFacade,
    column: LLMStructuredColumnConfig,
    record: dict[str, object],
    *,
    run_config: RunConfig | None = None,
    max_prompt_chars: int = PROMPT_CHAR_LIMIT,
) -> bool | None:
    """Preflight one final text-only slot row using DataDesigner's rendering and deployment settings.

    The secure engine's ceiling applies to the templates before adding the response schema. The
    deployment counter sees the complete user and system messages after recipe expansion. Its
    answer covers only the initial send. The transport must recheck corrections and restarts.
    """
    config = run_config or RunConfig()
    keep = config.keep_template_scalar_strings
    recipe = create_response_recipe(column, facade._model_config)
    renderer = RecordBasedPromptRenderer(recipe, jinja_rendering_engine=config.jinja_rendering_engine)
    try:
        limit = prompt_char_limit(config)
        if limit is not None and max_prompt_chars < limit:
            chars = rendered_prompt_chars(column.prompt, record, keep_scalar_strings=keep)
            if chars is not None and chars > max_prompt_chars:
                return False
        context = TemplateContextPreparer(keep_scalar_strings=keep, columns=column.required_columns).prepare(record)
        try:
            prompt = renderer.render(record=context, prompt_template=column.prompt, prompt_type=PromptType.USER_PROMPT)
            system = renderer.render(
                record=context, prompt_template=column.system_prompt, prompt_type=PromptType.SYSTEM_PROMPT
            )
        except UserTemplateError:
            # The secure renderer already enforces its ceiling before adding the schema.
            # On failure distinguish width from bad inputs without parsing the error text.
            if limit is not None and any(
                (rendered_prompt_chars(template, record, keep_scalar_strings=keep) or 0) > limit
                for template in (column.prompt, column.system_prompt)
                if template
            ):
                return False
            raise
    except (PromptTemplateRenderError, UserTemplateError, ValueError, RecursionError):
        # Even a JSON scalar too large for Python to parse can fail during context preparation.
        raise _RenderFailure("Cannot render Substitute request") from None
    prepared = prepare_attempt(
        facade,
        prompt=prompt,
        system_prompt=system,
        parser=recipe.parse,
        tool_alias=column.tool_alias,
        max_correction_steps=config.max_conversation_correction_steps,
        max_conversation_restarts=config.max_conversation_restarts,
        purpose=f"running generation for column '{column.name}'",
    )
    if isinstance(column, SlotColumn):
        column.remember(record, prepared)
    return prepared.fits


def _covers_source(occupied: Iterable[ViewRange], length: int) -> bool:
    """Overlap can cover an unoccupied partition, including the final short tail."""
    end = 0
    for view in sorted(occupied, key=lambda v: v.read_start):
        if view.read_start > end:
            return False
        end = max(end, view.read_end)
    return end == length


def _covering_read(request: ProposalRequest, views: Iterable[ViewRange], limit: int) -> ViewRange | None:
    """Keep every occurrence of every requested alias visible, including variant spellings."""
    start, end = len(request.target.text), 0
    for _, mentions, _ in request.entries.values():
        for mention in mentions:
            start = min(start, mention.span.start)
            end = max(end, mention.span.end)
    for view in views:
        if view.read_end - view.read_start <= limit and view.read_start <= start and end <= view.read_end:
            return view
    return None


def pack(
    requests: Sequence[ProposalRequest],
    views: Mapping[Datum, Sequence[ViewRange]],
    fits: Callable[[Part], bool | None],
    *,
    estimate: Callable[[Part], bool] | None = None,
    whole: Callable[[int, ProposalRequest, bool], bool] | None = None,
    max_shared_chars: int = 0,
    branch: UUID | None = None,
) -> Packed:
    """Measure complete rows for one attempt. No model calls, truncation or automatic retries.

    The caller supplies a pure preflight of the final DataDesigner row for each candidate, including the
    view's tagged source, examples, schema, retry or redraw context and instructions. Apply the renderer's
    character ceiling and use prepare_attempt with the final generation options for the deployment's
    prompt, reply and extra reasoning budget. For an unknown deployment an estimate may subdivide a group.
    A singleton in a required read still goes to the provider with unknown_budget set, subject to transport checks.

    The optional whole callback authorizes a complete read per parent. Its third argument indicates
    whether several occupied reads cover the source or an indivisible owner needs a complete view.
    A declined probe falls back to the original views, never to alias subsets of the expanded text.
    The planner's estimate must explicitly permit any unknown complete read. A positive max_shared_chars
    permits one already occupied read instead of multiple overlapping reads only on a known fit.
    """
    # Distinguish independent invocations even when a caller reuses every logical request id.
    branch = branch or uuid4()
    parts: list[Part] = []
    refused: list[Refusal] = []

    def admit(part: Part, *, required_read: bool) -> Literal["over_limit", "unrenderable"] | None:
        reason: Literal["over_limit", "unrenderable"] = "over_limit"
        try:
            ok = fits(part)
        except _RenderFailure:
            ok = False
            reason = "unrenderable"
        if ok is None:
            if not required_read and part.shared_view is not None:
                return reason
            if estimate is None:
                raise ValueError("Unknown deployment width and no planning estimate")
            ok = (required_read and len(part.aliases) == 1) or estimate(part)
            part = replace(part, unknown_budget=True)
        if not ok:
            return reason
        parts.append(part)
        return None

    def measure(part: Part) -> None:
        reason = admit(part, required_read=True)
        if reason is None:
            return
        if len(part.aliases) == 1:
            refused.append(Refusal(part.parent, part.aliases[0], reason))
        else:
            # Measure both halves. Tokenization need not be monotone under removal of a line.
            mid = len(part.aliases) // 2
            measure(replace(part, aliases=part.aliases[:mid]))
            measure(replace(part, aliases=part.aliases[mid:]))

    if len({r.request_id for r in requests}) != len(requests):
        raise ValueError("Expected distinct logical request ids")
    for parent, request in enumerate(requests):
        if type(request.attempt) is not int or request.attempt < 0:
            raise ValueError(f"Invalid attempt for request {parent}")
        if request.held or len({slot for slot, _, _ in request.entries.values()}) != len(request.entries):
            raise ValueError(f"Expected one unresolved owner per slot in request {parent}")
        if not request.entries:
            continue
        partition = views[request.target]
        groups: dict[ViewRange, list[str]] = {}
        uncovered: list[str] = []
        for alias, view in _owners(request, partition):
            if view is None:
                uncovered.append(alias)
            else:
                groups.setdefault(view, []).append(alias)
        if request.shared_view is not None:
            view = request.shared_view
            if view not in partition or not _covering_read(request, (view,), len(request.target.text)):
                raise ValueError("Shared read no longer covers the requested occurrences")
            measure(Part(parent, view, tuple(request.entries), request, branch=branch))
            continue
        if whole is not None and len(partition) > 1:
            length = len(request.target.text)
            covers_source = bool(uncovered) or (len(groups) > 1 and _covers_source(groups, length))
            if whole(parent, request, covers_source):
                complete = ViewRange(0, 0, length, 0, length)
                candidate = Part(parent, complete, tuple(request.entries), request, branch=branch)
                if admit(candidate, required_read=False) is None:
                    continue
        if max_shared_chars and not request.attempt and not request.windowed and not uncovered and len(groups) > 1:
            # A rejected probe leaves the original owner groups intact. Never pool across targets.
            shared = _covering_read(request, groups, max_shared_chars)
            if shared is not None and shared.read_end - shared.read_start < len(request.target.text):
                pinned = replace(request, shared_view=shared)
                candidate = Part(parent, shared, tuple(request.entries), pinned, branch=branch)
                if admit(candidate, required_read=False) is None:
                    continue
        refused.extend(Refusal(parent, alias, "no_complete_view") for alias in uncovered)
        for view, aliases in groups.items():
            measure(Part(parent, view, tuple(aliases), request, branch=branch))
    return Packed(tuple(parts), tuple(refused), tuple(requests))
