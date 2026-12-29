# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import regex
from data_designer.engine.models.clients.errors import ProviderError
from data_designer.engine.models.errors import (
    ModelBadRequestError,
    ModelContextWindowExceededError,
    ModelGenerationValidationFailureError,
    ModelUnprocessableEntityError,
    ModelUnsupportedParamsError,
)
from data_designer.engine.models.parsers.errors import ParserException
from data_designer.engine.models.recipes.response_recipes import PydanticResponseRecipe
from data_designer.engine.models.utils import GenerationTruncationReason
from jinja2 import BaseLoader, Environment, StrictUndefined

from anonymizer.config.entity_labels import (
    in_label_scope,
    is_reserved_entity_label,
    label_keys,
    normalize_entity_label,
)
from anonymizer.engine.constants import (
    AUGMENTATION_DETECTION_RESULT_ID,
    COL_AUGMENTATION_ATTEMPTS,
    COL_AUGMENTATION_DETECTION_RESULT,
    COL_AUGMENTATION_RESPONSE_FORMAT,
    COL_AUGMENTED_ENTITIES,
    COL_SEED_DETECTION_RESULT,
    COL_TEXT,
    RECORD_ID_COLUMN,
    SOURCE_KIND_AUGMENTER,
)
from anonymizer.engine.detection.backend import load_seed_detection_results
from anonymizer.engine.detection.view_calls import ViewOutcome, ViewReplyError, call_per_view, plan_reads, view_trace
from anonymizer.engine.detection.views import ViewRange, touches_cut_edge
from anonymizer.engine.ndd.context_budget import guarded_agenerate, reject_oversize, request_fits
from anonymizer.engine.schemas import (
    AdmissionRoute,
    AugmenterResponse,
    DetectionResult,
    EffectiveLabelPolicy,
    LocateTier,
    Observation,
    PlacedProposal,
    PlacedProposals,
    Placement,
    SourceTextRef,
    SourceView,
)
from anonymizer.engine.spans import Span
from anonymizer.engine.value_matching import attached_spans, locate

logger = logging.getLogger("anonymizer.detection.augmentation")

_PROMPT_ENV = Environment(
    loader=BaseLoader(),
    autoescape=False,
    undefined=StrictUndefined,
    keep_trailing_newline=True,
)
# A reply cannot hold more tokens than max_tokens, and augmenter JSON runs at about 4 characters per token (a
# 221-item reply is about 30k characters in under 8k tokens). A reply averaging more than 8 characters per token is
# made of long repeated tokens such as whitespace runs, which DataDesigner's Markdown parse handles in quadratic time.
_MAX_REPLY_CHARS_PER_TOKEN = 8
_DEFAULT_MAX_REPLY_CHARS = _MAX_REPLY_CHARS_PER_TOKEN * 16_384  # when the model config sets no max_tokens
# DataDesigner strips the reply, but a run of spaces inside it stays, and only spaces make that parse quadratic
# (32k take about 4.5s, 131k about 70s). None of 11,972 saved augmenter replies had a run of 1,000 spaces after
# stripping; a run of 4,096 parses in well under a second.
_MAX_SPACE_RUN = 4_096
_SPACES = re.compile(" +")
# Conversations in a row that may end unparseable at max_tokens before restarts stop. A second restart after a
# runaway reply rarely recovers, and each one spends the whole token budget again.
_MAX_CUT_OFF_CONVERSATIONS = 2

ResponseFormatMode = Literal["sent", "fallback", "ignored", "unconstrained"]


def _sent_schema() -> dict[str, Any]:
    """The reply schema as sent: both context keys required (empty allowed), so a constrained model always writes
    them; parsing still accepts an item without them."""
    schema = AugmenterResponse.model_json_schema()
    item = schema["$defs"]["AugmenterItem"]
    item["required"] = [*item.get("required", []), "context_before", "context_after"]
    return schema


_RESPONSE_FORMAT = {"type": "json_schema", "json_schema": {"name": "AugmenterResponse", "schema": _sent_schema()}}
_REJECTION_ERRORS = (ModelBadRequestError, ModelUnsupportedParamsError, ModelUnprocessableEntityError)
_REJECTION_MARKERS = ("response_format", "json_schema", "guided", "grammar")
# Constrained requests keep DataDesigner's fence instruction. A grammar cannot emit the fence, and without the
# instruction gemma-4-31B wrote compact JSON and looped until max_tokens on 23 of 30 calls (0 of 30 with it).
_RECIPE = PydanticResponseRecipe(data_type=AugmenterResponse)


@dataclass
class _ResponseFormatSwitch:
    """Whether augmenter requests carry ``response_format``, for one column in one DataDesigner call."""

    send: bool
    fell_back: bool = False
    warned_ignored: bool = False

    def switch_off(self) -> None:
        if not self.fell_back:
            logger.warning(
                "augmenter request with response_format was rejected; retried without it, and later requests omit it"
            )
        self.send = False
        self.fell_back = True

    def mode_for_reply(self, trace: Any) -> ResponseFormatMode:
        """``ignored`` when the reply is fenced: the prompt asks for a fence, but a backend that applies the schema
        cannot emit one, so only a backend that ignores ``response_format`` follows that instruction."""
        if not _reply_is_fenced(trace):
            return "sent"
        if not self.warned_ignored:
            self.warned_ignored = True
            logger.warning("augmenter reply was fenced although response_format was sent; the backend may ignore it")
        return "ignored"


def build_response_format_switch(
    *, provider_type: str, extra_bodies: Iterable[dict[str, Any] | None]
) -> _ResponseFormatSwitch:
    """Send ``response_format`` to OpenAI-compatible providers unless an ``extra_body`` already sets the key."""
    user_set = any(body is not None and "response_format" in body for body in extra_bodies)
    if user_set and provider_type == "openai":
        logger.info("augmenter response_format is set in extra_body; that setting is used instead of the schema")
    return _ResponseFormatSwitch(send=provider_type == "openai" and not user_set)


def _reply_is_fenced(trace: Any) -> bool:
    return any(
        getattr(message, "role", None) == "assistant"
        and isinstance(message.content, str)
        and message.content.lstrip().startswith("```")
        for message in trace or ()
    )


def _is_response_format_rejection(exc: BaseException) -> bool:
    """Match only a provider 400/422 that names structured output; read the provider error DD chains."""
    provider_error = exc.__context__
    return (
        isinstance(exc, _REJECTION_ERRORS)
        and isinstance(provider_error, ProviderError)
        and provider_error.status_code in (400, 422)
        and any(marker in (provider_error.message or "").lower() for marker in _REJECTION_MARKERS)
    )


def reply_char_limit(max_tokens: int | None) -> int:
    """The longest augmenter reply that is parsed, for a model whose replies stop at ``max_tokens``."""
    return _MAX_REPLY_CHARS_PER_TOKEN * max_tokens if max_tokens else _DEFAULT_MAX_REPLY_CHARS


def _bounded_parser(parse: Any, max_chars: int) -> Any:
    """``parse``, except that a reply longer than ``max_chars``, or holding a run of more than ``_MAX_SPACE_RUN``
    spaces, fails as unparseable without being parsed, and a parsed (or repaired) reply with an item whose label is
    blank fails as unparseable as a whole, so it takes the malformed-reply retries rather than losing that item."""

    def parse_bounded(response: str) -> AugmenterResponse:
        if len(response) > max_chars:
            raise ParserException(
                f"The reply has {len(response)} characters, more than the {max_chars} an augmenter reply can "
                "plausibly need, so it was not parsed."
            )
        if any(run.end() - run.start() > _MAX_SPACE_RUN for run in _SPACES.finditer(response)):
            raise ParserException(
                f"The reply has a run of more than {_MAX_SPACE_RUN} spaces, which no augmenter reply needs, so it was "
                "not parsed."
            )
        output = parse(response)
        if any(not normalize_entity_label(item.label) for item in output.entities):
            raise ParserException("The reply has an item with a blank label, so the reply is malformed.")
        return output

    return parse_bounded


def _request(
    *,
    recipe: PydanticResponseRecipe,
    prompt: str,
    system_prompt: str | None,
    max_reply_chars: int = _DEFAULT_MAX_REPLY_CHARS,
    **kwargs: Any,
) -> dict[str, Any]:
    return {
        "prompt": recipe.apply_recipe_to_user_prompt(prompt),
        "parser": _bounded_parser(recipe.parse, max_reply_chars),
        "system_prompt": recipe.apply_recipe_to_system_prompt(system_prompt),
        **kwargs,
    }


def _cut_off_at_max_tokens(exc: ModelGenerationValidationFailureError) -> bool:
    """Whether the failed conversation had a reply cut off at max_tokens; read from the error DataDesigner chains."""
    return getattr(exc.__context__, "truncation_reason", None) == GenerationTruncationReason.MAX_TOKENS


def _restart_or_raise(
    exc: ModelGenerationValidationFailureError | ModelContextWindowExceededError,
    *,
    conversation: int,
    request: dict[str, Any],
    cut_off_in_a_row: int,
) -> int:
    """Count the failed conversation and raise ``exc`` when no restart follows; returns the new cut-off count.

    The augmenter runs DataDesigner's conversation restarts itself, one conversation per ``generate`` call, so that it
    sees why each conversation failed. Restarts stop early once ``_MAX_CUT_OFF_CONVERSATIONS`` conversations in a row
    ended unparseable at max_tokens. A context-window error restarts only when corrections can grow the conversation;
    DataDesigner restarts then too, though it raises at once when the first prompt alone overflows.
    """
    if conversation >= request.get("max_conversation_restarts", 0):
        raise exc
    if isinstance(exc, ModelContextWindowExceededError):
        if not request.get("max_correction_steps"):
            raise exc
        return 0
    if not _cut_off_at_max_tokens(exc):
        return 0
    cut_off_in_a_row += 1
    if cut_off_in_a_row >= _MAX_CUT_OFF_CONVERSATIONS:
        logger.warning(
            "augmenter stopped restarting %s: %d conversations in a row ended unparseable at max_tokens",
            request.get("purpose"),
            cut_off_in_a_row,
        )
        raise exc
    return cut_off_in_a_row


async def _agenerate(facade: Any, request: dict[str, Any]) -> tuple[Any, Any]:
    """``facade.agenerate`` with conversation restarts that stop after repeated cut-off responses."""
    if request_fits(facade, **request) is False:
        reject_oversize(facade)
    cut_off_in_a_row = 0
    conversation = 0
    while True:
        try:
            return await guarded_agenerate(facade, **{**request, "max_conversation_restarts": 0})
        except (ModelGenerationValidationFailureError, ModelContextWindowExceededError) as exc:
            cut_off_in_a_row = _restart_or_raise(
                exc, conversation=conversation, request=request, cut_off_in_a_row=cut_off_in_a_row
            )
        conversation += 1


async def _call_async(
    facade: Any, switch: _ResponseFormatSwitch | None, *, prompt: str, system_prompt: str | None, **kwargs: Any
) -> tuple[AugmenterResponse, ResponseFormatMode]:
    plain = _request(recipe=_RECIPE, prompt=prompt, system_prompt=system_prompt, **kwargs)
    if switch is None or not switch.send:
        output, _trace = await _agenerate(facade, plain)
        return output, "fallback" if switch is not None and switch.fell_back else "unconstrained"
    constrained = _request(
        recipe=_RECIPE,
        prompt=prompt,
        system_prompt=system_prompt,
        response_format=_RESPONSE_FORMAT,
        **kwargs,
    )
    try:
        output, trace = await _agenerate(facade, constrained)
    except _REJECTION_ERRORS as exc:
        if not _is_response_format_rejection(exc):
            raise
        rejection = exc
    else:
        return output, switch.mode_for_reply(trace)
    try:
        output, _trace = await _agenerate(facade, plain)
    except ModelContextWindowExceededError:
        raise
    except Exception:
        output = None
    if output is None:  # Raised outside the handler so the original keeps its provider-error context.
        raise rejection
    switch.switch_off()
    return output, "fallback"


@dataclass(frozen=True)
class _GroundedOccurrence:
    """One exact source occurrence of an augmenter response item."""

    span: Span
    label: str
    item_index: int
    tier: LocateTier = LocateTier.exact
    context_verified: bool | None = None


@dataclass(frozen=True)
class _PreparedAugmentation:
    """Rendered prompt and canonical source context for one augmentation call."""

    canonical_text: str
    source_view: SourceView
    label_policy: EffectiveLabelPolicy


@dataclass(frozen=True)
class _Placed:
    """A reply's pairs as placed, and the occurrences of the located ones, before IDs are assigned."""

    grounded_entities: PlacedProposals
    occurrences: tuple[_GroundedOccurrence, ...]


_TIER_RANK = {LocateTier.exact: 0, LocateTier.attached: 1, LocateTier.word: 2, LocateTier.narrow: 3}
_LABEL_SHAPE = regex.compile(r"[\p{L}\p{N}_]+")

# Person-name labels an augmenter writes outside the allowed classes, mapped to the allowed name class before
# validation so a name is not dropped for its label alone. A whole name (no reliable split, as in a Korean name
# written without a space) goes to first_name, which the validator keeps as a personal name.
PERSON_NAME_LABEL_MAP: dict[str, str] = {
    "full_name": "first_name",
    "person_name": "first_name",
    "personal_name": "first_name",
    "person": "first_name",
    "korean_name": "first_name",
    "given_name": "first_name",
    "forename": "first_name",
    "family_name": "last_name",
    "surname": "last_name",
}


def _separator_fold(label: str) -> str:
    """A label key with runs of spaces and hyphens read as one underscore ("full name" and "full-name" are "full_name")."""
    return re.sub(r"[\s\-]+", "_", label)


def _mapped_label(label: str, *, known: set[str], excluded: set[str]) -> str:
    """``label``, or its name class when it is a person-name variant (``PERSON_NAME_LABEL_MAP``) and none of these
    holds: the label is known (configured or allowed) or excluded (excluded or regex-only), compared on the
    separator-folded key; or the caller knows some labels and the name class is not among them."""
    key = _separator_fold(label)
    target = PERSON_NAME_LABEL_MAP.get(key)
    if target is None:
        return label
    known_keys = {_separator_fold(k) for k in known}
    if key in known_keys or key in {_separator_fold(k) for k in excluded}:
        return label
    if known_keys and target not in known_keys:
        return label
    return target


@dataclass(frozen=True)
class Proposal:
    """One distinct augmenter pair after parsing: a stripped, non-empty value, an eligible label key, and the
    ``(context_before, context_after)`` of every item of the reply that wrote this pair, as written."""

    value: str
    label: str
    contexts: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ParsedResponse:
    """The distinct eligible pairs of one reply, in first-seen order, and what was dropped: ``items`` in the reply,
    items with an empty value (dropped uncounted) and ``ineligible`` items (a label that is reserved, excluded,
    regex-only, outside the allowed set in strict mode, or one the caller did not configure whose key is not letters,
    digits and underscores)."""

    proposals: tuple[Proposal, ...]
    items: int
    ineligible: int


def parse_response(
    output: AugmenterResponse,
    *,
    policy: EffectiveLabelPolicy,
    regex_constrained_labels: Iterable[str] = (),
    configured_labels: Iterable[str] = (),
) -> ParsedResponse:
    """The reply's pairs, each once (``(value.strip(), label key)``), with each item's context (whitespace stripped
    from the value is added to the context on its side); items with a blank value are dropped and
    ineligible ones dropped and counted, never located and never a reason to correct the reply (a blank label already
    failed the reply in ``_bounded_parser``). The label-shape check applies only to labels outside
    ``configured_labels`` (compared by label key), so a configured ``patient-id`` stays eligible."""
    configured = label_keys(configured_labels)
    excluded = label_keys(policy.excluded_labels) | label_keys(regex_constrained_labels)
    allowed = None if policy.allowed_labels is None else label_keys(policy.allowed_labels)
    contexts: dict[tuple[str, str], list[tuple[str, str]]] = {}
    ineligible = 0
    for item in output.entities:
        value, label = item.value.strip(), normalize_entity_label(item.label)
        if not value or not label:
            continue
        label = _mapped_label(label, known=configured | (allowed or set()), excluded=excluded)
        if (
            (label not in configured and _LABEL_SHAPE.fullmatch(label) is None)
            or is_reserved_entity_label(label)
            or not in_label_scope(label, excluded=excluded, allowed=allowed)
        ):
            ineligible += 1
        else:
            # Whitespace stripped from the value belongs to its context, so "Dr." before " Jane" still matches.
            leading = item.value[: len(item.value) - len(item.value.lstrip())]
            trailing = item.value[len(item.value.rstrip()) :]
            contexts.setdefault((value, label), []).append(
                (item.context_before + leading, trailing + item.context_after)
            )
    proposals = tuple(Proposal(value, label, tuple(pair)) for (value, label), pair in contexts.items())
    return ParsedResponse(proposals, len(output.entities), ineligible)


def context_matches(text: str, value: str, start: int, context_before: str, context_after: str) -> bool:
    """Whether the occurrence of ``value`` at ``start`` in ``text`` has ``context_before`` right before it and
    ``context_after`` right after it, both exactly as written. Both empty match only when ``value`` is the whole
    ``text``."""
    if not context_before and not context_after and value != text:
        return False
    return text.endswith(context_before, 0, start) and text.startswith(context_after, start + len(value))


def place_proposals(
    *, canonical_text: str, source_view: SourceView, parsed: ParsedResponse, seed_values: Collection[str]
) -> _Placed:
    """Locate each proposal in the source view (``locate``): located, else ``known`` when its value is a seed
    observation's text, else ``unlocated``. A value located at ``exact`` also gets each occurrence with a particle
    attached (``attached_spans``), spanned over the value at tier ``attached``; the validator judges those.

    A value located at ``exact`` is context-verified when the context of any of its items matches any of its exact
    occurrences (``context_matches``); every exact occurrence then carries the mark, which ``augmenter_values=
    "protect"`` requires. Nothing is asked again when no context matches."""
    if source_view.end_position > len(canonical_text):
        raise ValueError("augmentation source view exceeds canonical text")
    view_text = canonical_text[source_view.span.slice]
    placed: list[PlacedProposal] = []
    occurrences: list[_GroundedOccurrence] = []
    for index, proposal in enumerate(parsed.proposals, start=1):
        location = locate(view_text, proposal.value)
        if location is None:
            placement = Placement.known if proposal.value in seed_values else Placement.unlocated
            placed.append(PlacedProposal(value=proposal.value, label=proposal.label, placement=placement))
            continue
        verified: bool | None = None
        spans = [(span, location.tier) for span in location.spans]
        if location.tier is LocateTier.exact:
            verified = any(
                context_matches(view_text, proposal.value, span.start, before, after)
                for span in location.spans
                for before, after in proposal.contexts
            )
            spans += [
                (span, LocateTier.attached)
                for span in attached_spans(view_text, proposal.value)
                if span not in location.spans
            ]
        placed.append(
            PlacedProposal(
                value=proposal.value,
                label=proposal.label,
                placement=Placement.located,
                tier=location.tier,
                occurrences=len(spans),
                context_verified=verified,
            )
        )
        occurrences.extend(
            _GroundedOccurrence(
                span=span.shifted(source_view.start_position),
                label=proposal.label,
                item_index=index,
                tier=tier,
                context_verified=verified if tier is LocateTier.exact else None,
            )
            for span, tier in spans
        )
    return _Placed(
        grounded_entities=PlacedProposals(entities=placed, items=parsed.items, ineligible=parsed.ineligible),
        occurrences=tuple(occurrences),
    )


def _to_detection_result(
    *,
    canonical_text: str,
    source_view: SourceView,
    occurrences: tuple[_GroundedOccurrence, ...],
    detection_result_id: str,
    source_instance: str,
) -> DetectionResult:
    """Assign source-ordered observation IDs after grounding and retry finish."""
    # One observation per (span, label key); on a collision the lowest tier wins, so the protect rule does not depend
    # on the order the model wrote its items in.
    unique: dict[tuple[Span, str], _GroundedOccurrence] = {}
    for occurrence in sorted(occurrences, key=lambda o: (_TIER_RANK[o.tier], o.item_index)):
        unique.setdefault((occurrence.span, normalize_entity_label(occurrence.label)), occurrence)
    ordered_occurrences = sorted(
        unique.values(),
        key=lambda occurrence: (occurrence.span, normalize_entity_label(occurrence.label), occurrence.item_index),
    )
    observations = tuple(
        Observation(
            detection_result_id=detection_result_id,
            observation_id=f"o{observation_index}",
            source_text_ref=source_view.source_text_ref,
            value=canonical_text[occurrence.span.slice],
            label=occurrence.label,
            start_position=occurrence.span.start,
            end_position=occurrence.span.end,
            source_kind=SOURCE_KIND_AUGMENTER,
            source_instance=source_instance,
            admission_route=AdmissionRoute.llm_validation,
            locate_tier=occurrence.tier,
            context_verified=occurrence.context_verified,
        )
        for observation_index, occurrence in enumerate(ordered_occurrences, start=1)
    )
    return DetectionResult(
        detection_result_id=detection_result_id,
        source_view=source_view,
        source_kind=SOURCE_KIND_AUGMENTER,
        source_instance=source_instance,
        observations=observations,
    )


def _prepare_augmentation(
    *,
    row: dict[str, Any],
    allowed_entity_labels: list[str] | None,
    excluded_entity_labels: list[str],
) -> _PreparedAugmentation:
    """Prepare the inputs for one row's augmentation."""
    canonical_text = str(row.get(COL_TEXT, ""))
    return _PreparedAugmentation(
        canonical_text=canonical_text,
        source_view=SourceView(
            source_text_ref=SourceTextRef(record_id=str(row.get(RECORD_ID_COLUMN, "")), field_id=COL_TEXT),
            start_position=0,
            end_position=len(canonical_text),
        ),
        label_policy=EffectiveLabelPolicy.from_labels(
            allowed_labels=allowed_entity_labels,
            excluded_labels=excluded_entity_labels,
        ),
    )


async def augment_row_async(
    *,
    row: dict[str, Any],
    prompt_template: str,
    model_alias: str,
    facade: Any,
    allowed_entity_labels: list[str] | None,
    excluded_entity_labels: list[str],
    system_prompt: str | None = None,
    max_conversation_restarts: int = 0,
    max_correction_steps: int = 0,
    enabled: bool = True,
    regex_constrained_entity_labels: list[str] | None = None,
    configured_entity_labels: list[str] | None = None,
    response_format: _ResponseFormatSwitch | None = None,
    max_reply_chars: int = _DEFAULT_MAX_REPLY_CHARS,
    view_chars: int | None = None,
    step: str = COL_AUGMENTED_ENTITIES,
) -> dict[str, Any]:
    """Generate, parse and place one row's augmentation output as observations for the validator.

    A text longer than ``view_chars`` is read in views (``split_views``), one augmenter call each; see
    ``_augment_views_async``. A text at or under it, or a ``view_chars`` of None, is one call over the whole text.
    """
    prepared = _prepare_augmentation(
        row=row,
        allowed_entity_labels=allowed_entity_labels,
        excluded_entity_labels=excluded_entity_labels,
    )
    if not enabled:
        row[COL_AUGMENTATION_ATTEMPTS] = "[]"
        return _store_disabled_augmentation(row=row, prepared=prepared, model_alias=model_alias)
    text = prepared.canonical_text
    template = _PROMPT_ENV.from_string(prompt_template)

    def request(read: str) -> dict[str, Any]:
        options = {"response_format": _RESPONSE_FORMAT} if response_format is not None and response_format.send else {}
        return _request(
            recipe=_RECIPE,
            prompt=template.render(**{**row, COL_TEXT: read}),
            system_prompt=system_prompt,
            purpose="entity-augmentation",
            max_conversation_restarts=max_conversation_restarts,
            max_correction_steps=max_correction_steps,
            max_reply_chars=max_reply_chars,
            **options,
        )

    views = plan_reads(text, view_chars, facade, request)
    if len(views) > 1:
        grounded_entities, detection_result, mode = await _augment_views_async(
            views=views,
            row=row,
            prompt_template=prompt_template,
            prepared=prepared,
            step=step,
            facade=facade,
            response_format=response_format,
            system_prompt=system_prompt,
            model_alias=model_alias,
            max_conversation_restarts=max_conversation_restarts,
            max_correction_steps=max_correction_steps,
            max_reply_chars=max_reply_chars,
            regex_constrained_labels=regex_constrained_entity_labels or (),
            configured_labels=configured_entity_labels or (),
        )
        return _store_augmentation_lifecycle(
            row=row,
            grounded_entities=grounded_entities,
            detection_result=detection_result,
            response_format_mode=mode,
        )
    grounded_entities, detection_result, mode = await _generate_and_place_async(
        facade=facade,
        response_format=response_format,
        prompt=template.render(**row),
        system_prompt=system_prompt,
        canonical_text=prepared.canonical_text,
        source_view=prepared.source_view,
        model_alias=model_alias,
        max_conversation_restarts=max_conversation_restarts,
        max_correction_steps=max_correction_steps,
        max_reply_chars=max_reply_chars,
        policy=prepared.label_policy,
        regex_constrained_labels=regex_constrained_entity_labels or (),
        configured_labels=configured_entity_labels or (),
        seed_values=_seed_values(row),
    )
    row[COL_AUGMENTATION_ATTEMPTS] = view_trace(
        views, [ViewOutcome(views[0], None, 1)], [range(len(detection_result.observations))]
    )
    return _store_augmentation_lifecycle(
        row=row,
        grounded_entities=grounded_entities,
        detection_result=detection_result,
        response_format_mode=mode,
    )


_MODE_RANK: dict[ResponseFormatMode, int] = {"unconstrained": 0, "sent": 1, "ignored": 2, "fallback": 3}


@dataclass(frozen=True)
class _ViewPlacement:
    """One view's reply, parsed and placed: its pairs and every occurrence it located, at Record offsets."""

    placed: PlacedProposals
    occurrences: tuple[_GroundedOccurrence, ...]
    mode: ResponseFormatMode
    contexts: dict[tuple[str, str], tuple[tuple[str, str], ...]]
    """Each pair's item contexts as written, for context verification on the Record text."""


async def _augment_views_async(
    *,
    views: list[ViewRange],
    row: dict[str, Any],
    prompt_template: str,
    prepared: _PreparedAugmentation,
    step: str,
    facade: Any,
    response_format: _ResponseFormatSwitch | None,
    system_prompt: str | None,
    model_alias: str,
    max_conversation_restarts: int,
    max_correction_steps: int,
    max_reply_chars: int,
    regex_constrained_labels: Iterable[str],
    configured_labels: Iterable[str],
) -> tuple[PlacedProposals, DetectionResult, ResponseFormatMode]:
    """One augmenter call per view, each prompt showing the view's read range, gathered in view order.

    Each view's values are located on its read range (``place_proposals``). The views' occurrences are not merged by
    view or by score: one occurrence per span and label is published, chosen by the fields admission reads (see
    ``_merge_view_placements``), so an occurrence in an overlap is published once. A reply that is not
    valid augmenter output after the call's own restarts is asked again once (``call_per_view``); a view that fails
    again fails the Record with an error naming the step and the view. A provider error propagates unchanged.
    """
    text = prepared.canonical_text
    seed_values = _seed_values(row)

    async def one(view: ViewRange) -> _ViewPlacement:
        view_row = {**row, COL_TEXT: text[view.read_start : view.read_end]}
        try:
            output, mode = await _call_async(
                facade,
                response_format,
                prompt=_PROMPT_ENV.from_string(prompt_template).render(**view_row),
                system_prompt=system_prompt,
                purpose="entity-augmentation",
                max_conversation_restarts=max_conversation_restarts,
                max_correction_steps=max_correction_steps,
                max_reply_chars=max_reply_chars,
            )
        except ModelGenerationValidationFailureError as exc:
            raise ViewReplyError(type(exc).__name__) from exc
        parsed = parse_response(
            output,
            policy=prepared.label_policy,
            regex_constrained_labels=regex_constrained_labels,
            configured_labels=configured_labels,
        )
        source_view = prepared.source_view.model_copy(
            update={"start_position": view.read_start, "end_position": view.read_end}
        )
        placed = place_proposals(canonical_text=text, source_view=source_view, parsed=parsed, seed_values=seed_values)
        return _ViewPlacement(
            placed=placed.grounded_entities,
            occurrences=placed.occurrences,
            mode=mode,
            contexts={(p.value, p.label): p.contexts for p in parsed.proposals},
        )

    max_parallel = max(1, int(getattr(facade, "max_parallel_requests", 1) or 1))
    outcomes = await call_per_view(views, one, step=step, max_parallel=max_parallel)
    grounded, occurrences = _merge_view_placements([outcome.value for outcome in outcomes], views=views, text=text)
    result = _to_detection_result(
        canonical_text=text,
        source_view=prepared.source_view,
        occurrences=occurrences,
        detection_result_id=AUGMENTATION_DETECTION_RESULT_ID,
        source_instance=model_alias,
    )
    # Link each surviving observation to all its supporting reads, including overlap duplicates.
    indices = {(o.span, normalize_entity_label(o.label)): i for i, o in enumerate(result.observations)}
    support = [
        sorted(
            {
                indices[key]
                for occurrence in outcome.value.occurrences
                if not touches_cut_edge(outcome.view, occurrence.span.start, occurrence.span.end, text_length=len(text))
                and (key := (occurrence.span, normalize_entity_label(occurrence.label))) in indices
            }
        )
        for outcome in outcomes
    ]
    row[COL_AUGMENTATION_ATTEMPTS] = view_trace(views, outcomes, support)
    mode = max((outcome.value.mode for outcome in outcomes), key=_MODE_RANK.__getitem__)
    return grounded, result, mode


def _merge_view_placements(
    per_view: list[_ViewPlacement], *, views: Sequence[ViewRange], text: str
) -> tuple[PlacedProposals, tuple[_GroundedOccurrence, ...]]:
    """The views' pairs as one trace, and one occurrence per span and label, in view order.

    An occurrence that touches a view's read edge inside the Record (``touches_cut_edge``) is dropped: a read edge is
    an arbitrary offset, so it may be part of a longer word ("Ann" in a cut "Annual"); a view that reads the
    occurrence whole reports it.

    A pair keeps its first-seen place. It is ``located`` when an occurrence of it survives, at the best tier of those
    occurrences (``attached`` counts as ``exact``), else ``known`` when any view found it known, else ``unlocated``.
    A pair located at ``exact`` is context-verified when the context of one of its items, from any view, matches one
    of its surviving exact occurrences on the Record text; every one of its exact occurrences then carries the mark,
    as a single call over the whole text marks them.

    Two views can report the same span and label (an overlap, or two pairs placing one word). They are not merged by
    view order or by score: the occurrence admission would protect wins, the better locate tier first (``exact``
    before ``attached``, ``word`` and ``narrow``), then a verified context. A pair's ``occurrences`` count its spans
    after that choice. Item numbers are renumbered by the pair's place in the merged trace.
    """
    order: dict[tuple[str, str], int] = {}
    views_of: dict[tuple[str, str], list[PlacedProposal]] = {}
    contexts: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for view in per_view:
        for proposal in view.placed.entities:
            key = (proposal.value, proposal.label)
            order.setdefault(key, len(order) + 1)
            views_of.setdefault(key, []).append(proposal)
            contexts.setdefault(key, []).extend(view.contexts.get(key, ()))
    surviving: list[tuple[tuple[str, str], _GroundedOccurrence]] = [
        ((proposal.value, proposal.label), occurrence)
        for view_range, view in zip(views, per_view, strict=True)
        for occurrence, proposal in _occurrence_pairs(view)
        if not touches_cut_edge(view_range, occurrence.span.start, occurrence.span.end, text_length=len(text))
    ]
    verified_pairs = {
        key
        for key, occurrence in surviving
        if occurrence.tier is LocateTier.exact
        and any(context_matches(text, key[0], occurrence.span.start, b, a) for b, a in contexts[key])
    }
    best: dict[tuple[Span, str], tuple[tuple[int, int, int], tuple[str, str], _GroundedOccurrence]] = {}
    for key, occurrence in surviving:
        verified = occurrence.tier is LocateTier.exact and key in verified_pairs
        rank = (_TIER_RANK[occurrence.tier], 0 if verified else 1, order[key])
        slot = (occurrence.span, normalize_entity_label(occurrence.label))
        if slot not in best or rank < best[slot][0]:
            best[slot] = (rank, key, occurrence)
    kept: dict[tuple[str, str], list[_GroundedOccurrence]] = {key: [] for key in order}
    for _rank, key, occurrence in sorted(best.values(), key=lambda entry: (entry[2].span, entry[0])):
        kept[key].append(occurrence)
    pair_tiers: dict[tuple[str, str], list[LocateTier]] = {}
    for key, occurrence in surviving:
        tier = LocateTier.exact if occurrence.tier is LocateTier.attached else occurrence.tier
        pair_tiers.setdefault(key, []).append(tier)
    entities: list[PlacedProposal] = []
    occurrences: list[_GroundedOccurrence] = []
    for key, index in order.items():
        value, label = key
        if key not in pair_tiers:
            known = any(p.placement is Placement.known for p in views_of[key])
            entities.append(
                PlacedProposal(value=value, label=label, placement=Placement.known if known else Placement.unlocated)
            )
            continue
        tier = min(pair_tiers[key], key=_TIER_RANK.__getitem__)
        verified = key in verified_pairs if tier is LocateTier.exact else None
        entities.append(
            PlacedProposal(
                value=value,
                label=label,
                placement=Placement.located,
                tier=tier,
                occurrences=len(kept[key]),
                context_verified=verified,
            )
        )
        occurrences.extend(
            _GroundedOccurrence(
                span=o.span,
                label=o.label,
                item_index=index,
                tier=o.tier,
                context_verified=verified if o.tier is LocateTier.exact else None,
            )
            for o in kept[key]
        )
    return (
        PlacedProposals(
            entities=entities,
            items=sum(view.placed.items for view in per_view),
            ineligible=sum(view.placed.ineligible for view in per_view),
        ),
        tuple(occurrences),
    )


def _occurrence_pairs(view: _ViewPlacement) -> Iterable[tuple[_GroundedOccurrence, PlacedProposal]]:
    """Each occurrence a view located, with the pair that produced it (``item_index`` counts the view's pairs from
    1)."""
    for occurrence in view.occurrences:
        yield occurrence, view.placed.entities[occurrence.item_index - 1]


def _seed_values(row: dict[str, Any]) -> frozenset[str]:
    """The text of every seed observation (detector and regex) in ``row``, for ``known``; none before the detector
    has run."""
    if COL_SEED_DETECTION_RESULT not in row:
        return frozenset()
    return frozenset(o.value for o in load_seed_detection_results(row).observations)


def _store_disabled_augmentation(
    *, row: dict[str, Any], prepared: _PreparedAugmentation, model_alias: str
) -> dict[str, Any]:
    """Publish an empty lifecycle when every configured label is regex-only."""
    return _store_augmentation_lifecycle(
        row=row,
        grounded_entities=PlacedProposals(),
        detection_result=_to_detection_result(
            canonical_text=prepared.canonical_text,
            source_view=prepared.source_view,
            occurrences=(),
            detection_result_id=AUGMENTATION_DETECTION_RESULT_ID,
            source_instance=model_alias,
        ),
    )


async def _generate_and_place_async(
    *,
    facade: Any,
    response_format: _ResponseFormatSwitch | None = None,
    prompt: str,
    system_prompt: str | None,
    canonical_text: str,
    source_view: SourceView,
    model_alias: str,
    max_conversation_restarts: int,
    max_correction_steps: int,
    max_reply_chars: int = _DEFAULT_MAX_REPLY_CHARS,
    policy: EffectiveLabelPolicy,
    regex_constrained_labels: Iterable[str] = (),
    configured_labels: Iterable[str] = (),
    seed_values: Collection[str] = (),
) -> tuple[PlacedProposals, DetectionResult, ResponseFormatMode]:
    """One augmenter call, parsed and placed: no correction call follows, whatever was left unlocated."""
    output, mode = await _call_async(
        facade,
        response_format,
        prompt=prompt,
        system_prompt=system_prompt,
        purpose="entity-augmentation",
        max_conversation_restarts=max_conversation_restarts,
        max_correction_steps=max_correction_steps,
        max_reply_chars=max_reply_chars,
    )
    parsed = parse_response(
        output, policy=policy, regex_constrained_labels=regex_constrained_labels, configured_labels=configured_labels
    )
    placed = place_proposals(
        canonical_text=canonical_text, source_view=source_view, parsed=parsed, seed_values=seed_values
    )
    result = _to_detection_result(
        canonical_text=canonical_text,
        source_view=source_view,
        occurrences=placed.occurrences,
        detection_result_id=AUGMENTATION_DETECTION_RESULT_ID,
        source_instance=model_alias,
    )
    return placed.grounded_entities, result, mode


def _store_augmentation_lifecycle(
    *,
    row: dict[str, Any],
    grounded_entities: PlacedProposals,
    detection_result: DetectionResult,
    response_format_mode: ResponseFormatMode | None = None,
) -> dict[str, Any]:
    """Publish the placed pairs and the augmenter's observations; the validator decides them with the detector's
    (``load_seed_detection_results``)."""
    row[COL_AUGMENTED_ENTITIES] = grounded_entities.model_dump(mode="json")
    row[COL_AUGMENTATION_DETECTION_RESULT] = detection_result.model_dump(mode="json")
    row[COL_AUGMENTATION_RESPONSE_FORMAT] = response_format_mode
    return row
