# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The validator that judges detection candidates, chosen on `Detect.validator` by its `kind`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any, Literal

import cyclopts
from pydantic import BeforeValidator, Field, model_validator

from anonymizer.config.base import FrozenConfig

VALIDATOR_KINDS: tuple[str, ...] = ("llm", "custom")
"""The `kind` tags `Detect.validator` accepts."""

FILE_VALIDATOR_KINDS: tuple[str, ...] = ("llm",)
"""The kinds a config file or the CLI can select. A caller's `EntityValidator` is a Python object only."""


def _normalize_validator_kind(value: Any) -> Any:
    """Lowercase a dict's ``kind`` and fill in ``"llm"`` when it is missing.

    A config file and CLI flags are merged as dicts, so ``{"max_entities_per_call": 50}`` must select the one kind.
    """
    if isinstance(value, dict):
        kind = value.get("kind", "llm")
        return {**value, "kind": kind.lower() if isinstance(kind, str) else kind}
    return value


class LLMValidator(FrozenConfig):
    """Validate detection candidates with the `entity_validator` LLM pool, in chunked calls."""

    # Not a flag: the CLI offers one kind, since a caller's EntityValidator is a Python object only.
    kind: Annotated[Literal["llm"], cyclopts.Parameter(parse=False)] = "llm"
    max_entities_per_call: int = Field(
        default=100,
        gt=0,
        description=(
            "Target maximum number of candidate entities per validator LLM call. "
            "Overlapping alternatives stay in one chunk; a group larger than this target "
            "is sent alone with a warning. A chunk whose prompt is over an internal size limit is "
            "split into smaller calls. Chunks are dispatched round-robin across the validator pool."
        ),
    )
    excerpt_window_chars: int = Field(
        default=500,
        gt=0,
        description=(
            "Number of characters to include before and after a chunk's entity spans when "
            "building the text excerpt sent to the validator. It widens the excerpt and does not "
            "bound the prompt: the excerpt also spans everything between the chunk's first and last "
            "entity, and a record sent as one chunk gets its full text instead when that fits an "
            "internal size limit. Prompt size is bounded by that limit, not by this setting."
        ),
    )


class ValidationCandidate(FrozenConfig):
    """One candidate a caller's validator is asked to judge.

    ``start`` and ``end`` are Python string indices (Unicode code points, end exclusive) into the ``text`` passed with
    the candidates, which is the whole record text: ``text[start:end] == value``. ``id`` is opaque and local to one
    call; it is the only identity to answer with. Two candidates may share a value, a range or both, so never
    identify a candidate by its value, label or offsets.
    """

    id: str
    value: str
    label: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    source: str
    """Source kind, such as ``initial_detector`` for GLiNER or ``augmenter`` for an added occurrence."""


class EntityDecision(FrozenConfig):
    """A caller's answer for one candidate, named by the candidate's ``id``."""

    id: str
    decision: Literal["keep", "drop", "reclass"]
    label: str | None = None
    """The new label for ``reclass``; ignored otherwise. A blank label on ``reclass`` keeps the candidate protected."""
    score: float | None = Field(default=None, ge=0.0, le=1.0)


class EntityValidator(FrozenConfig):
    """Base class for a caller's own validator, passed as an instance on ``Detect.validator``.

    Subclass it and implement :meth:`validate_candidates`. It replaces the LLM validator for the whole run. It is a
    Python object only: a config file and the CLI cannot select it, and an exported workflow refuses it.

    Contract, per record with at least one candidate (a record with none makes no call):

    - The call gets the whole record text and every candidate requiring validation, each with an opaque request-local
      id. Located augmenter occurrences join this call. A matching detector span and label share one decision with
      the augmenter. Locally accepted regex matches bypass validation.
    - By default, your validator decides whether to drop augmenter values. Set ``augmenter_values="protect"`` on
      ``Detect`` to keep exact, context-verified occurrences with configured labels even if you drop them.
    - Answer at most once per id. A candidate with no answer stays protected (it is kept as detected).
    - An answer whose id was not given is ignored with a warning; the candidate it may have meant stays protected.
    - Two answers for one id fail the record, as does an exception or a return value that is not a sequence of
      ``EntityDecision``. A failed record is reported in ``failed_records`` and none of its text is released. The
      exception's text is not repeated in the failure reason.

    ``validate_candidates`` is synchronous and may run on several threads at once, so it must be thread-safe.
    """

    kind: Annotated[Literal["custom"], cyclopts.Parameter(parse=False)] = "custom"

    @model_validator(mode="before")
    @classmethod
    def _require_subclass_instance(cls, data: Any) -> Any:
        target = type(data) if isinstance(data, EntityValidator) else cls
        if target is EntityValidator:
            raise ValueError(
                "subclass EntityValidator and pass an instance from Python; a mapping or file cannot select it"
            )
        if target.validate_candidates is EntityValidator.validate_candidates:
            raise ValueError("an EntityValidator subclass must implement validate_candidates")
        return data

    def validate_candidates(self, text: str, candidates: tuple[ValidationCandidate, ...]) -> Sequence[EntityDecision]:
        """Judge ``candidates`` found in ``text``; return one ``EntityDecision`` per candidate id."""
        raise NotImplementedError(f"{type(self).__name__} must implement validate_candidates")


Validator = Annotated[
    LLMValidator | EntityValidator,
    Field(discriminator="kind"),
    BeforeValidator(_normalize_validator_kind),
]

REMOVED_DETECT_FIELDS: frozenset[str] = frozenset(
    {"validation_max_entities_per_call", "validation_excerpt_window_chars"}
)
"""`Detect` keys that moved onto `Detect.validator`."""


def removed_detect_fields_message(removed: list[str]) -> str:
    """The error for removed `Detect` keys, naming where each one moved."""
    moved = ", ".join(f"{name} -> {name.removeprefix('validation_')}" for name in removed)
    return (
        f"{', '.join(removed)} moved to Detect.validator: use validator=LLMValidator(...) ({moved}); "
        "in YAML, detect.validator; on the CLI, --validator.<field>."
    )
