# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The validator that judges detection candidates, chosen on `Detect.validator` by its `kind`."""

from __future__ import annotations

from typing import Annotated, Any, Literal

import cyclopts
from pydantic import BeforeValidator, Field

from anonymizer.config.base import FrozenConfig

VALIDATOR_KINDS: tuple[str, ...] = ("llm",)
"""The `kind` tags `Detect.validator` accepts."""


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

    # One kind today, so it is not a flag; a second kind makes `--validator.kind` the flag that selects it.
    kind: Annotated[Literal["llm"], cyclopts.Parameter(parse=False)] = "llm"
    max_entities_per_call: int = Field(
        default=100,
        gt=0,
        description=(
            "Target maximum number of candidate entities per validator LLM call. "
            "Overlapping alternatives stay in one chunk; a group larger than this target "
            "is sent alone with a warning. Chunks are dispatched round-robin across the validator pool."
        ),
    )
    excerpt_window_chars: int = Field(
        default=500,
        gt=0,
        description=(
            "Number of characters to include before and after a chunk's entity span when "
            "building the text excerpt sent to the validator. Bounds the prompt context the "
            "validator sees per chunk; it is NOT the LLM's context window limit."
        ),
    )


Validator = Annotated[
    LLMValidator,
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
