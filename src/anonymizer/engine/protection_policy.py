# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The release decisions Replace and Rewrite share, named once.

``missed_repeat`` is the one situation whose answer depends on the mode; it returns a ``RepeatHandling``. The
others have a fixed answer: a record fails with one of the ``FailureReason`` members, a Rewrite row is flagged for
review by one of the ``ReviewFlag`` members and stays met, and Rewrite withholds a final
candidate that fails a privacy check, whose privacy evaluation had no usable response, or whose privacy evaluation
left a question unanswered. The fact checks that feed these decisions stay with their verifiers. The enums are
``StrEnum``: a member equals, hashes and serialises as its string, so reasons and flags stay plain codes wherever they
are read.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from enum import StrEnum
from typing import Literal

Mode = Literal["replace", "rewrite"]

_REWRITE_ROUND_RE = re.compile(r"rewrite-(evaluate|repair)-\d+")


class RepeatHandling(StrEnum):
    """What happens to a reported value that occurs in the text outside every kept span."""

    FAIL = "fail"
    RELEASE = "release"


class FailureReason(StrEnum):
    """Every reason a failed record can carry that Anonymizer itself sets: the protection graph's (an operation's
    failure or a rejected mention) and the release policy's. A model error, a custom detector's failure or a runner
    override may still give free text (``FailedRecord.reason``). The graph package imports nothing outside itself, so
    it writes its codes as strings; ``tests/engine/test_protection_policy.py`` keeps them in this set."""

    INVALID_OUTPUT = "invalid_output"
    """An operation returned a value that is not its declared outputs."""
    MENTION_NOT_ON_TARGET = "mention_not_on_target"
    MENTION_OUT_OF_RANGE = "mention_out_of_range"
    MENTION_SLICE_MISMATCH = "mention_slice_mismatch"
    MENTION_UNLABELLED = "mention_unlabelled"
    MISSING_OUTPUT = "missing_output"
    """An invocation operation returned ``None`` for the record."""
    NO_ELIGIBLE_PATH = "no_eligible_path"
    """A graph branch selector returned a key that names none of its arms."""
    OVER_LIMIT = "over_limit"
    OVERLAPPING_OUTPUT_OWNERSHIP = "overlapping_output_ownership"
    RAISED = "raised"
    """An operation raised for the record."""
    DISPOSITION_UNAVAILABLE = "disposition_unavailable"
    """A kept Rewrite record has no text because no sensitivity disposition response was usable."""
    REWRITE_UNAVAILABLE = "rewrite_unavailable"
    """A kept Rewrite record has no text because no rewrite response was usable."""
    REPAIR_UNAVAILABLE = "repair_unavailable"
    """A kept Rewrite record has no text because no repair response was usable."""
    UNSPANNED_VALUE = "unspanned_value"
    """A Replace row with a custom detector's missed repeat, or with a repeat no added span can cover, fails with it."""
    DROPPED_OUTPUT = "dropped_output"
    """A record a custom detector neither answered nor failed fails at ``detect`` with it."""
    UNPLACED_OUTPUT = "unplaced_output"
    """An input record that no placed row of an override runner's output answers fails with it."""


class FailureStep(StrEnum):
    """The step names Anonymizer gives a failed record besides a workflow's own name (``FailedRecord.step``).

    Each member carries the run-summary failure-count field it counts under (``count_field``). A member still equals,
    formats and is stored as its plain step name.
    """

    count_field: str

    def __new__(cls, value: str, count_field: str) -> FailureStep:
        member = str.__new__(cls, value)
        member._value_ = value
        member.count_field = count_field
        return member

    DETECT = "detect", "entity_detection"
    ENTITY_DETECTION = "entity-detection", "entity_detection"
    LATENT_ENTITY_DETECTION = "latent-entity-detection", "latent_detection"
    # Replace, Rewrite and the verifiers' steps have no run-summary field of their own, so they count as unknown.
    IDENTITY_RESOLUTION = "identity-resolution", "unknown"
    REPLACE = "replace", "unknown"
    REPLACE_MAP_GENERATION = "replace-map-generation", "replace_map_generation"
    SUBSTITUTE_MAP = "substitute-map", "replace_map_generation"
    REWRITE = "rewrite", "unknown"
    REWRITE_PIPELINE = "rewrite-pipeline", "rewrite_pipeline"
    REWRITE_COMBINED = "rewrite-combined", "rewrite_pipeline"
    REWRITE_LABEL_CLASSIFICATION = "rewrite-label-classification", "rewrite_pipeline"
    REWRITE_FINAL_JUDGE = "rewrite-final-judge", "rewrite_final_judge"
    VERIFY_NO_ORIGINAL = "verify-no-original", "unknown"
    VERIFY_PATCHES = "verify-patches", "unknown"

    @classmethod
    def count_of(cls, step: str) -> str:
        """The run-summary field a failed record's step counts under: a member's ``count_field``, ``rewrite_evaluate`` or
        ``rewrite_repair`` for a numbered Rewrite round, and ``unknown`` for any other step."""
        try:
            return cls(step).count_field
        except ValueError:
            round_ = _REWRITE_ROUND_RE.fullmatch(step)
            return f"rewrite_{round_.group(1)}" if round_ else "unknown"


class ReviewFlag(StrEnum):
    """The Rewrite metrics that flag a met row for review. Substitute output sets ``placeholder_in_text`` the same way,
    and its verifier ``verify-placeholder-in-text`` reports it as an advisory check."""

    UNDETECTED_VALUE_KEPT = "undetected_value_kept"
    PLACEHOLDER_IN_TEXT = "placeholder_in_text"
    AUGMENTER_UNLOCATED = "augmenter_unlocated"  # the augmenter proposed a value not found in the text


class ReviewFinding(StrEnum):
    """One thing an advisory check found in a released row, named for what was found. A finding never changes
    qualification or release. Declaration order is the order ``findings(row)`` reports them in."""

    DETECTED_VALUE_IN_OUTPUT = "detected_value_in_output"
    """``no_detected_value_added`` failed: a detected value occurs in the output text."""
    VARIANT_KEPT = "variant_kept"
    """``undetected_value_kept`` failed: a variant of a detected value that detection did not span is kept, as
    Replace replaces spans only."""
    PLACEHOLDER_IN_OUTPUT = "placeholder_in_output"
    """``placeholder_in_text`` failed: Substitute placed a placeholder of its own, minted where a substitute collided
    with a value in the record. It leaks nothing; read the row."""
    COULD_NOT_ASSESS = "could_not_assess"
    """An advisory check could not decide for the row, including a stale assessment. It is not the row's
    qualification (``not_assessed`` there means no check is required)."""

    @classmethod
    def of(cls, check: str, status: str) -> ReviewFinding | None:
        """The finding an advisory with this check and status reports, or None."""
        return _FINDINGS.get((check, status))


# The one table from an advisory (check, status) to its finding; every other advisory reports none.
_FINDINGS: dict[tuple[str, str], ReviewFinding] = {
    ("no_detected_value_added", "failed"): ReviewFinding.DETECTED_VALUE_IN_OUTPUT,
    ("no_detected_value_added", "could_not_assess"): ReviewFinding.COULD_NOT_ASSESS,
    (ReviewFlag.UNDETECTED_VALUE_KEPT.value, "failed"): ReviewFinding.VARIANT_KEPT,
    (ReviewFlag.UNDETECTED_VALUE_KEPT.value, "could_not_assess"): ReviewFinding.COULD_NOT_ASSESS,
    (ReviewFlag.PLACEHOLDER_IN_TEXT.value, "failed"): ReviewFinding.PLACEHOLDER_IN_OUTPUT,
    (ReviewFlag.PLACEHOLDER_IN_TEXT.value, "could_not_assess"): ReviewFinding.COULD_NOT_ASSESS,
}


# The advisory checks a finding can come from, in table order.
ADVISORY_CHECKS: tuple[str, ...] = tuple(dict.fromkeys(check for check, _ in _FINDINGS))


def advisory_checks_ran(advisories: Iterable[Iterable[tuple[str, str]]]) -> tuple[str, ...]:
    """The advisory checks (``ADVISORY_CHECKS``) that any row's advisories, one (check, status) iterable per row,
    report, in ``ADVISORY_CHECKS`` order."""
    seen = {check for row in advisories for check, _ in row}
    return tuple(c for c in ADVISORY_CHECKS if c in seen)


def findings_of(advisories: Iterable[tuple[str, str]], checks: Iterable[str] = ()) -> tuple[ReviewFinding, ...]:
    """The findings of a row's advisories, given as (check, status) pairs: each once, in ``ReviewFinding`` order. Each of
    ``checks`` (the advisory checks the run ran) that the row has no advisory for reads ``could_not_assess``."""
    pairs = list(advisories)
    missing = set(checks) - {check for check, _ in pairs}
    found = {f for check, status in pairs if (f := ReviewFinding.of(check, status)) is not None}
    if missing:
        found.add(ReviewFinding.COULD_NOT_ASSESS)
    return tuple(f for f in ReviewFinding if f in found)


def missed_repeat(mode: Mode) -> RepeatHandling:
    """What happens to a reported value that occurs in the text outside every kept span.

    Replace replaces spans only: every occurrence must be spanned, so the row fails with
    ``FailureReason.UNSPANNED_VALUE`` (the built-in detector spans its own missed repeats before it returns). Rewrite
    passes it to the rewriter in its replacement view.
    """
    return RepeatHandling.RELEASE if mode == "rewrite" else RepeatHandling.FAIL
