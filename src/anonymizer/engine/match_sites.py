# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every call of a text-matching or identity primitive in the package, with the check it serves and its rule.

Data only: nothing imports this module at runtime. ``tests/test_match_sites.py`` scans the source and fails when a
call is added, removed or changes rule without a matching row in ``SITE_RULES``, when a row's rule is not one its
check allows (``CHECKS``), and when the docs table "Which matching rule each check uses"
(``docs/concepts/detection.md``) differs from the checks' ``docs`` rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Rule(StrEnum):
    """How a call matches or keys a value. The first three mirror ``MatchMode`` member for member."""

    EXACT = "exact"  # ``MatchMode.EXACT``: as spelled, whole words
    FOLDED = "folded"  # ``MatchMode.FOLDED``, and ``normalized``: case and accents folded, whole words
    CASELESS = "caseless"  # ``MatchMode.CASELESS``: casefold and collapsed whitespace, whole words
    PLAIN = "plain"  # plain substring, no word edges
    BY_MODE = "by_mode"  # the mode the caller passes in
    VALUE_KEY = "value_key"  # ``folds.value_key``: casefold and collapsed whitespace
    LABEL_KEY = "label_key"  # ``folds.label_key``: stripped and casefolded
    CASEFOLD = "casefold"  # an ad hoc ``.casefold()``
    NFC = "nfc"  # ``unicodedata.normalize("NFC", ...)``
    WORD_REGEX = "word_regex"  # a regex with ``\w``, ``\W`` or ``\b`` edges
    SLICE = "slice"  # the exact source slice of a span (``entity_spans``)
    LONGEST_FIRST = "longest_first"  # longest span first, then earliest start
    GEOMETRY = "geometry"  # span geometry: containment, overlap, straddle


class MatchSite(StrEnum):
    """The check a call serves."""

    REPEAT = "repeat"
    REPEAT_LABEL = "repeat_label"
    UNSPANNED = "unspanned"
    UNSPANNED_PAIRS = "unspanned_pairs"
    FORWARDER = "forwarder"
    REPLACE_ADVISORY = "replace_advisory"
    REWRITE_LEFTOVERS = "rewrite_leftovers"
    LEFTOVERS_REPORT = "leftovers_report"
    LEAK_METRIC = "leak_metric"
    DISPLAY = "display"
    JUDGE_LITERAL = "judge_literal"
    GROUNDING = "grounding"
    VALUE_IDENTITY = "value_identity"
    LABEL_IDENTITY = "label_identity"
    PLACEHOLDER = "placeholder"
    DETECTOR_ECHO = "detector_echo"
    OVERLAP = "overlap"
    ERROR_REDACTION = "error_redaction"
    NOT_A_VALUE_MATCH = "not_a_value_match"


@dataclass(frozen=True)
class Check:
    """A check's allowed rules, its rows in the docs table (check, where it runs, rule, what a match does; none for
    an internal check), and the pull requests that set its rule."""

    rules: frozenset[Rule]
    docs: tuple[tuple[str, str, str, str], ...] = ()
    decided_in: tuple[int, ...] = ()


R = Rule
S = MatchSite

CHECKS: dict[MatchSite, Check] = {
    S.REPEAT: Check(
        frozenset({R.EXACT, R.PLAIN, R.SLICE, R.GEOMETRY}),
        (
            (
                "Repeat spans",
                "detection",
                "exact; a one-character value in a script without spaces matches anywhere",
                "adds a span",
            ),
        ),
        (451,),
    ),
    S.REPEAT_LABEL: Check(frozenset({R.FOLDED}), (), (451,)),
    S.UNSPANNED: Check(
        frozenset({R.EXACT}), (("`unspanned_value`", "detection", "exact", "fails the row at `detect`"),), (432, 451)
    ),
    S.UNSPANNED_PAIRS: Check(
        frozenset({R.FOLDED}),
        (("Unspanned pairs", "detection", "folded", "listed in the replacement view; nothing is edited"),),
        (432,),
    ),
    S.FORWARDER: Check(frozenset({R.BY_MODE, R.PLAIN, R.SLICE})),
    S.REPLACE_ADVISORY: Check(
        frozenset({R.FOLDED}),
        (
            ("`no_detected_value_added`", "Replace", "folded", "advisory"),
            ("`undetected_value_kept`", "Replace, Rewrite", "folded", "advisory in Replace, review flag in Rewrite"),
        ),
        (426,),
    ),
    S.REWRITE_LEFTOVERS: Check(
        frozenset({R.FOLDED, R.SLICE}),
        (("`replacements_applied`", "Rewrite", "folded", "fails the check; the text is withheld"),),
        (426,),
    ),
    S.LEFTOVERS_REPORT: Check(
        frozenset({R.FOLDED, R.SLICE}), (("`result.leftovers(row)`", "results", "folded", "reported"),), (426,)
    ),
    S.LEAK_METRIC: Check(frozenset({R.FOLDED}), (("Measured leak count", "measurement", "folded", "metric"),)),
    S.DISPLAY: Check(
        frozenset({R.FOLDED, R.EXACT}),
        (("Display map fallback", "display", "folded for originals, exact for substitutes", "highlighted"),),
        (478,),
    ),
    S.JUDGE_LITERAL: Check(
        frozenset({R.CASELESS, R.WORD_REGEX, R.CASEFOLD, R.VALUE_KEY}),
        (
            (
                "Coverage judge's literal filter",
                "evaluation",
                "caseless, then `\\w` word tokens",
                "the candidate is dropped",
            ),
        ),
        (478,),
    ),
    S.GROUNDING: Check(frozenset({R.PLAIN})),
    S.VALUE_IDENTITY: Check(
        frozenset({R.VALUE_KEY}),
        (
            (
                "Same value (Session, Hash, Substitute)",
                "Replace",
                "casefold plus collapsed whitespace",
                "one substitute or token",
            ),
        ),
        (381, 408),
    ),
    S.LABEL_IDENTITY: Check(frozenset({R.LABEL_KEY})),
    S.PLACEHOLDER: Check(frozenset({R.CASEFOLD, R.WORD_REGEX}), (), (408,)),
    S.DETECTOR_ECHO: Check(frozenset({R.CASEFOLD})),
    S.OVERLAP: Check(
        frozenset({R.LONGEST_FIRST, R.GEOMETRY}),
        (("Overlapping detections", "detection", "longest first, then earliest start", "the loser is dropped"),),
        (305, 432),
    ),
    S.ERROR_REDACTION: Check(frozenset({R.VALUE_KEY, R.WORD_REGEX}), (), (494,)),
    S.NOT_A_VALUE_MATCH: Check(frozenset({R.WORD_REGEX, R.NFC})),
}

# Each site per file: (enclosing qualname, primitive, rule, the check it serves).
_SITES: dict[str, tuple[tuple[str, str, Rule, MatchSite], ...]] = {
    "config/entity_labels.py": (("normalize_entity_label", "label_key", R.LABEL_KEY, S.LABEL_IDENTITY),),
    "config/replace_strategies.py": (
        ("Hash.replace", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("names_the_key", "label_key", R.LABEL_KEY, S.LABEL_IDENTITY),
    ),
    "engine/detection/augmentation.py": (("_ground_item", "_find_exact_occurrences", R.PLAIN, S.GROUNDING),),
    "engine/detection/backend.py": (
        ("_GlinerDetectionBackend.to_detection_result", ".casefold", R.CASEFOLD, S.DETECTOR_ECHO),
    ),
    "engine/detection/candidates.py": (("reconcile_candidates", "_rank_candidates", R.LONGEST_FIRST, S.OVERLAP),),
    "engine/detection/chunked_validation.py": (
        ("build_validation_conflict_groups", "group_overlapping_spans", R.GEOMETRY, S.OVERLAP),
    ),
    "engine/detection/custom_columns.py": (
        ("merge_and_build_candidates", "reconcile_candidates", R.LONGEST_FIRST, S.OVERLAP),
    ),
    "engine/detection/detect_step.py": (
        ("accepted_mentions", "covered_spans", R.GEOMETRY, S.OVERLAP),
        ("normalize_row", "covered_spans", R.GEOMETRY, S.OVERLAP),
        ("normalize_row", "values_outside_spans", R.EXACT, S.UNSPANNED),
        ("unspanned_pairs", "values_outside_spans", R.FOLDED, S.UNSPANNED_PAIRS),
        ("values_outside_spans", "count_values", R.BY_MODE, S.FORWARDER),
        ("values_outside_spans", "entity_spans", R.SLICE, S.FORWARDER),
        ("values_outside_spans", "matcher", R.BY_MODE, S.FORWARDER),
        ("values_outside_spans", "plain_outside", R.PLAIN, S.FORWARDER),
    ),
    "engine/detection/postprocess.py": (
        ("build_conflict_aware_tagged_text", "group_overlapping_spans", R.GEOMETRY, S.OVERLAP),
    ),
    "engine/detection/regex_detection.py": (
        ("_validate_email", "unicodedata.normalize", R.NFC, S.NOT_A_VALUE_MATCH),
        ("_validate_url", "unicodedata.normalize", R.NFC, S.NOT_A_VALUE_MATCH),
    ),
    "engine/detection/repeat_spans.py": (
        ("first_labels", "normalized", R.FOLDED, S.REPEAT_LABEL),
        ("repeat_spans", "count_values", R.EXACT, S.REPEAT),
        ("repeat_spans", "entity_spans", R.SLICE, S.REPEAT),
        ("repeat_spans", "matcher", R.EXACT, S.REPEAT),
        ("repeat_spans", "normalized", R.FOLDED, S.REPEAT_LABEL),
        ("repeat_spans", "plain_outside", R.PLAIN, S.REPEAT),
        ("repeat_spans", "relation", R.GEOMETRY, S.REPEAT),
    ),
    "engine/edits.py": (("Edits.admit", "group_overlapping_spans", R.GEOMETRY, S.OVERLAP),),
    "engine/evaluation/entity_coverage_judge.py": (
        ("<module>", "re.compile", R.WORD_REGEX, S.JUDGE_LITERAL),
        ("_coverage_token_list", ".casefold", R.CASEFOLD, S.JUDGE_LITERAL),
        ("_deduplicate_candidate_values", "value_key", R.VALUE_KEY, S.JUDGE_LITERAL),
        ("_filter_nonliteral_entities", "matcher", R.CASELESS, S.JUDGE_LITERAL),
    ),
    "engine/graph_core/session.py": (
        ("SessionView.__init__", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("SessionView.assigned_elsewhere", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("SessionView.assigned_to_other_value", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("SessionView.is_original", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
    ),
    "engine/ndd/model_loader.py": (
        ("_quotes_any", "re.search", R.WORD_REGEX, S.ERROR_REDACTION),
        ("_quotes_any", "value_key", R.VALUE_KEY, S.ERROR_REDACTION),
        ("_scalar_texts", "value_key", R.VALUE_KEY, S.ERROR_REDACTION),
    ),
    "engine/prompt_utils.py": (("<module>", "re.compile", R.WORD_REGEX, S.NOT_A_VALUE_MATCH),),
    "engine/replace/llm_replace_workflow.py": (
        ("LlmReplaceWorkflow.generate_validated_maps", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_collision_safe_synthetic", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_fold_replacement_maps", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_fold_replacement_maps.collides_in_view", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_fold_replacement_maps.render", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_placeholder_pattern", ".casefold", R.CASEFOLD, S.PLACEHOLDER),
        ("_placeholder_pattern", "re.compile", R.WORD_REGEX, S.PLACEHOLDER),
        ("is_placeholder", ".casefold", R.CASEFOLD, S.PLACEHOLDER),
        ("placeholder_in_text", ".casefold", R.CASEFOLD, S.PLACEHOLDER),
    ),
    "engine/replace/route.py": (
        ("_verify_no_original", "count_values", R.FOLDED, S.REPLACE_ADVISORY),
        ("_verify_undetected_kept", "count_values", R.FOLDED, S.REPLACE_ADVISORY),
    ),
    "engine/rewrite/rewrite_workflow.py": (
        ("rewrite_leftovers", "count_values", R.FOLDED, S.REWRITE_LEFTOVERS),
        ("rewrite_leftovers", "entity_spans", R.SLICE, S.REWRITE_LEFTOVERS),
    ),
    "engine/rewrite/sensitivity_disposition.py": (
        ("_normalize_identity_format", "unicodedata.normalize", R.NFC, S.NOT_A_VALUE_MATCH),
    ),
    "interface/display.py": (
        ("_build_original_entities_from_map", "_entities_from_map", R.FOLDED, S.DISPLAY),
        ("_build_replaced_entities_from_map", "_entities_from_map", R.EXACT, S.DISPLAY),
        ("_entities_from_map", "matcher", R.BY_MODE, S.FORWARDER),
        ("_entities_from_map", "occurrences", R.PLAIN, S.FORWARDER),
    ),
    "interface/results.py": (
        ("_DisplayMixin.leftovers", "count_values", R.FOLDED, S.LEFTOVERS_REPORT),
        ("_DisplayMixin.leftovers", "entity_spans", R.SLICE, S.LEFTOVERS_REPORT),
    ),
    "measurement/metrics/rewrite.py": (("_values_in_output", "matcher", R.FOLDED, S.LEAK_METRIC),),
}

# (path under ``src/anonymizer``, enclosing qualname, primitive, rule) -> the check it serves.
SITE_RULES: dict[tuple[str, str, str, Rule], MatchSite] = {
    (path, qualname, primitive, rule): check
    for path, rows in _SITES.items()
    for qualname, primitive, rule, check in rows
}
