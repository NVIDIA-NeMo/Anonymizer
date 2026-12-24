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
    """How a call matches or keys a value. The first four mirror ``MatchMode`` member for member."""

    EXACT = "exact"  # ``MatchMode.EXACT``: as spelled, whole words
    FOLDED = "folded"  # ``MatchMode.FOLDED``, and ``normalized``: case and accents folded, whole words
    CASELESS = "caseless"  # ``MatchMode.CASELESS``: casefold and collapsed whitespace, whole words
    NARROW = "narrow"  # ``MatchMode.NARROW``: case kept, NFC and whitespace runs collapsed, whole words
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
    LOCATE = "locate"  # ``value_matching.locate``: the first of EXACT, the start of a longer word, NARROW
    ATTACHED = "attached"  # ``value_matching.is_attached_occurrence``: plain occurrences with a short particle attached


class MatchSite(StrEnum):
    """The check a call serves."""

    REPEAT = "repeat"
    REPEAT_LABEL = "repeat_label"
    UNSPANNED = "unspanned"
    UNSPANNED_PAIRS = "unspanned_pairs"
    FORWARDER = "forwarder"
    REPLACE_ADVISORY = "replace_advisory"
    SUBSTITUTE_IDENTIFIERS = "substitute_identifiers"
    SUBSTITUTE_IDENTIFIER_OVERLAP = "substitute_identifier_overlap"
    SUBSTITUTE_BINDING = "substitute_binding"
    SUBSTITUTE_TEXT = "substitute_text"
    REWRITE_NAMES = "rewrite_names"
    REWRITE_LEFTOVERS = "rewrite_leftovers"
    REWRITE_BASELINE = "rewrite_baseline"
    REWRITE_SELECTION = "rewrite_selection"
    LEFTOVERS_REPORT = "leftovers_report"
    LEAK_METRIC = "leak_metric"
    ENTITY_METRIC = "entity_metric"
    DISPLAY_ORIGINALS = "display_originals"
    DISPLAY_SUBSTITUTES = "display_substitutes"
    JUDGE_LITERAL = "judge_literal"
    JUDGE_APPLIED_PAIRS = "judge_applied_pairs"
    GROUNDING = "grounding"
    VALUE_IDENTITY = "value_identity"
    LABEL_IDENTITY = "label_identity"
    PLACEHOLDER = "placeholder"
    DETECTOR_ECHO = "detector_echo"
    OVERLAP_RECONCILE = "overlap_reconcile"
    ADMITTED_COVERAGE = "admitted_coverage"
    NESTED_SPANS = "nested_spans"
    EDIT_CONFLICTS = "edit_conflicts"
    OVERLAP_GROUPING = "overlap_grouping"
    ERROR_REDACTION = "error_redaction"
    INSERTED_LABEL = "inserted_label"
    NOT_A_VALUE_MATCH = "not_a_value_match"


@dataclass(frozen=True)
class Check:
    """A check's allowed rules and its rows in the docs table: check, where it runs, rule, what a match does. An
    internal check has no row."""

    rules: frozenset[Rule]
    docs: tuple[tuple[str, str, str, str], ...] = ()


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
    ),
    S.REPEAT_LABEL: Check(frozenset({R.VALUE_KEY, R.LABEL_KEY})),
    S.UNSPANNED: Check(
        frozenset({R.EXACT}), (("`unspanned_value`", "detection (Replace)", "exact", "fails the row at `detect`"),)
    ),
    S.UNSPANNED_PAIRS: Check(
        frozenset({R.FOLDED}),
        (("Unspanned pairs", "detection", "folded", "listed in the replacement view; nothing is edited"),),
    ),
    S.FORWARDER: Check(frozenset({R.BY_MODE, R.PLAIN, R.SLICE})),
    S.REPLACE_ADVISORY: Check(
        frozenset({R.FOLDED}),
        (
            ("`no_detected_value_added`", "Replace", "folded", "advisory"),
            ("`undetected_value_kept`", "Replace, Rewrite", "folded", "advisory in Replace, review flag in Rewrite"),
        ),
    ),
    S.SUBSTITUTE_IDENTIFIERS: Check(
        frozenset({R.FOLDED, R.LABEL_KEY}),
        (
            (
                "Another record's identifier in a substitute",
                "Replace (Substitute)",
                "folded; labels compared stripped and casefolded",
                "the mention falls back to its own proposal, and to a placeholder when that holds one too",
            ),
        ),
    ),
    S.SUBSTITUTE_TEXT: Check(
        frozenset({R.FOLDED, R.SLICE}),
        (
            (
                "A substitute its own record holds outside every detected span",
                "Replace (Substitute)",
                "folded",
                "the slot takes a placeholder; under a stable Session the mention first falls back to its own proposal",
            ),
            (
                "A substitute the text of a record missing from detection holds",
                "Replace (Substitute)",
                "folded",
                "the slot takes a placeholder; under a stable Session the mention first falls back to its own proposal",
            ),
        ),
    ),
    # Which placed substitute an identifier match in the rendered record overlaps (record mode).
    S.SUBSTITUTE_IDENTIFIER_OVERLAP: Check(frozenset({R.GEOMETRY})),
    # Which identity declarations touch a Substitute mention before assignment.
    S.SUBSTITUTE_BINDING: Check(frozenset({R.GEOMETRY})),
    S.REWRITE_SELECTION: Check(
        frozenset({R.NFC, R.CASEFOLD, R.WORD_REGEX}),
        (
            (
                "Released alternative comparison",
                "Rewrite (opt-in)",
                "Unicode alphanumeric runs after NFC and case folding",
                "excludes detected terms and source name cues from the comparison",
            ),
        ),
    ),
    S.REWRITE_LEFTOVERS: Check(
        frozenset({R.FOLDED, R.SLICE}),
        (("`replacements_applied`", "Rewrite", "folded", "fails the check; the text is withheld"),),
    ),
    S.REWRITE_NAMES: Check(
        frozenset({R.NARROW, R.NFC, R.CASEFOLD}),
        (
            (
                "Retained source names",
                "Rewrite (opt-in)",
                "NFC whole words, case folded only after an honorific or in a matching name pair",
                "requests a local mask for matched names",
            ),
            (
                "Retained email components",
                "Rewrite (opt-in)",
                "NFC and lowercasing for addresses, mailboxes in addresses and complete domains",
                "requests a local mask for matched email components",
            ),
        ),
    ),
    S.REWRITE_BASELINE: Check(
        frozenset({R.PLAIN}),
        (
            (
                "Rewrite baseline",
                "Rewrite",
                "case-sensitive substring, no word edges",
                "a value to replace that has no span of its own and occurs outside every substitute keeps Rewrite "
                "from starting from the replaced text",
            ),
        ),
    ),
    S.LEFTOVERS_REPORT: Check(
        frozenset({R.FOLDED, R.SLICE}), (("`result.leftovers(row)`", "results", "folded", "reported"),)
    ),
    S.LEAK_METRIC: Check(frozenset({R.FOLDED}), (("Measured leak count", "measurement", "folded", "metric"),)),
    S.ENTITY_METRIC: Check(frozenset({R.GEOMETRY})),
    S.DISPLAY_ORIGINALS: Check(
        frozenset({R.FOLDED}), (("Display map fallback, originals", "display", "folded", "highlighted"),)
    ),
    S.DISPLAY_SUBSTITUTES: Check(
        frozenset({R.EXACT}), (("Display map fallback, substitutes", "display", "exact", "highlighted"),)
    ),
    S.JUDGE_APPLIED_PAIRS: Check(frozenset({R.SLICE})),
    S.JUDGE_LITERAL: Check(
        frozenset({R.CASELESS, R.WORD_REGEX, R.CASEFOLD, R.VALUE_KEY}),
        (
            (
                "Coverage judge's candidates",
                "evaluation",
                "caseless for the literal filter, then `\\w` word tokens for coverage",
                "a candidate with no caseless match in the text is dropped; one whose tokens match a detected value "
                "counts as covered",
            ),
        ),
    ),
    S.GROUNDING: Check(frozenset({R.LOCATE, R.ATTACHED})),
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
    ),
    S.LABEL_IDENTITY: Check(frozenset({R.LABEL_KEY})),
    S.PLACEHOLDER: Check(frozenset({R.CASEFOLD, R.WORD_REGEX})),
    S.DETECTOR_ECHO: Check(frozenset({R.CASEFOLD})),
    S.OVERLAP_RECONCILE: Check(
        frozenset({R.LONGEST_FIRST, R.GEOMETRY}),
        (("Overlapping detections", "detection", "longest first, then earliest start", "the loser is dropped"),),
    ),
    S.ADMITTED_COVERAGE: Check(
        frozenset({R.GEOMETRY}),
        (
            (
                "`admitted_matches_covered`",
                "Replace (Redact, Hash, Substitute)",
                "a regex match dropped as an overlap loser must lie inside the joined spans of the applied edits",
                "an uncovered character fails the check; a bound Record is withheld",
            ),
            (
                "`admitted_matches_covered`",
                "Rewrite",
                "a regex match dropped as an overlap loser must lie inside the joined spans of the detected entities",
                "an uncovered character fails the check; the field is withheld, a repaired one included",
            ),
        ),
    ),
    S.NESTED_SPANS: Check(
        frozenset({R.GEOMETRY}),
        (
            (
                "Nested labelled spans",
                "detection",
                "a labelled span wins over a span it contains; of identical spans, the first labelled one",
                "the inner span is dropped; in Rewrite its value stays in the replacement view",
            ),
        ),
    ),
    S.EDIT_CONFLICTS: Check(
        frozenset({R.GEOMETRY}),
        (
            (
                "Overlapping edits",
                "Replace, Rewrite, tagged text, display",
                "the order the caller's policy gives; Replace keeps the earlier span, and the outer one at the same "
                "start",
                "the blocked edit is not applied",
            ),
        ),
    ),
    S.OVERLAP_GROUPING: Check(frozenset({R.GEOMETRY})),
    S.ERROR_REDACTION: Check(frozenset({R.VALUE_KEY, R.WORD_REGEX})),
    S.INSERTED_LABEL: Check(frozenset({R.PLAIN})),
    S.NOT_A_VALUE_MATCH: Check(frozenset({R.WORD_REGEX, R.NFC})),
}

# Each site per file: (enclosing qualname, primitive, rule, the check it serves).
_SITES: dict[str, tuple[tuple[str, str, Rule, MatchSite], ...]] = {
    "config/entity_labels.py": (("normalize_entity_label", "label_key", R.LABEL_KEY, S.LABEL_IDENTITY),),
    "config/replace_strategies.py": (
        ("Hash.replace", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("Substitute._validated_pool", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("names_the_key", "label_key", R.LABEL_KEY, S.LABEL_IDENTITY),
    ),
    "engine/detection/augmentation.py": (
        ("place_proposals", "locate", R.LOCATE, S.GROUNDING),
        ("place_proposals", "attached_spans", R.ATTACHED, S.GROUNDING),
    ),
    "engine/detection/backend.py": (("screen_raw_entity", ".casefold", R.CASEFOLD, S.DETECTOR_ECHO),),
    "engine/detection/candidates.py": (
        ("reconcile_candidates", "_rank_candidates", R.LONGEST_FIRST, S.OVERLAP_RECONCILE),
        ("reconcile_candidates", ".overlaps", R.GEOMETRY, S.OVERLAP_RECONCILE),
    ),
    "engine/detection/chunked_validation.py": (
        ("build_validation_conflict_groups", "group_overlapping_spans", R.GEOMETRY, S.OVERLAP_GROUPING),
    ),
    "engine/detection/custom_columns.py": (
        ("merge_and_build_candidates", "reconcile_candidates", R.LONGEST_FIRST, S.OVERLAP_RECONCILE),
    ),
    "engine/detection/detect_step.py": (
        ("mention_entries", "covered_spans", R.GEOMETRY, S.NESTED_SPANS),
        ("normalize_row", "covered_spans", R.GEOMETRY, S.NESTED_SPANS),
        ("normalize_row", "values_outside_spans", R.EXACT, S.UNSPANNED),
        ("unspanned_pairs", "values_outside_spans", R.FOLDED, S.UNSPANNED_PAIRS),
        ("values_outside_spans", "count_values", R.BY_MODE, S.FORWARDER),
        ("values_outside_spans", "entity_spans", R.SLICE, S.FORWARDER),
        ("values_outside_spans", "matcher", R.BY_MODE, S.FORWARDER),
        ("values_outside_spans", "plain_outside", R.PLAIN, S.FORWARDER),
    ),
    "engine/detection/postprocess.py": (
        ("build_conflict_aware_tagged_text", "group_overlapping_spans", R.GEOMETRY, S.OVERLAP_GROUPING),
    ),
    "engine/detection/regex_detection.py": (
        ("_validate_email", "unicodedata.normalize", R.NFC, S.NOT_A_VALUE_MATCH),
        ("_validate_url", "unicodedata.normalize", R.NFC, S.NOT_A_VALUE_MATCH),
    ),
    "engine/detection/ledger.py": (
        ("_position", "label_key", R.LABEL_KEY, S.REPEAT_LABEL),
        ("build_ledger", "first_label", R.LABEL_KEY, S.REPEAT_LABEL),
        ("build_ledger", "value_key", R.VALUE_KEY, S.REPEAT_LABEL),
        ("LedgerEntry.upper_spellings", "label_key", R.LABEL_KEY, S.REPEAT_LABEL),
    ),
    "engine/detection/repeat_spans.py": (
        ("_cover_labels", "relation", R.GEOMETRY, S.REPEAT),
        ("spread", ".crossing", R.GEOMETRY, S.REPEAT),
        ("spread", ".uncovered", R.GEOMETRY, S.REPEAT),
        ("spread", "entity_spans", R.SLICE, S.REPEAT),
        ("spread", "exact_spans", R.EXACT, S.REPEAT),
        ("spread", "matcher", R.EXACT, S.REPEAT),
        ("spread", "plain_outside", R.PLAIN, S.REPEAT),
        ("spread", "straddlers", R.GEOMETRY, S.REPEAT),
    ),
    "engine/edits.py": (("Edits.admit", "group_overlapping_spans", R.GEOMETRY, S.EDIT_CONFLICTS),),
    "engine/evaluation/entity_coverage_judge.py": (
        ("<module>", "re.compile", R.WORD_REGEX, S.JUDGE_LITERAL),
        ("_coverage_token_list", ".casefold", R.CASEFOLD, S.JUDGE_LITERAL),
        ("_deduplicate_candidate_values", "value_key", R.VALUE_KEY, S.JUDGE_LITERAL),
        ("_filter_nonliteral_entities", "matcher", R.CASELESS, S.JUDGE_LITERAL),
    ),
    "engine/evaluation/replace/replace_judge.py": (("applied_pairs", "entity_spans", R.SLICE, S.JUDGE_APPLIED_PAIRS),),
    "engine/graph_core/session.py": (
        ("SessionView.__init__", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("SessionView.assigned_elsewhere", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("SessionView.assigned_to_other_value", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("SessionView.is_original", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("SubstituteDecision.__post_init__", "label_key", R.LABEL_KEY, S.LABEL_IDENTITY),
        ("SubstituteDecision.__post_init__", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_check_reservations", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_validate_entry", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
    ),
    # Repeat detection excludes occurrences already covered and expands across straddling spans.
    "engine/graph_core/span.py": (
        ("Spans.crossing", "straddlers", R.GEOMETRY, S.REPEAT),
        ("Spans.uncovered", ".container_of", R.GEOMETRY, S.REPEAT),
    ),
    "engine/ndd/adapter.py": (("_regex_cause", "re.fullmatch", R.WORD_REGEX, S.NOT_A_VALUE_MATCH),),
    "engine/ndd/model_loader.py": (
        ("_quotes_any", "re.search", R.WORD_REGEX, S.ERROR_REDACTION),
        ("_quotes_any", "value_key", R.VALUE_KEY, S.ERROR_REDACTION),
        ("_scalar_texts", "value_key", R.VALUE_KEY, S.ERROR_REDACTION),
    ),
    "engine/prompt_utils.py": (("<module>", "re.compile", R.WORD_REGEX, S.NOT_A_VALUE_MATCH),),
    "engine/replace/edit_evidence.py": (("assess_leftovers", "count_values", R.FOLDED, S.REPLACE_ADVISORY),),
    "engine/replace/llm_replace_workflow.py": (
        ("LlmReplaceWorkflow.generate_validated_maps", "FoldedValues", R.FOLDED, S.SUBSTITUTE_IDENTIFIERS),
        ("LlmReplaceWorkflow.generate_validated_maps", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_collision_safe_synthetic", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_composed_names", "label_key", R.LABEL_KEY, S.SUBSTITUTE_IDENTIFIERS),
        ("_own_texts", "TextOccurrences", R.FOLDED, S.SUBSTITUTE_TEXT),
        ("_own_texts", "entity_spans", R.SLICE, S.SUBSTITUTE_TEXT),
        ("_fold_replacement_maps", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_fold_replacement_maps.collides_in_view", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_fold_replacement_maps.render", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_filter_replacement_map_to_input_entities", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_has_id_token", "normalized", R.FOLDED, S.SUBSTITUTE_IDENTIFIERS),
        ("_label_kind", "label_key", R.LABEL_KEY, S.SUBSTITUTE_IDENTIFIERS),
        ("_long_enough_to_refuse", "normalized", R.FOLDED, S.SUBSTITUTE_IDENTIFIERS),
        ("_name_like", "label_key", R.LABEL_KEY, S.SUBSTITUTE_IDENTIFIERS),
        ("_placeholder_pattern", ".casefold", R.CASEFOLD, S.PLACEHOLDER),
        ("_placeholder_pattern", "re.compile", R.WORD_REGEX, S.PLACEHOLDER),
        ("is_placeholder", ".casefold", R.CASEFOLD, S.PLACEHOLDER),
        ("placeholder_in_text", ".casefold", R.CASEFOLD, S.PLACEHOLDER),
    ),
    "engine/replace/inserted_labels.py": (("_placeholder_spans", "occurrences", R.PLAIN, S.INSERTED_LABEL),),
    "engine/replace/occurrence_plan.py": (
        ("_name_pairs", "label_key", R.LABEL_KEY, S.SUBSTITUTE_IDENTIFIERS),
        ("match_answers", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("missing_texts", "TextOccurrences", R.FOLDED, S.SUBSTITUTE_TEXT),
        ("own_text", "TextOccurrences", R.FOLDED, S.SUBSTITUTE_TEXT),
        ("_refusal", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_render_value", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_still_held", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("adjacent_refusals", ".overlaps", R.GEOMETRY, S.SUBSTITUTE_IDENTIFIER_OVERLAP),
        ("bind", ".overlaps", R.GEOMETRY, S.SUBSTITUTE_BINDING),
        ("adjacent_refusals", "count_values", R.FOLDED, S.SUBSTITUTE_IDENTIFIERS),
        ("check", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("check_answers", "FoldedValues", R.FOLDED, S.SUBSTITUTE_IDENTIFIERS),
        ("check_answers", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("identifier_hits", ".overlaps", R.GEOMETRY, S.SUBSTITUTE_IDENTIFIER_OVERLAP),
        ("identifier_hits", "count_values", R.FOLDED, S.SUBSTITUTE_IDENTIFIERS),
        ("plan_uses", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("render_copy", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("slot_of", "label_key", R.LABEL_KEY, S.LABEL_IDENTITY),
        ("slot_of", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("values_in", "count_values", R.FOLDED, S.SUBSTITUTE_IDENTIFIERS),
    ),
    "engine/replace/route.py": (
        ("_answer_identifiers", "count_values", R.FOLDED, S.SUBSTITUTE_IDENTIFIERS),
        ("_verify_admitted_covered", ".container_of", R.GEOMETRY, S.ADMITTED_COVERAGE),
        ("_project_guard", "FoldedValues", R.FOLDED, S.SUBSTITUTE_IDENTIFIERS),
        ("_record_identifiers", "FoldedValues", R.FOLDED, S.SUBSTITUTE_IDENTIFIERS),
        ("_record_outputs", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_record_outputs.mint", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("<module>", "FoldedValues", R.FOLDED, S.SUBSTITUTE_IDENTIFIERS),
    ),
    "engine/replace/session_use.py": (
        ("SessionPlan._alternative", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("SessionPlan._eligible", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("SessionPlan._eligible", "FoldedValues", R.FOLDED, S.SUBSTITUTE_TEXT),
        ("SessionPlan.refusal", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("SessionPlan.prepare", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("SessionPlan.settle", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("SessionPlan.settle.mask", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("FrozenUses.decisions", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
    ),
    "engine/rewrite/email_evidence.py": (("_key", "unicodedata.normalize", R.NFC, S.REWRITE_NAMES),),
    "engine/rewrite/name_evidence.py": (
        ("NameEvidence.retained", "matcher", R.NARROW, S.REWRITE_NAMES),
        ("_key", "unicodedata.normalize", R.NFC, S.REWRITE_NAMES),
        ("_key", ".casefold", R.CASEFOLD, S.REWRITE_NAMES),
    ),
    "engine/rewrite/rewrite_workflow.py": (
        ("rewrite_leftovers", "count_values", R.FOLDED, S.REWRITE_LEFTOVERS),
        ("rewrite_leftovers", "entity_spans", R.SLICE, S.REWRITE_LEFTOVERS),
        ("_admitted_metrics", ".container_of", R.GEOMETRY, S.ADMITTED_COVERAGE),
    ),
    "engine/rewrite/rewrite_generation.py": (("_within_substitutes", "re.finditer", R.PLAIN, S.REWRITE_BASELINE),),
    "engine/rewrite/sensitivity_disposition.py": (
        ("_normalize_identity_format", "unicodedata.normalize", R.NFC, S.NOT_A_VALUE_MATCH),
    ),
    "interface/display.py": (
        ("_build_original_entities_from_map", "_entities_from_map", R.FOLDED, S.DISPLAY_ORIGINALS),
        ("_build_replaced_entities_from_map", "_entities_from_map", R.EXACT, S.DISPLAY_SUBSTITUTES),
        ("_entities_from_map", "matcher", R.BY_MODE, S.FORWARDER),
        ("_entities_from_map", "occurrences", R.PLAIN, S.FORWARDER),
    ),
    "interface/results.py": (
        ("_DisplayMixin.leftovers", "count_values", R.FOLDED, S.LEFTOVERS_REPORT),
        ("_DisplayMixin.replacement_map", "value_key", R.VALUE_KEY, S.VALUE_IDENTITY),
        ("_DisplayMixin.leftovers", "entity_spans", R.SLICE, S.LEFTOVERS_REPORT),
    ),
    "interface/rewrite_selection.py": (
        ("_words", "unicodedata.normalize", R.NFC, S.REWRITE_SELECTION),
        ("_words", ".casefold", R.CASEFOLD, S.REWRITE_SELECTION),
        ("_words", "re.findall", R.WORD_REGEX, S.REWRITE_SELECTION),
    ),
    "measurement/metrics/entities.py": (("_entities_match_relaxed", ".overlaps", R.GEOMETRY, S.ENTITY_METRIC),),
    "measurement/metrics/rewrite.py": (("_values_in_output", "matcher", R.FOLDED, S.LEAK_METRIC),),
}

# (path under ``src/anonymizer``, enclosing qualname, primitive, rule) -> the check it serves.
SITE_RULES: dict[tuple[str, str, str, Rule], MatchSite] = {
    (path, qualname, primitive, rule): check
    for path, rows in _SITES.items()
    for qualname, primitive, rule, check in rows
}
