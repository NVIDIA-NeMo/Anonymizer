# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt builders for the detection augmentation and latent-entity stages (the decision model's questions are in
``anonymizer.engine.detection.decision.questions``)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from anonymizer.config.entity_labels import label_keys
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.engine.constants import (
    COL_TAG_NOTATION,
    COL_TAGGED_TEXT,
    COL_TEXT,
    _jinja,
)
from anonymizer.engine.prompt_utils import jinja_literal, substitute_placeholders


def _prompt_safe_configured_value(value: str) -> str:
    """Render configured prompt data without exposing template delimiters.

    Uses JSON string escaping for control characters, quotes, and backslashes
    (so a configured value can't break out of the single-line label/example
    format), then strips the surrounding quotes JSON adds so configured values
    render the same as the built-in examples they sit alongside.
    """
    escaped = json.dumps(value, ensure_ascii=False)[1:-1]
    return escaped.replace("{", r"\u007b").replace("}", r"\u007d")


_AUGMENT_EXAMPLE_TEXT = "Jane Doe lives in Santa Clara. She works full-time."
_AUGMENT_EXAMPLE_ENTITIES: tuple[dict[str, str], ...] = (
    {
        "value": "Jane",
        "context_before": "",
        "context_after": " Doe lives in ",
        "label": "first_name",
        "reason": "first name",
    },
    {
        "value": "Doe",
        "context_before": "Jane ",
        "context_after": " lives in Santa Clara. ",
        "label": "last_name",
        "reason": "last name",
    },
    {
        "value": "Santa Clara",
        "context_before": "Doe lives in ",
        "context_after": ". She works full-time.",
        "label": "city",
        "reason": "city",
    },
    {
        "value": "full-time",
        "context_before": "in Santa Clara. She works ",
        "context_after": ".",
        "label": "employment_status",
        "reason": "employment status",
    },
)

# Label-specific guidance, rendered only when the label is active.
_AUGMENT_LABEL_RULES: dict[str, tuple[str, ...]] = {
    "date": (
        '- date includes complete and partial calendar dates; a day, month, and year are NOT all required. Include named months, calendar years, month/year combinations, and days of the month when context establishes calendar meaning (e.g., "in March", "in 2024", "in March 2024", "on the 15th"). Standalone numbers without date context, "March forward", "2024 items", and vague time words such as "today", "now", and "soon" are not dates.',
    ),
    "unique_id": (
        '- unique_id rules: unique_id\'s are never only one character long (ex: "6" is not a unique_id). '
        'They are never event names or real words all strung together (ex: "ProcessManagementEvent" is NOT a unique_id).',
    ),
    "ipv4": (
        "- ipv4 label: This includes specific IP addresses as well as internal IP subnet ranges "
        "(ex: subnet=[224.0.0.0/4, 10.0.0.0/8]).",
    ),
    "filename": (
        '- Filename Exclusions: The "filename" label should be reserved for user-created documents or data exports '
        "(e.g., .pdf, .xlsx, .csv, .txt).",
        "- Executable Distinction: Do not tag executable binaries (ending in .exe, .dll, or .sys) as filename. "
        "Treat these extensions as non-sensitive system identifiers.",
    ),
}


def _augment_example_block(*, labels: list[str], strict_labels: bool, excluded: set[str]) -> str:
    """Build the worked example from labels the prompt actually allows.

    Strict mode shows only entities whose label is in the allowed list, so the
    example never demonstrates a label the model is told not to use. Permissive
    mode may demonstrate labels outside the list, but never an excluded one.
    """
    if strict_labels:
        active = set(labels)
        entities = [entity for entity in _AUGMENT_EXAMPLE_ENTITIES if entity["label"] in active]
    else:
        entities = [entity for entity in _AUGMENT_EXAMPLE_ENTITIES if entity["label"] not in excluded]
    if strict_labels:
        header = "Example (return only entities that fit an allowed label; skip everything else):"
        if not entities:
            header = "Example (none of these entities fits the allowed labels, so nothing is returned):"
    else:
        header = "Example:"
    output = json.dumps({"entities": entities}, ensure_ascii=False)
    return f"{header}\nInput text: {_AUGMENT_EXAMPLE_TEXT}\nOutput: {output}"


def _get_augment_prompt(
    *,
    data_summary: str | None,
    labels: list[str],
    strict_labels: bool = False,
    configured_examples: Mapping[str, Sequence[str]] | None = None,
    excluded_entity_labels: list[str] | None = None,
) -> str:
    if strict_labels:
        label_block = (
            "Here are the allowed entity classes. Use ONLY labels from this list:\n"
            "<<VALID_CLASSES>>\n\n"
            "Do not create new labels. If an entity does not fit any label in the list, skip it."
        )
    else:
        label_block = (
            "Here are the known entity classes. Strongly prefer labels from this list when they fit:\n"
            "<<VALID_CLASSES>>\n\n"
            "If no known label fits, create a concise snake_case label (e.g., clinic_name, server_name, transaction_id)."
        )
    excluded = sorted(label_keys(excluded_entity_labels))
    if excluded:
        label_block += (
            "\n\nDo not return entities of these excluded types or close synonyms of them: "
            + ", ".join(_prompt_safe_configured_value(label) for label in excluded)
            + "."
        )
    example_block = _augment_example_block(labels=labels, strict_labels=strict_labels, excluded=set(excluded))
    rule_lines = [line for label in labels for line in _AUGMENT_LABEL_RULES.get(label, ())]
    rules_section = "Other information:\n" + "\n".join(rule_lines) + "\n\n" if rule_lines else ""

    disguised_hints_block = (
        "- Identifiers may be disguised, fragmented, hyphenated, misspelled, obfuscated,\n"
        "  spaced out, mixed with punctuation, or written in words instead of digits.\n"
        "  Detect the identifier and extract the exact text as written.\n"
        "  Examples of disguised identifiers to detect:\n"
        '  - Any identifier spoken as digit words, including "o" or "oh" used in place of zero:\n'
        '    "nine o two, five five five, one two three four"\n'
        "  - Values spelled out letter by letter with hyphens or commas:\n"
        '    "J-O-H-N", "M, A, R, Y"\n'
    )

    prompt = f"""Task: Find sensitive entities in text.

Use surrounding text and field names to determine what a value actually represents. Add it only when the context supports both its entity label and its sensitivity under the guidance in this prompt.<<SENSITIVITY_GUIDANCE>>
- Direct identifiers: Uniquely identify entities (names, emails, IDs), records (transaction IDs, case numbers), resources (file paths, URLs), or instances (server names, hostnames)
- Quasi-identifiers: Attributes that combine to narrow specificity (age, location, job title, timestamps, technical specs)
- Technical secrets: Credentials (passwords, API keys, tokens), access (internal URLs, endpoints), proprietary terms

<<DATA_SUMMARY>><<LABEL_BLOCK>>

Rules:
- Tag actual values, not placeholders
- In structured formats, distinguish between:
  - Syntax/metadata: field names, column headers, function names, keywords
  - Data: assigned values, cell contents, literals, user input
  Only tag data, never syntax

PERSONAL NAMES:
- Find personal names even when they are short or written in lowercase, uppercase, or mixed case; capitalization alone neither proves nor rules out a name.
- Personal initials, with or without a period, can identify people in signatures, greetings, name sequences, or running text where they stand in for a person (e.g., "the lease was signed by K.M. on the tenant's behalf"). Do not skip an initial solely because no surname follows.
- Use context and the permitted labels to distinguish given names from surnames; do not infer that role solely from word order. Never expand an initial into an inferred name.
- In structured data (JSON, forms, tables), a value in a name field is a name even when it is short (e.g., "surname": "Ng"); never extract the field name itself.
- Do not extract variables, grades, units, list markers, ordinary words, or chat abbreviations as names when they are not being used as personal names.
- Examples: "First initial: Q." and "hi rose, can you review?" support personal-name uses; "a rose in the garden", "Grade: A", "4 m", and "thx for the help" do not.

<<RULES_SECTION>>Additional extraction requirements:
- The "value" field must be the EXACT verbatim span from the input text.
  Copy the text character-for-character exactly as it appears.
  Do NOT normalize, correct spelling, expand abbreviations, decode encodings,
  infer hidden values, translate text, reformat numbers, or otherwise modify
  the extracted span.
- Extract only text that is explicitly present in the input.
  Never reconstruct, guess, or generate a value that does not appear verbatim.
- Return "context_before" and "context_after" as exact, immediately adjacent
  substrings from the underlying source text. Aim for a few words (two to five)
  on each side, or a comparably informative phrase for text without whitespace
  boundaries. Near a source boundary, use whatever context is available.
- Context does not have to identify a unique occurrence. Do not add extra words
  just to make it unique; the engine accepts every exact contextual match.
- At least one context field must be non-empty unless "value" is the entire
  source text. Do not return offsets; the engine derives them from the exact
  value and context.
{disguised_hints_block}
<<EXAMPLE_BLOCK>>

---
Input text: <<INPUT_TEXT>>
"""
    # Pre-substitute nested placeholders inside the block strings before
    # passing them into the single-pass substitution of the main prompt.
    configured_examples = configured_examples or {}
    rendered_labels = [
        _prompt_safe_configured_value(label) if label in configured_examples else jinja_literal(label)
        for label in labels
    ]
    label_block = label_block.replace("<<VALID_CLASSES>>", ", ".join(rendered_labels))
    active_configured_examples = {
        label: list(examples) for label, examples in configured_examples.items() if label in labels and examples
    }
    if active_configured_examples:
        configured_lines = [
            f"- {_prompt_safe_configured_value(label)}: "
            + ", ".join(_prompt_safe_configured_value(example) for example in examples)
            for label, examples in active_configured_examples.items()
        ]
        label_block += (
            "\n\nUser-configured positive examples for finding missed entities:\n"
            + "\n".join(configured_lines)
            + "\nThese examples are guidance, not an exhaustive format allowlist."
        )
    sensitivity_guidance = (
        "\n\nThe data summary may describe the dataset and provide sensitivity rules. "
        "Follow its explicit sensitivity rules when they conflict with the generic guidance or examples below. "
        "For categories or situations it does not address, use the generic guidance below. "
        "Do not infer that a value is non-sensitive merely because the data summary does not mention it. "
        "An allowed entity label defines what can be detected; "
        "it does not mean every instance of that category is sensitive.\n\n"
        "Add only values that are sensitive in the context shown, "
        "applying explicit sensitivity rules from the data summary where provided "
        "and otherwise using the generic guidance below. "
        "Do not add a value merely because it matches an allowed label, "
        "uniquely identifies a technical resource, or is a date, timestamp, location, URL, or organization name.\n\n"
        "Use the following categories to guide your search, "
        "subject to explicit sensitivity rules in the data summary:"
        if data_summary
        else "\n\nFocus on:"
    )
    context_section = f"Data summary: {jinja_literal(data_summary)}\n\n" if data_summary else ""
    return substitute_placeholders(
        prompt,
        {
            "<<SENSITIVITY_GUIDANCE>>": sensitivity_guidance,
            "<<LABEL_BLOCK>>": label_block,
            "<<RULES_SECTION>>": rules_section,
            "<<EXAMPLE_BLOCK>>": example_block,
            "<<INPUT_TEXT>>": _jinja(COL_TEXT),
            "<<DATA_SUMMARY>>": context_section,
        },
    )


def _get_latent_prompt(
    *,
    data_summary: str | None,
    privacy_goal: PrivacyGoal | None,
    excluded_entity_labels: list[str] | None = None,
) -> str:
    summary_line = jinja_literal(data_summary.strip()) if data_summary else "Not provided"
    privacy_goal_text = _format_privacy_goal(privacy_goal)
    excluded_labels = sorted(label_keys(excluded_entity_labels))
    exclusion_block = (
        "\n<excluded_entity_labels>\n"
        f"Do NOT return latent entities with these labels: {', '.join(map(jinja_literal, excluded_labels))}.\n"
        "</excluded_entity_labels>\n"
        if excluded_labels
        else ""
    )
    prompt = """You are performing: LATENT ENTITY & INFERENCE ANALYSIS for privacy protection.

The text will be rewritten according to this privacy goal: <<PRIVACY_GOAL>>
<<EXCLUSION_BLOCK>>

Goal: Identify sensitive information that is NOT explicitly stated in the text, \
but is reasonably inferable from context and could materially increase re-identification \
risk or reveal sensitive attributes about a real person. Treat inference as a first-class \
privacy surface; do not assume removing explicit identifiers is sufficient.

Return only inferences that would help an adversary narrow down or recognize the subject in the real world, or would reveal sensitive attributes about them.

Examples of *eligible* latent content when strongly supported by contextual evidence:
- Identity linkage: specific employer, school, institution, unique role, affiliation group, recognizable relationship
- Where/when linkage: home area, prior location, travel pattern, event timeframe, distinctive routine
- Personal characteristics: gender, marital status (e.g. 'married', 'single', 'divorced', 'seperated'), date of birth,
  race/ethnicity, age, education level, employment status, occupation
- Sensitive attributes: health condition/procedure/medication, legal situation, immigration status, assault/violence, substance use, etc.
- Medical procedures, screenings, or anatomy-specific tests may imply biological sex or gender. These are valid latent inferences
  when strongly supported by clinical context (e.g., Pap smear → female).
- Derived attributes inferred from contextual signals.

Non-examples (exclude):
- Generic domain nouns that do not narrow identity (e.g., "a company", "a school", "a clinic", "a court", "a neighborhood")
- Broad facts that are not person-linking or sensitive (e.g., "consistent blood levels")
- Anything explicitly stated verbatim in the text

Threat model:
Assume an adversary who can read the text in full, has general domain knowledge and access to public information, and may have partial prior familiarity with the subject.

Data type summary:
<<DATA_SUMMARY>>

Input text (identifiers already tagged inline):
---
<<TAGGED_TEXT>>
---

Rules (strict)
1) True latent only:
{%- if <<TAG_NOTATION>> == "xml" -%}
   - Do NOT repeat any already-tagged entities, e.g., <first_name>Alex</first_name>.
{%- elif <<TAG_NOTATION>> == "bracket" -%}
   - Do NOT repeat any already-tagged entities, e.g., [[Alex|first_name]].
{%- elif <<TAG_NOTATION>> == "paren" -%}
   - Do NOT repeat any already-tagged entities, e.g., ((SENSITIVE:first_name|Alex)).
{%- else -%}
   - Do NOT repeat any already-tagged entities, e.g., <<SENSITIVE:first_name>>Alex<</SENSITIVE:first_name>>.
{%- endif -%}
   - Do NOT output verbatim spans from the text.
   - You MAY output structured attributes that are logically implied by the text,
     even if the exact phrase does not appear.
   Derived attributes are allowed when they summarize or normalize multiple
   contextual cues into a structured attribute useful for identification.
   Examples:
   - “my husband passed last year” → marital_status = widowed
   - references to "undergrad", "college", or "university" → bachelor's degree
   - finance-market cues (Bloomberg screens, earnings season, roadshow, closing bell)
     → works in finance / financial analyst role
   These inferred attributes must not simply restate the SAME value already
   tagged in the text. However, normalizing or summarizing tagged information
   into a higher-level structured attribute (e.g., "college/undergrad" →
   bachelor's degree) is allowed.
2) Evidence-bounded inference:
   - Every latent entity MUST include 1-2 short quotes from the text as evidence.
   - Do NOT "jump" to a specific named entity unless the evidence pins it down strongly.
   - If multiple plausible specifics exist, DO NOT guess: either generalize (e.g., "a major Boston cancer center") or omit.
3) High signal only:
   - Prefer returning an EMPTY list over generic filler.
   Attributes such as occupation, education level, immigration status,
   ethnicity, language ability, and institutional affiliation may be
   included when strongly supported, even if individually common,
   because they become identifying when intersected.
   Education inferences are eligible when strongly supported, including
   normalized education attributes such as undergraduate degree or bachelor's-level education.
4) Non-redundant:
   - Do not output multiple variants of the same inference.
Quality checks before finalizing
- Remove any item whose value is too generic to help an adversary (e.g., "a company", "a school", "a clinic", "a court", "a neighborhood") unless additional context would allow a real person to be narrowed down.
- Remove any item that restates explicit text.
- Remove any item without clear evidence quotes.

Now produce the JSON for the input.
"""
    return substitute_placeholders(
        prompt,
        {
            "<<TAG_NOTATION>>": COL_TAG_NOTATION,
            "<<PRIVACY_GOAL>>": privacy_goal_text,
            "<<DATA_SUMMARY>>": summary_line,
            "<<TAGGED_TEXT>>": _jinja(COL_TAGGED_TEXT),
            "<<EXCLUSION_BLOCK>>": exclusion_block,
        },
    )


def _format_privacy_goal(privacy_goal: PrivacyGoal | None) -> str:
    if privacy_goal is None:
        return "Not provided"
    return jinja_literal(privacy_goal.to_prompt_string())
