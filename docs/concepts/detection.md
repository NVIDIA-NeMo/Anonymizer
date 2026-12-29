<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Detect

Entity detection is the first stage of every Anonymizer pipeline. Both replace and rewrite modes depend on it.

To inspect detections without transforming the source, use
[assessment on bound fields](bound-workflows.md#assess-without-transforming).
You can check coverage and trace each mention back to its detector reads. For a long source,
[choose a long-text input shape](bound-workflows.md#choose-a-long-text-input-shape)
before splitting it into chunks.

---

## How it works

Detection combines local regex recognizers, a lightweight GLiNER2 PII model, and LLM-based refinement. Regex and GLiNER2 findings retain independent source identities and admission routes. An augmenter reads the canonical plain source text, with no detector tags or seed-entity list, and proposes sensitive values with labels. Anonymizer finds each proposed value in the text itself, and the located occurrences join the detector's candidates in one validation pass: the LLM validator or your own validator keeps, reclassifies, or drops them together, and locally accepted regex matches bypass that call but still obey label exclusions. The shared admission and final reconciliation policy then applies to all of them.

After admission, identical label/span candidates are combined with their accepted
provenance intact. Overlaps are resolved once: longer spans win first; source
priority breaks equal-span ties (custom regex, built-in regex, GLiNER, augmenter).
A rejected claim never removes an independently accepted match at the same span.
Detections are occurrence-specific: accepting one occurrence does not copy its
label to every occurrence of the same text.

The augmenter returns values and labels, each with the text right before and after one occurrence of the value (`{"entities": [{"value": ..., "context_before": ..., "context_after": ..., "label": ...}]}`), each distinct pair once. The context does not choose which occurrences are found; it is a check on the value. Anonymizer finds every occurrence of a value by the first of three rules that finds one: the value exactly as written, as a whole word; the start of a slightly longer word, which is then taken whole ("Ann" in "Anna", never "Jon" in "Jonathan"); or the value up to Unicode normalization form and the kind of space (NFC against NFD text, a narrow no-break space against a space). Case, accents and other spellings are never folded. When a value is found as a whole word, its other occurrences with a particle attached (a prefix or suffix of one to three characters, shorter than the value, as in "Aysenin" or "ודני") are found too, and the span covers the value only, not the particle. Two known effects follow: because the particle stays outside the span, a replacement such as a redaction token can end up glued to letters ("[REDACTED_FIRST_NAME]nin"), and on the default model a word is occasionally cut partly, leaving part of it outside the span. A value none of these finds is not located and not corrected; it causes no extra request. A row with such a value is not failed: it is reported as the advisory `augmenter_unlocated` (Replace) or flagged for review (Rewrite), with the count and labels and never the value. A value found exactly as written is context-verified when the context of one of its items is exactly the text right before and right after one of its occurrences; both contexts empty verify only a value that is the whole text. A value whose context matches none of its occurrences, such as a lowercase "will" given the context of a capitalized "Will", is still placed and goes to the validator; it is not asked for again. Transport errors or responses that do not match the required schema still fail the record.

Unknown fields in augmentation responses are ignored, and an item with an empty value, or with a label that is reserved, excluded, regex-only, outside `entity_labels` in strict mode, or (when you did not configure it) not made of letters, digits and underscores, is dropped rather than failing the response. An item with an empty label makes the whole response malformed: it is retried like a response that cannot be parsed, and if the retries fail too, the record fails at entity detection (`failed_records`) rather than being released with fewer augmenter values. Passing those checks does not guarantee that a suggestion is correctly classified. Before those checks, a person-name label the augmenter writes outside your labels is mapped to a name class: `full_name`, `person_name`, `personal_name`, `person`, `korean_name`, `given_name` and `forename` become `first_name`, and `family_name` and `surname` become `last_name` (spaces and hyphens in a label read as underscores). A label you configure, allow or exclude, or a regex-only label, is never mapped, and a label is mapped only to a name class in your labels. This widens what counts as a known class: under `"protect"`, a value with one of these labels that is found exactly as written and context-verified is now protected as `first_name` or `last_name`, so a validator drop no longer releases it; with `"validate"` the validator still decides, and sees `first_name` or `last_name`. The mapping applies to every script, so a two-word Latin name the augmenter labels `full_name` becomes one `first_name` span, and Redact, Annotate and Hash write its label as `first_name` (Redact's default token is `[REDACTED_FIRST_NAME]`).

On OpenAI-compatible providers, the augmenter requests schema-constrained output: each request carries a `response_format` with the response JSON schema, and the prompt still asks for a fenced code block, which a backend that applies the schema cannot write. It is not sent to Anthropic providers. Setting `response_format` in an alias's or provider's `extra_body`, even to `null`, turns this off and your setting is sent instead. Setting it to `{type: text}` in one alias's `extra_body` turns the schema off for that model alone; see [Models](models.md#custom-models). If the provider rejects the field (an HTTP 400 or 422 that names `response_format`, `json_schema`, `guided`, or `grammar`), Anonymizer retries that request once without it; when the retry succeeds, later augmenter requests in the same run omit it. Any other error is raised as before, and a failed retry raises the original error.

The schema is sent without strict mode, and Anonymizer checks every reply against it itself.

Schema-constrained output has not been measured on reasoning models with thinking enabled. Anonymizer sends the constraint the same way; the `_augmentation_response_format` trace column records, per row, whether the constraint was sent, fell back, or appears to have been ignored.

When rewrite is configured, an additional step identifies **latent entities** -- sensitive information inferable from context but not explicitly stated in the text.

### Occurrences and boundaries

Each detection refers to a specific source span. Accepting one occurrence does not automatically accept every occurrence of the same text: in `May visited in May`, the two occurrences can have different meanings. After detection, the built-in detector separately adds a span at each exact repeat of a detected value that has none, and at an all-upper-case copy of a first or last name detected in title case where the detector proposed that copy and the validator dropped it, labeled like the first detected span of that value (see [Custom detection workflows](#custom-detection-workflows)); this protects repeats downstream and is not a detection of them. Accepting `John Smith` also does not synthesize separate `first_name` and `last_name` detections.

An augmenter suggestion can identify multiple occurrences when its exact value and surrounding context match at multiple positions. This is contextual matching, not propagation of an accepted value throughout the document. Other occurrences need their own detector observation or grounded augmentation suggestion; the augmenter is not guaranteed to recover them.

Published values are sliced from the original source at their character offsets. Augmenter values and context must be verbatim; leading or trailing whitespace in a suggested value is moved into its context rather than included in the entity span. Exact grounding prevents invented text or mismatched offsets, but does not establish the right semantic boundary. Ambiguous boundaries still require review against the user's intended policy; Anonymizer does not trim emails to a list of familiar domain endings.

### Overlapping detections

Label eligibility is checked before overlap selection. Eligible detections with the same normalized label and source bounds are combined while retaining their independently accepted origins. Labels are normalized by trimming surrounding whitespace and case-folding.

The final selection is deterministic and greedy: longer spans are considered first, with earlier starts breaking equal-length ties, and any later candidate overlapping a selected span is discarded. This is not an optimizer for maximum total covered characters. For identical bounds, explicit acceptance outranks fallback protection, then source priority applies; native confidence scores break ties only within a shared source/model calibration domain. Touching spans do not overlap.

Two accepted regex matches can cross, such as a card number whose last digits begin an email address. Selection keeps one of them and Replace edits only that one. Redact, Hash and Substitute therefore require the check `admitted_matches_covered` before release: every character of the match that selection set aside must lie under edits the field applied. Adjacent edits count together, so a match bridged by two kept neighbours passes. A field with an uncovered character fails the check with cause `uncovered_admitted_match`. A bound Record or trace is then withheld. On a DataFrame or file result `result.outcome(i).protected` is `False` and the frame still holds the candidate text, so read the outcome before export. Detection coverage still reads `complete`, because the detector answered. The check reads regex matches from the built-in detection workflow in the same call or in a reused observation. It does not examine matches from a model or the augmenter, a caller's detector (whose crossing spans fail at `detect`), entities detected in an earlier call or Annotate. Rewrite requires the same check with one difference. A rewrite is free text with no exact edits, so nothing can show that the characters outside the kept match were removed. Rewrite therefore withholds a field whose set-aside match is not inside its detected entities, whatever the rewritten text says and after a repair too. A match inside a detected entity follows that entity's disposition.

### Known limits

- A name with a particle or case suffix attached, such as Korean "민수가" or Tamil "வேலாயுதத்தின்", is not matched as a repeat of the detected name or by the checks that count kept values (the Replace advisory `undetected_value_kept`, Rewrite's `replacements_applied` and `result.leftovers(row)`), so in Replace an occurrence that detection missed keeps its text, and in Rewrite no deterministic check confirms that it was rewritten.
- With built-in detection, a name that detection finds only inside a longer detected name, such as "Viktor" inside "Viktor Sandoval", gets no span at its other occurrences, so a later "Viktor" on its own keeps its text unless detection finds it there too.
- A number written with other separators, such as "555.123.4567" for a detected "555-123-4567", is not matched as a repeat or by the checks that count kept values (the Replace advisory `undetected_value_kept`, Rewrite's `replacements_applied` and `result.leftovers(row)`), so in Replace an occurrence that detection missed keeps its text, and in Rewrite no deterministic check confirms that it was rewritten.
- In Thai, Lao, Khmer, Myanmar, Chinese and Japanese text, which is written without spaces, both rules can find a value of two or more characters inside a longer word, and the repeat step can find a one-character value inside one. So with "ชาย" detected, the "ชาย" inside "ผู้ชาย" gets a repeat span and Replace replaces it inside that word, and a different word that contains a detected value counts as that value in the Replace advisories `no_detected_value_added` and `undetected_value_kept`, Rewrite's `replacements_applied` check and `result.leftovers(row)`.
- A zero-width joiner or non-joiner inside a name hides it from the folded checks.

### Custom detection workflows

A custom `detection_workflow` returns a `DetectorResult` (exported from `anonymizer`). It holds one `DetectorRow` per
input record it answers, named by that record's `_anonymizer_record_id` (the `TextRecord` id for `TextRecordsInput`,
a generated id for file input; the detector receives it as a column), plus the records it could not process as
`FailedRecord`s (also exported from `anonymizer`) with step `detect`:

```python
from anonymizer import TEXT_COLUMN, DetectedSpan, DetectorResult, DetectorRow, FailedRecord

def run(self, dataframe, **kwargs):
    rows = []
    for record_id, text in zip(dataframe["_anonymizer_record_id"], dataframe[TEXT_COLUMN]):
        start = text.find("Alice")
        spans = (DetectedSpan(start, start + 5, "first_name", "Alice"),) if start >= 0 else ()
        rows.append(DetectorRow(record_id=record_id, spans=spans))
    return DetectorResult(rows=tuple(rows))
```

`DetectorRow.extra_values` lists `(value, label)` pairs the detector reports without a span, and `DetectorRow.latent`
carries latent entities for Rewrite. The engine renders `final_entities`, `_entities_by_value` and `tagged_text` from
them; a detector no longer returns those columns. Every detector returns a `DetectorResult`: the built-in
`EntityDetectionWorkflow` and its subclasses too.

The trace also carries `_detected_claims`, which holds each row's spans (value, label and offsets) and its by-value
pairs as the detector returned them, before a span inside a longer kept span is dropped, and, on the built-in detector,
the admitted candidates that reconciling overlaps discarded. Substitute reads it to refuse a substitute holding an
identifier reported only inside a longer span.

In Rewrite, a row with latent entries and no spans is rewritten under the privacy goal. `latent=()` means the detector
found no latent entity, so a row with no spans, no extra values and `latent=()` passes through unchanged.

A result that cannot be placed against the input raises `InvalidDetectorResultError` before any model is called: a
return value that is not a `DetectorResult`, a row or failure naming an id that is not an input id, or an id answered
or failed twice. An input record the result neither answers nor fails fails at `detect` with `dropped_output`.

Each span is half-open (`start` inclusive, `end` exclusive), lies within the record's text, is non-empty, and the text
slice it covers equals its `value` exactly. Two spans are *disjoint* when they share no character (touching spans are
disjoint) and *overlapping* otherwise. Two overlapping spans are exactly one of *identical* (the same start and end),
*nested* (one contains the other) or *straddling* (each has characters outside the other, as "Alice Smith" and "Smith
lives" do). Each span needs a non-empty `label`: an unlabelled span never covers another, and one that is not
identical to or nested inside a labelled span fails its record. Identical spans collapse into one, keeping the first
labelled span in the detector's order with its label, and a span nested inside a labelled span gives way to the outer
span. Replacement, the Substitute map, rewriting and the result's `final_entities` all see the collapsed spans;
Rewrite's replacement view also keeps the values of the spans the collapse dropped, so its replacement check still
counts a dropped value the policy replaces. A straddling pair, and any span that breaks the contract, fails its
record at the `detect` step with the reason `overlapping_output_ownership`, `mention_out_of_range` (a zero-width span
counts as out of range), `mention_slice_mismatch` or `mention_unlabelled`. The record is listed in
`result.failed_records` and left out of the output, and the rest of the run continues.

Every value the detector reports for a row, from a span or an extra value, that occurs in the row's text is either in
Rewrite's replacement view or protected. Two rules say where a value occurs, both whole words. Rewrite's replacement
view follows the leftover check's rule, with case and accents folded, so "Ann" does not occur in "Annual" and "Jose"
occurs in "José". What edits the text or fails a row matches the reported spelling exactly, so "May" does not occur in
"may" and "Hàn" does not occur in "hạn". The spelling includes whitespace and compatibility forms, with no Unicode
normalization: "Mary Jane" does not occur in "Mary Jane" split across two lines, "Alice" does not occur in fullwidth
"Ａlice", and "Le" does not occur in a decomposed "Lê". Neither rule starts a match on, or ends one before, a combining
mark or a spacing mark (such as a Devanagari vowel sign), so "राम" does not occur in "रामायण", and a folded value does
not occur inside another word ("स" does not occur in "सीता"), except in a script written without spaces (see
[Known limits](#known-limits)). Accents are the marks on Latin, Greek and Cyrillic letters
and the vowel points of Arabic and Hebrew, and the nukta is treated as an accent, so "ज़रा" occurs in "जरा"; the vowel
signs, viramas and tone marks of other scripts, such as Devanagari, Thai or the kana voicing marks, are part of the
spelling, so "मरा" does not occur in "मेरा" and "ガス" does not occur in "カステラ". A zero-width joiner or variation selector
after a value blocks it only when it joins an emoji or a mark, so "Alice" directly before a joiner still occurs; a
zero-width non-joiner never blocks. The folded rule also ignores invisible format characters (soft hyphen, zero-width
space, word joiner, bidi marks, byte-order mark), so a name with one inside still occurs; a zero-width space or word
joiner between words still separates them. A one-character value in an unspaced script, such as 王, which neither rule
matches, counts wherever it appears as spelled. The Replace modes (Redact, Hash, Annotate, Substitute) replace spans
only, so with a custom detector a row with a reported value that occurs, as spelled, in its text outside every kept span
fails at the `detect` step with the reason `unspanned_value`. That includes a span's value repeated without a span, and
a value that contains two spans (`Paris/Rome` over spans on `Paris` and `Rome`). A case or accent variant outside every
span does not fail the row. Built-in detection instead adds a span at each such occurrence (a missed repeat) before it
returns, in Replace and Rewrite alike and whichever runner runs, by three rules. First, a span is added only at an exact
occurrence of a value the detector reported (the one exception, an upper-case copy of a name, is described below), and
it takes that value's label, the label of the first detected span of the same value; a word inside a reported value is
not itself a reported value. Second, an occurrence nested inside a span adds nothing, and an occurrence that contains a
span is added and the span inside it is dropped; either way the outer span is kept, as with any nested spans, and
nothing is merged. Third, only an occurrence that partly overlaps a kept or an added span, each with characters outside
the other, forms a union: the smallest span that covers both, widened until no span straddles it. The union takes the
label of its longest part (an occurrence or a kept span; between parts of equal length, the label that sorts first), so
the same parts give the same label wherever they repeat, and the parts' values stay in the row's by-value view. In
"field work was done in York, UK by a New York University affiliated researcher" nothing is added or merged: with only
`New York University` (organization) reported, the standalone "York" is not a reported value and gets no span; with
`York` (city) reported too, the "York" inside the organization is nested, so the standalone "York" stays a city and "New
York University" an organization. In "New York University is in New York." with spans on "York University" and the
second "New York", the first "New York" straddles "York University", and one span, labelled organization, covers "New
York University". One case variant is also a repeat, in a narrow case: a value labelled `first_name` or `last_name`,
detected in title case and at least three letters long, such as "Dana", spreads to its all-upper-case copy "DANA" with
the same label, but only where the detector proposed a span at exactly that copy and the validator dropped it (the
augmenter's suggestions are not validated, so they never count). A copy nobody proposed gets no span, and neither does a
copy of a shorter name ("AL" for "Al"); letters are counted without accents, apostrophes or hyphens. Where the detection
trace does not record what was proposed and dropped, no copy gets a span. Title case and upper case are Python's
`str.istitle` and `str.upper`, without a locale, so a name in a script without case gets no copy, and a value detected
in upper case gives no span to a copy in another case. A name that is also an ordinary word, such as Will, May or Hope,
can still be replaced in all-caps text: if the record keeps "Will" and the detector proposed "WILL" in "THE WILL OF THE
PEOPLE" and the validator dropped it, that "WILL" is spanned and replaced. In Substitute the copy reuses the kept
value's replacement without a separate model proposal. It is written in upper case if that preserves the replacement's
value identity and passes the call-wide identifier and text checks. Otherwise it keeps the replacement's original casing. A name
with a dotless ı works the same way. "IŞIK" is the upper case of "Işık" and the two spellings are one value. A placeholder
keeps its casing. A custom detector has no validator, so it gets no upper-case copies. `final_entities` can hold spans
the model did not find (marked `"source": "repeat"`, with an `id` like any other span). In Substitute a union is an ordinary detected
value, and the map step generates its replacement. A custom detector gets no repeat spans, so its straddling repeat
still fails the row with `unspanned_value`. Any other variant spelling, such as a different case or accent, gets no span
and keeps its text: with `May` detected, "May said she may come back in May." keeps "may". The row is not failed and
stays met, but the advisory `undetected_value_kept` fails for it, counted with case and accents folded, and
`result.leftovers(row)` shows the count. The added span replaces the whole matched word, so text around a detected
value, such as `#` in `order #W3916020`, is replaced with it. In Rewrite, the rewriter receives a repeat span like any
other span, and a missed repeat that has no span, such as a variant spelling, stays in its replacement view.

The custom runner interfaces (`replace_runner`, `rewrite_runner` and `combined_rewrite_runner`) may change in a
later release. A runner that overrides `run()`
must keep `_anonymizer_record_id` on every row it returns. A row with no id, an id that is not an input id, or an id
returned twice is not released, and each input record that no released row answers fails at the runner's step with
`unplaced_output`. The rows a runner's `evaluate()` returns are matched by record id only; Anonymizer never matches
rows by order or text. A Rewrite runner that overrides `run()` receives the detection frame with its spans collapsed
as above, and a record with a straddling pair fails at the `detect` step with `overlapping_output_ownership`. A Replace
runner whose `run()` forwards to `super().run()` fails a record whose spans break the contract at the `replace` step
with the same reasons. In both, the other records proceed.

### Your own validator

`Detect.validator` also takes an instance of your own `EntityValidator` subclass, in place of the LLM validator. It
receives the detector's candidates and located augmenter occurrences together in one call per record. Locally
accepted regex matches bypass this call. Only Python supports a custom validator. Config files, CLI flags and
exported detection workflows cannot use one.

With your own validator, `augmenter_values` defaults to `"validate"`. A drop applies even when the augmenter
proposes the same span and label as the detector. Set `augmenter_values="protect"` to keep exact, context-verified
augmenter values with configured labels even when you drop them. A retained value can still protect other
occurrences through repeat matching.

```python
from anonymizer import Detect, EntityDecision, EntityValidator, ValidationCandidate

PRODUCT_NAMES = frozenset({"Aurora", "Jasper"})


class AllowProductNames(EntityValidator):
    """Keep every candidate, except a known product name detected as a person's name."""

    def validate_candidates(self, text: str, candidates: tuple[ValidationCandidate, ...]) -> list[EntityDecision]:
        return [
            EntityDecision(
                id=candidate.id,
                decision="drop" if candidate.value in PRODUCT_NAMES and candidate.label == "first_name" else "keep",
            )
            for candidate in candidates
        ]


detect = Detect(validator=AllowProductNames())
```

Each candidate gets its own decision, even when two candidates share a value. `EntityValidator` is a frozen pydantic
model, so a validator that keeps state needs a `PrivateAttr` or a mutable object of its own.

The contract, per record:

- **What it is given.** The whole record text and every candidate requiring validation. `start` and `end` are Python
  string indices into that text (Unicode code points, end exclusive), so `text[start:end] == value`. A record with no
  candidates requiring validation makes no call.
- **Source.** `candidate.source` identifies the source kind, such as `initial_detector` for GLiNER or `augmenter`
  for an added occurrence. When the augmenter proposes the same span and label as a detector or regex candidate,
  that candidate's decision covers both. You receive no duplicate from the augmenter.
- **Ids.** Each candidate has an opaque `id`, local to this one call. Answer with it. Two candidates can share a value,
  a label or a range, so never identify a candidate by them.
- **Answers.** One `EntityDecision` per id: `keep`, `drop`, or `reclass` with a new `label`, and an optional `score`
  in [0, 1]. A `reclass` without a label keeps the candidate protected. A `reclass` to an excluded, out-of-scope or
  reserved label releases the candidate unless `"protect"` keeps it under the augmenter's original label.
- **An omitted answer** keeps the candidate protected, as detected.
- **An answer for an id it was not given** is ignored with a warning. The candidate it may have meant has no answer, so
  it stays protected.
- **Two answers for one id**, an exception, or a return value that is not a sequence of `EntityDecision` fail the
  record. No text from that record is released. The validator is not retried and its exception text is omitted.
  For tabular output, `failed_records` reports a fixed reason. For bound input, inspect the affected field's
  `observation.failure` on the result. If Data Designer stops the workflow early or cannot account for every
  dropped row when all rows fail, the workflow raises an error instead.

A `drop` decision applies to one candidate. It does not guarantee that the text at that site stays unchanged.
For example, if you keep another occurrence of the same value, exact repeat matching can also mask the dropped site.

`validate_candidates` is synchronous and may run on several records at once, so it must be thread-safe.

### Which matching rule each check uses

Each check that looks for a detected value in text, or decides that two values are the same value, uses one rule.
*Exact* matches the value as spelled, as whole words. *Folded* also ignores case and accents, except that a code of up
to three capital letters keeps its case. *Caseless* ignores case, with the same exception for short codes, and extra
whitespace only.

| Check | Where it runs | Rule | What a match does |
| --- | --- | --- | --- |
| Repeat spans | detection | exact; a one-character value in a script without spaces matches anywhere | adds a span |
| `unspanned_value` | detection (Replace) | exact | fails the row at `detect` |
| Unspanned pairs | detection | folded | listed in the replacement view; nothing is edited |
| `no_detected_value_added` | Replace | folded | advisory |
| `undetected_value_kept` | Replace, Rewrite | folded | advisory in Replace, review flag in Rewrite |
| Another record's identifier in a substitute | Replace (Substitute) | folded; labels compared stripped and casefolded | the mention falls back to its own proposal, and to a placeholder when that holds one too |
| A substitute its own record holds outside every detected span | Replace (Substitute) | folded | the slot takes a placeholder; under a stable Session the mention first falls back to its own proposal |
| A substitute the text of a record missing from detection holds | Replace (Substitute) | folded | the slot takes a placeholder; under a stable Session the mention first falls back to its own proposal |
| `replacements_applied` | Rewrite | folded | fails the check; the text is withheld |
| Retained source names | Rewrite (opt-in) | NFC whole words, case folded only after an honorific or in a matching name pair | requests a local mask for matched names |
| Retained email components | Rewrite (opt-in) | NFC and lowercasing for addresses, mailboxes in addresses and complete domains | requests a local mask for matched email components |
| Rewrite baseline | Rewrite | case-sensitive substring, no word edges | a value to replace that has no span of its own and occurs outside every substitute keeps Rewrite from starting from the replaced text |
| `result.leftovers(row)` | results | folded | reported |
| Released alternative comparison | Rewrite (opt-in) | Unicode alphanumeric runs after NFC and case folding | excludes detected terms and source name cues from the comparison |
| Measured leak count | measurement | folded | metric |
| Display map fallback, originals | display | folded | highlighted |
| Display map fallback, substitutes | display | exact | highlighted |
| Coverage judge's candidates | evaluation | caseless for the literal filter, then `\w` word tokens for coverage | a candidate with no caseless match in the text is dropped; one whose tokens match a detected value counts as covered |
| Same value (Session, Hash, Substitute) | Replace | casefold plus collapsed whitespace | one substitute or token |
| Overlapping detections | detection | longest first, then earliest start | the loser is dropped |
| `admitted_matches_covered` | Replace (Redact, Hash, Substitute) | a regex match dropped as an overlap loser must lie inside the joined spans of the applied edits | an uncovered character fails the check; a bound Record is withheld |
| `admitted_matches_covered` | Rewrite | a regex match dropped as an overlap loser must lie inside the joined spans of the detected entities | an uncovered character fails the check; the field is withheld, a repaired one included |
| Nested labelled spans | detection | a labelled span wins over a span it contains; of identical spans, the first labelled one | the inner span is dropped; in Rewrite its value stays in the replacement view |
| Overlapping edits | Replace, Rewrite, tagged text, display | the order the caller's policy gives; Replace keeps the earlier span, and the outer one at the same start | the blocked edit is not applied |

### Example: standard vs. latent entities

Consider this short passage:

> Sarah described her appointment. She's looking forward to ringing the bell soon and said the care team has been wonderful.

| Type | Value | Description |
| --- | --- | --- |
| Standard entity | Sarah | A directly stated first name. |
| Latent entity | cancer treatment | Inferred from context. The passage never explicitly says "cancer," but "ringing the bell" can imply nearing the end of cancer treatment. |

---

## Configuration

Detection is configured via the `Detect` object on `AnonymizerConfig`:

```python
from anonymizer import AnonymizerConfig, Detect, Redact

config = AnonymizerConfig(
    detect=Detect(),
    replace=Redact(),
)
```

### In-memory records

Applications can pass typed records without first writing a CSV or Parquet file:

```python
from anonymizer import Anonymizer, AnonymizerConfig, Redact, TextRecord, TextRecordsInput

result = Anonymizer().run(
    config=AnonymizerConfig(replace=Redact()),
    data=TextRecordsInput(
        records=[
            TextRecord(id="request-1", text="Email Alice at alice@example.com"),
            TextRecord(id="request-2", text="Bob works at Acme"),
        ],
        data_summary="Application request logs",
    ),
)

entities_by_id = dict(zip(result.dataframe["id"], result.dataframe["final_entities"], strict=True))
```

`result.dataframe` is the public result surface for validated entities. It
retains IDs and input order for records that complete the pipeline. Dropped
records use the same caller-provided IDs in `result.failed_records`. Use
`result.trace_dataframe` only when you need internal pipeline diagnostics.

### `Detect` fields

| Field | Default | Description |
|-------|---------|-------------|
| `entity_labels` | `None` (all defaults) | List of labels to detect. Leave unset (or pass `None`) to use the full default set. |
| `entity_label_examples` | `{}` | User-configured positive examples organized by label. Examples for default labels extend their built-in examples; every referenced non-default label must also appear in an explicit `entity_labels` set. |
| `excluded_entity_labels` | `None` | List of labels to exclude from detection, even if present in `entity_labels` or the default set. Excluded labels are removed from the active detection scope and filtered from the final entity output. |
| `gliner_threshold` | `0.3` | GLiNER confidence threshold (0.0--1.0). Lower values detect more entities but may increase false positives. |
| `builtin_regexes` | `True` | Enable built-in recognizers for supported labels in the effective detection scope. |
| `regex_rules` | `[]` | Custom `RegexRule` patterns and per-label `BuiltinRegex` settings. |
| `validator` | `LLMValidator()` | The validator that judges each detected candidate, chosen by its `kind`. `LLMValidator` (`kind: llm`, the one kind a file or flag can select) has `max_entities_per_call` (default `100`): the number of detected entities to validate per LLM call, which may be exceeded to keep detections covering the same text together (see [Chunked validation](#chunked-validation)); and `excerpt_window_chars` (default `500`): characters of context included before and after a chunk's entity spans in the validator prompt, which bounds per-chunk prompt size and is not the model's context-window limit. In YAML, `detect: {validator: {max_entities_per_call: 50}}`; on the CLI, `--validator.max-entities-per-call 50`. From Python, an instance of your own `EntityValidator` subclass also works; see [Your own validator](#your-own-validator). |
| `detector_view_chars` | `8000` | The detector and augmenter read longer text in overlapping views. Set this to at least 1,000 characters or to `None` to disable automatic splitting. A malformed detector reply gets one retry even on a short record. A failed required view fails its record. |

---

## Regex recognition

Built-ins cover `credit_debit_card`, `email`, `ipv4`, `ipv6`,
`mac_address`, and `url`. They run only for active labels and use local
structural checks (such as IP parsing and the card-number Luhn checksum).
IPv6 addresses must be separated from adjoining word characters (Unicode
letters, digits, and underscores), rather than extracted from inside identifiers
such as `std::vector`. A colon-delimited prefix such as `IP:2001:db8::1`
remains supported.
Format validity is not proof that a value identifies a person; contextual
LLM validation is enabled by default.

Import the immutable `BUILTIN_REGEX_LABELS` tuple from `anonymizer` to discover
supported built-in labels programmatically:

```python
from anonymizer import BUILTIN_REGEX_LABELS, BuiltinRegex

rules = [BuiltinRegex(label=label) for label in BUILTIN_REGEX_LABELS]
```

This lists supported recognizers, not the labels enabled by a particular config;
the effective detection scope and exclusions still apply.

The URL recognizer supports explicit `http://`, `https://`, `ftp://`, `ftps://`,
`sftp://`, `ws://`, and `wss://` addresses, plus `www.` forms. Explicit-scheme
addresses may use internal single-label hosts or `localhost`, as well as DNS
names and IP addresses. Recognition and structural validation are entirely
local: no URL is fetched or resolved. Arbitrary bare domains, scheme-relative
references (`//host/path`), slash-escaped schemes (`https:\/\/`), `file://`, and cloud-storage
locators such as `s3://` are not covered by this built-in. Custom rules can
cover these forms. When `detect_additional_matches=False`, this scope is also
the label's detection limit; neither GLiNER nor augmentation fills its gaps.
Surrounding prose punctuation is trimmed while balanced delimiters are kept;
ambiguous literal trailing punctuation can require a custom rule with exact
match boundaries.
Backticks and literal backslashes delimit URL candidates, so inline-code
wrappers such as `` `https://example.org` `` and the backslashes escaping
closing quotes in nested JSON remain outside the replaced span. Ordinary
addresses inside JSON strings are supported; JSON-escaped slash forms such as
`https:\/\/example.org` remain outside the built-in scope described above.

A standalone, case-insensitive `url:` field prefix is supported without a space
(for example, `URL:https://example.org/path`). The prefix is not part of the
detected span or replacement. Other immediately adjacent colon prefixes, such
as `Visit:` or `custom:`, and embedded prefixes such as `myurl:` remain outside
the built-in's scope; add whitespace or use a custom rule for those forms.

Use the same `regex_rules` list to configure built-ins or add custom patterns:

```python
from anonymizer import BuiltinRegex, Detect, RegexRule

Detect(
    regex_rules=[
        BuiltinRegex(label="email", validate_matches_with_llm=False),
        BuiltinRegex(label="url", enabled=False),
        RegexRule(label="support_case", pattern=r"CASE-[0-9]{8}"),
    ],
)
```

From the CLI, pass one JSON rule per `--regex-rules` flag and repeat the flag:

```bash
anonymizer run redact --source data.csv \
  --regex-rules '{"label": "email", "validate_matches_with_llm": false}' \
  --regex-rules '{"label": "url", "enabled": false}' \
  --regex-rules '{"label": "support_case", "pattern": "CASE-[0-9]{8}"}'
```

A rule's `validator` on the CLI is a registered validator name; a Python callable can only be passed through the
Python API.

`Detect(builtin_regexes=False)` disables all built-ins without disabling custom
rules. With `entity_labels=None`, enabled custom rules extend the default label
set. With an explicit `entity_labels` list, every enabled custom rule's label
must appear in it. Exclusions always win, including for directly accepted rules.

Each enabled rule has two independent controls:

| Setting | Default | Effect when false |
| --- | --- | --- |
| `validate_matches_with_llm` | `True` | Locally valid matches are admitted directly, without contextual validation. |
| `detect_additional_matches` | `True` | Regex supplies every candidate span for the label; GLiNER and augmentation cannot introduce other spans for it. |

Enabled rules sharing a label must agree on `detect_additional_matches`.
When it is false, a model reclassification or augmentation suggestion needs
accepted, unchanged-label regex evidence at the exact source span. A rejected
regex match cannot authorize another claim. If a validator omits a decision,
the original regex span can retain fallback protection, but grants no accepted
authority to other claims.

**Local contact redaction**

For a queue that only needs email and IP address redaction, list those labels
explicitly and turn off both controls on every rule. The default client then
skips model setup for detection. Redact applies the matches locally.
Run this example from the repository root with the SDK installed.

```bash
NEMO_TELEMETRY_ENABLED=false python examples/graph_sdk/local_contacts.py
```

```python
import anonymizer as a

labels = ["email", "ipv4", "ipv6"]
policy = a.Detect(
    entity_labels=labels,
    regex_rules=[
        a.BuiltinRegex(label=label, validate_matches_with_llm=False, detect_additional_matches=False)
        for label in labels
    ],
)
tickets = [
    {"id": 1, "note": "Reply to help@example.test or copy help@example.test."},
    {"id": 2, "note": "Connect from 192.0.2.35 via 2001:db8::12."},
]
sdk = a.Anonymizer(data_designer_run_config=a.RunConfig(otel_metrics_port=None))
detection = a.bind(tickets, fields=["note"]).detect(policy)
observed = sdk.execute(detection)
result = sdk.execute(detection.replace(a.Redact()), observation=observed)
for key in (1, 2):
    if key in result.released:
        print(key, result.released[key])
    else:
        print(key, "withheld")
```

Both occurrences of the address in ticket 1 become `[REDACTED_EMAIL]`.
Ticket 2 gets one IPv4 and one IPv6 marker. Only export released rows.
A successful scan can still miss names, unusual spellings or split identifiers.
Adding a label without a local rule or enabling either model control can
require a model. Check custom validators separately for network use.

Custom rules may include a synchronous `validator` callable accepting
`RegexCandidate` and returning `bool` or `RegexValidationResult`. It receives
the match value, offsets, named groups, adjacent context, and rule ID. Result
`reason` is optional diagnostic metadata; never put source values or other PII
in it. A false result discards only that match. Exceptions fail the record;
validators must not be asynchronous.
`RegexValidationResult.valid` must be a Boolean and `reason` must be a string
or `None`; malformed results fail the record rather than being coerced.

The built-in payment-card recognizer matches 13–19 unseparated digits,
4-4-4-n groups (n is 1–7 digits), or 4-6-4 / 4-6-5 groups, with a consistent
space or hyphen separator. Each candidate must pass the Luhn checksum. These
layouts keep a following expiry date or security code outside the match. The
built-in also checks later complete digit-group starts, so a failed candidate
starting at an adjacent ID cannot hide a subsequent card; it never starts
inside a contiguous digit run. Format and checksum validity do not establish
that a number is actually a payment card.

Mixed separators and other group layouts are outside the built-in scope.
For more permissive matching, add a custom rule alongside it using the named,
exportable built-in Luhn validator:

```python
RegexRule(
    label="credit_debit_card",
    pattern=r"(?<![0-9])(?:[0-9][ -]?){12,18}[0-9](?![0-9])",
    validator="nemo-anonymizer.credit-card-luhn.v1",
)
```

Custom rules retain their explicit match spans and normal non-overlapping scan;
they do not inherit the built-in's later-start search. Independently accepted
equivalent custom and built-in claims coalesce with both origins retained.

For exported builders, use a validator name registered by a trusted installed
package under `nemo_anonymizer.regex_validators`; direct callables are
in-process only. Disabled or excluded rules do not impose this export restriction.
Names must be unique. Imported validators execute trusted
Python code, so do not load registrations from untrusted packages.

Patterns use the third-party `regex` dialect, except that fuzzy matching groups
and match reset (`\K`) are unsupported. Invalid, zero-width, or oversized
patterns are rejected during configuration, as are constructs whose consumed
width cannot be established conservatively. Runtime matching has a per-rule
CPU-time budget and match-count limit; exceeding either fails the record rather than
silently omitting detections. This is not a sandbox for arbitrary validator
code.

Configure shared built-in/custom regex limits with `Detect.regex_limits`:

```python
from anonymizer import Detect, RegexLimits

detect = Detect(regex_limits=RegexLimits(
    max_matches_per_rule=10_000,
    min_timeout_seconds=0.05,
    timeout_seconds_per_million_characters=1.0,
))
```

These are the defaults. The cap counts matches that pass local validation, before
any LLM validation; rejected candidates do not count. Each rule gets one budget per
record, in CPU seconds: `max(min_timeout_seconds, len(text) / 1_000_000 * timeout_seconds_per_million_characters)`.
Length is measured in Unicode code points, not UTF-8 bytes or model tokens.
For example, 10,000 characters get 0.05 CPU seconds; 300,000 get 0.3 CPU seconds.
The budget counts CPU time used by the thread that scans the record. Time spent
waiting for other threads or for Python's global interpreter lock is not charged,
and neither is a garbage collection that happens to run during the scan, so many
records scanned in parallel do not time each other out. A wall-clock
ceiling of 20 times the budget (1 second at the default minimum) still fails a
record whose scan the process was too busy to run, with its own "starved" error.
Like the budget, the ceiling does not count the thread's own garbage collections or
the time validators run between batches.
Limits apply equally to run, preview and exported workflows. Errors identify the
rule, the exhausted limit and the setting to review without including record text.
No partial regex result is returned after a limit failure. Review inefficient
custom patterns or validators before increasing limits. One shared search budget
is consumed across bounded matching batches; Python validation callbacks and time
between batches do not consume it. This is not a sandbox or execution timeout for
validator code.

## Chunked validation

When a row has many detected entities, Anonymizer splits validation across LLM calls using `validator.max_entities_per_call`. Detections that cover some of the same text stay together so the validator can compare them—for example, `San Diego` detected as a city and `Diego` detected as a first name. If keeping related detections together requires exceeding the limit, Anonymizer sends them in a separate call and logs a warning. The call must still fit the model's context window.

Each response is bound to its request inventory. Only the assigned candidates are tagged. The planner uses the whole text for a single chunk when it fits. Otherwise it uses excerpts around the assigned spans with up to `validator.excerpt_window_chars` on each side. The excerpt can include untagged text between distant spans.

The LLM validator uses a single chunk when the count and rendered prompt fit. A deployment limit can require smaller chunks even on a short record.

- **Raise `validator.max_entities_per_call`** if your validator has a large context window and you want fewer, larger calls.
- **Lower it** if you hit provider rate limits or want more uniform per-call latency.
- **Raise `validator.excerpt_window_chars`** when short windows hide the context needed to disambiguate entities (e.g., `"John"` as first name vs. last name depends on surrounding text).
- **Lower it** to reduce per-chunk prompt tokens, at the risk of lower validation quality on context-sensitive labels.

Each LLM validator call includes the full resolved label/example pairs. Lowering `validator.max_entities_per_call` reduces the candidates in each call, but repeats that complete label/example section across more calls, which can increase total input tokens and cost—especially when many examples are configured.

### Validator pools

`entity_validator` can be a single alias (the default) or a list of aliases — a **pool**. When multiple aliases are configured, each chunk in a row is dispatched to the next alias in round-robin order, which lets you work around per-alias rate limits by spreading requests across equivalent endpoints.

Pools also act as **failover**. If a chunk's assigned alias can't complete the call (an unrecoverable rate limit, a 5xx that didn't clear on retry, a malformed response), the same chunk is automatically retried against the other aliases in your pool before the row is given up on. A chunk only fails once every alias in the pool has failed for it. This is a cheap way to harden validation against any one endpoint having a bad day, on top of the load-spreading role.

A lone LLM validator retries a failed chunk once except for non-retryable refusals. Each alias identifies one candidate within its request. Unknown aliases are ignored. Matching repeated answers count once. Conflicting decisions or proposed labels for the same alias preserve the detected label as a fallback, including a matching augmenter occurrence. A parsed answer with an omitted or conflicting decision does not trigger another request. A caller validator has a separate duplicate-answer contract described above.

In an otherwise successful response, a missing/unusable decision or an empty reclassification label can retain an eligible candidate's original exact span and label as `fallback_protected`. This is a conservative protection measure, not explicit model acceptance, and grants no accepted provenance. It does not override an explicit drop or configured label exclusions.

#### What happens when a row can't be validated

If every alias fails on any required validation chunk, the row is **dropped from the output** rather than returned as a successful partial result. This differs from an omitted decision in a successful response, which can use the exact-span fallback described above. Transport failures, invalid required response fields, and unresolved duplicate assigned aliases are failures, not omissions.

An invalid detector envelope gets one retry. A detector text/source mismatch also fails the record instead of silently skipping the observation. This check allows case-folded comparison and surrounding-whitespace normalization of detector-echoed text, then publishes the actual source substring. It does not mean every malformed detector payload is rejected: malformed entries and unusable bounds can still be ignored by the parser. A detector span that ends past the text also fails the record.

Dropped rows show up on `result.failed_records` with `step="entity-detection"`, so you can tell which inputs didn't make it through by comparing input IDs against output IDs and reprocess those on a follow-up pass.

See [Validator pools](models.md#validator-pools) for the YAML syntax and caveats.

### Inspecting detection diagnostics

Use `result.dataframe["final_entities"]` for the public entity output. Its representative `source` can be `detector`, `augmenter`, or `fallback`; it is not a full provenance ledger. `score` is the available native score, or `0.0` when none is available, not a universal probability of correctness. Augmenter-only findings are no longer assigned synthetic confidence `1.0`.

For internal debugging, `result.trace_dataframe` can include `_seed_detection_result`, `_validation_request_inventories`, `_validation_decisions`, `_admission_results`, `_admitted_candidates`, `_augmentation_detection_result`, `_augmentation_admission_results`, `_augmentation_attempts`, `_augmented_candidates`, `_augmentation_response_format`, and `_reconciled_candidates`. These underscore-prefixed structures are internal and may change between releases. `_augmentation_attempts` records attempt outcomes and grounding-failure categories without embedding suggested values or context; `_augmentation_response_format` is `sent` (the schema was sent and the reply was not fenced), `fallback`, `ignored` (a fenced reply although the schema was sent), `unconstrained` (not sent), or empty when augmentation did not run; other trace columns and explicitly enabled raw message traces can contain sensitive source text.


## Entity labels

Anonymizer ships with a comprehensive default label set covering:

- **Direct identifiers** (e.g. `first_name`, `last_name`, `email`, `ssn`, `date_of_birth`, `street_address`)
- **Quasi-identifiers** (e.g. `age`, `city`, `state`, `country`, `occupation`, `company_name`, `date`)
- **Technical data** (e.g. `api_key`, `password`, `url`, `ipv4`, `ipv6`, `device_identifier`)
- **Demographics** (e.g. `gender`, `race_ethnicity`, `religious_belief`, `political_view`, `language`)
- **Financial** (e.g. `credit_debit_card`, `account_number`, `bank_routing_number`, `tax_id`)

The `date` label includes complete dates and partial calendar references, such as a month (`March`), year (`2024`), month and year (`March 2024`), or day of the month (`the 15th`), when the surrounding text establishes their date meaning. Standalone numbers without date context and vague time words such as `today`, `now`, and `soon` are not dates.

To inspect the full list:

```python
from anonymizer import DEFAULT_ENTITY_LABELS
print(DEFAULT_ENTITY_LABELS)
```

Validation and augmentation use context to recognize personal names, including short names, lowercase or uppercase names, and personal initials with or without a following surname, such as initials that stand in for a person in running text. Short name values in structured fields (for example, `"surname": "Ng"`) are recognized the same way. A letter used as a variable, grade, unit, or list marker is not a personal name. Initials are never expanded into inferred names; labels still follow your configured label scope.

The label settings serve different purposes:

- `entity_labels` defines **which entity types** are in scope, such as `api_key`.
- `entity_label_examples` provides **representative values** for those types, such as `sk-ant-api03-abc123`.

The following terms distinguish label scope from example origin:

- A **default label** is present in `DEFAULT_ENTITY_LABELS`; a **non-default label** is absent from it.
- An **explicit label set** is any set supplied through `entity_labels` and may contain default labels, non-default labels, or both.
- **Built-in examples** ship with Anonymizer in `ENTITY_LABEL_EXAMPLES`.
- **Configured examples** are values you supply through `entity_label_examples`.

### How validation treats augmenter values

`Detect(augmenter_values=...)` decides what a validator drop does to a value the augmenter proposed. When unset, it resolves to `"protect"` with the LLM validator and `"validate"` with your own `EntityValidator`. An explicit setting takes precedence with either validator.

- `"protect"`: a value found exactly as written and context-verified, with one of the effective labels, stays protected under the augmenter's label even when the validator drops it; a relabel still applies, and a relabel to a label outside the scope keeps the augmenter's label. Names stay protected. The cost: an ordinary word the augmenter proposes ("May", "will") is redacted everywhere it occurs, so `protect` redacts more than when every value is validated. With a validator that often drops correct values, configuring `date_of_birth` without `date` can also redact other dates, such as meeting dates or deadlines, as `date_of_birth`.
- `"validate"`: the validator decides every augmenter value, as it decides the detector's. This trades coverage for precision: the validator can drop a correct augmenter value, and that value is then released with no advisory.

Under both, a value found only by the longer-word or normalization rule, an occurrence with a particle attached, a value whose context matched none of its occurrences, and a label the augmenter made up in permissive mode, are decided by the validator, and a value whose own label is out of scope is never kept.

```python
Detect(augmenter_values="validate")
```

### Label scope

When you pass `entity_labels` explicitly, the augmenter operates in **strict mode** -- only suggestions whose normalized labels match your list are admitted. When `entity_labels=None`, the augmenter can create additional labels beyond the defaults (e.g., `clinic_name`, `server_name`).

```python
# Strict: only detect these 3 labels
Detect(entity_labels=["first_name", "last_name", "email"])

# Permissive: detect all defaults + LLM can infer new label types
Detect()  # entity_labels=None
```

### Positive examples

Use `entity_label_examples` to help detection recognize dataset- or domain-specific value formats, such as vendor-prefixed API keys, account handles, or organization-specific identifiers. These are positive examples of what a label may look like—not format allowlists, guaranteed matches, negative examples, or replacement templates.

To deterministically exclude an entire label type, use `excluded_entity_labels`. Configured examples cannot express value-level negative examples.

#### Examples for default labels

Configured examples for a default label are appended to its built-in examples:

```python
Detect(entity_label_examples={"api_key": ["sk-ant-api03-abc123"]})
```

Here, `api_key` is already active through `DEFAULT_ENTITY_LABELS`; its built-in examples remain active alongside the configured example.

#### Examples for non-default labels

A configured example does not activate a non-default label. Declare the label explicitly:

```python
Detect(
    entity_labels=["vendor_api_key"],
    entity_label_examples={"vendor_api_key": ["acme_live_abc123"]},
)
```

To detect all defaults plus a non-default label, include both in the explicit label set:

```python
from anonymizer import DEFAULT_ENTITY_LABELS

Detect(
    entity_labels=[*DEFAULT_ENTITY_LABELS, "vendor_api_key"],
    entity_label_examples={"vendor_api_key": ["acme_live_abc123"]},
)
```

Every non-excluded label referenced by `entity_label_examples` must appear in the explicit label set. A missing or misspelled label raises a validation error. Because the label set is explicit, the augmenter is strict.

!!! warning "Examples are sent to model providers"
    Configured examples are embedded in prompts and exported detection builders. Use synthetic patterns, not production credentials, secrets, or real PII. Explicitly enabled raw DataDesigner message traces also contain the rendered prompts.

Configured examples affect detection only; they do not guide substitution or evaluation.

The validator receives the full resolved examples: built-in plus configured examples for default labels, and configured examples for non-default labels. The augmenter receives all active label names but only configured examples, which show it the intended value shape beyond the label name alone. Built-in examples are omitted from the augmenter to limit prompt growth. Keep configured lists short because the validator's full example set is repeated for each validation chunk.

From the CLI, pass the mapping as a JSON object: `--entity-label-examples '{"vendor_api_key": ["acme_live_abc123"]}'`, together with `--entity-labels` for a non-default label.

A custom `detection_workflow` injected into `Anonymizer` is called as
`run(dataframe, *, options, context, latent_goal=None)`. `options` is the call's `DetectionOptions` (from
`Detect.resolve()`), `context` carries the model configs and selections, the data summary and the preview record
count, and `latent_goal` is the Rewrite privacy goal or `None`. The types are in `anonymizer.interface.workflows`. A workflow written for the older keyword
list fails with `TypeError` at its first call.

A workflow must apply `options.builtin_regexes`, `options.regex_rules` and `options.regex_limits`, or raise when it
cannot. `Anonymizer` no longer inspects an injected workflow's signature, so it no longer refuses a workflow that
cannot accept explicitly configured regex options; that check went with the keyword list in v1.

### Excluding entity labels

Use `excluded_entity_labels` to omit specific labels from detection without having to enumerate the entire label set. Excluded labels are removed from the active label set before GLiNER runs. If a model still emits an excluded label, final filtering prevents it from appearing in detection results.

```python
# Detect all defaults except occupation and gender
Detect(excluded_entity_labels=["occupation", "gender"])

# Combine with an explicit label set — exclusions always win
Detect(entity_labels=["first_name", "email", "city"], excluded_entity_labels=["city"])
```

!!! warning
    Exclusions always win. Configured examples for an excluded label are ignored with a warning that names the label but never the example values. A total overlap with the default or explicit label set raises a `ValueError` instead of silently detecting nothing.

### Resolved detection scope

`result.detection_scope` on `run()` and `preview()` results reports the scope the run used: `effective_labels` (after exclusions), `allowed_labels`, `excluded_labels`, and `gliner_threshold`. `allowed_labels` is None when `entity_labels` is unset; validation and augmentation may then produce labels outside `effective_labels`. With explicit `entity_labels`, `allowed_labels` equals `effective_labels` and final entities are restricted to them. In Rewrite mode, latent entities come from a prompt that does not receive the label list, and only exclusions are applied to them. The scope describes final detected entities; `allowed_labels` does not bound the latent entities a rewrite may act on. Finding no entities describes the result under this scope, not proof that the text contains no sensitive information.

## Tuning the threshold

For `gliner_threshold`, start with the default `0.3`. If you're seeing too many false positives, raise it to `0.5`. If entities are being missed, try lowering to `0.2`. The LLM validation step catches many false positives, so erring on the side of lower thresholds is usually safe.

---

## Model roles

The detection pipeline uses three model roles, each mapped to a model alias in the bundled configs:

| Role | Default alias | Purpose |
|------|--------------|---------|
| `entity_detector` | [`gliner-pii-detector`](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi) | GLiNER2 PII model, served through a compatible local endpoint. |
| `entity_validator` | [`gpt-oss-120b`](https://openrouter.ai/openai/gpt-oss-120b) | Validates and reclassifies detected entities. |
| `entity_augmenter` | [`gpt-oss-120b`](https://openrouter.ai/openai/gpt-oss-120b) | Finds entities the NER model missed. |
| `latent_detector` | [`nemotron-30b-thinking`](https://openrouter.ai/nvidia/nemotron-3-nano-30b-a3b) | Identifies inferable entities (rewrite only). |

See [Models](models.md) for how to override these.
