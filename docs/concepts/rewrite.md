<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Rewrite

Instead of replacing individual entities, rewrite mode transforms the entire text to produce a privacy-safe version that reduces both explicit identifiers and implicit, inferable signals that could lead to re-identification. While overall meaning is preserved where possible, rewrite mode intentionally modifies or removes details when needed to eliminate latent entities and break inference pathways.

---

## How it works

[Detection](detection.md) runs first (same as [Replace mode](replace.md), plus latent entity detection for context-inferable information). This includes identifying signals that may not be explicitly tagged but can be deduced from combinations of details (e.g., location inferred from contextual cues). The text is then classified by domain, and each entity or attribute is assigned a sensitivity disposition based on contextual risk, recognizing that quasi-identifiers can emerge from any aspect of the text.

The text is then rewritten to reduce identifiability, applying targeted transformations that disrupt inference (e.g., weakening or removing linking details) rather than simply rewording content. The rewritten output is evaluated for both quality and privacy leakage using adversarial testing. If thresholds are exceeded, the system automatically refines the rewrite. Any records that failed to meet standards are tagged for human review.

!!! note "Replacement-map validation"

    Rewrite's generated replacement maps share the [Substitute schema rules](replace.md#substitute): synthetic values must contain at least one non-whitespace character, while valid one-character values remain allowed. DataDesigner's existing whole-response schema retries apply to map generation. The single missing-pair retry and Unicode-space reconciliation described for Substitute do not apply to Rewrite; its handling of omitted mappings remains unchanged.

---

## Key concepts

**Sensitivity** measures an entity’s privacy risk in the context of the document, considering the information retained alongside it. In normal mode, entities rated `low` use `leave_as_is`, while entities rated `medium` or `high` receive protection. With `strict_entity_protection=True`, every entity receives protection, including entities rated `low`; protection alone does not raise their sensitivity. Sensitivity also feeds downstream leakage scoring.

If the model incorrectly selects `leave_as_is`, the decision is corrected after the entity's
category is known. Direct identifiers become `high` / `replace`, regardless of the model's
initial sensitivity. Other high entities use `replace`, medium entities use `generalize`,
and low entities are retained in normal mode or generalized in strict mode.

The prompt requests a `low_sensitivity_reason` for every low rating, whether the entity is protected or retained. A missing or blank reason does not fail the record or change its sensitivity or protection method. The reason explains the original information’s limited linkage or recognition risk; a planned edit does not justify a low rating.

| Level | Meaning | Examples | Leakage weight |
|-------|---------|---------|----------------|
| `high` | Exposure alone can identify a person | Names, ID numbers, contact details | 1.0 |
| `medium` | Meaningfully narrows the identity space | Location, occupation, age | 0.6 |
| `low` | Minimal standalone identifying power | Generic attributes, widely shared traits | 0.3 |

**Protection method** describes how a sensitive entity is transformed. The choice reflects a holistic view of the document — what other entities are being protected and how, then shapes what each individual entity needs.

| Method | What it does | Typical use |
|--------|-------------|-------------|
| `replace` | Substitutes the entity with a plausible synthetic alternative | Direct identifiers (names, IDs, contact details) |
| `generalize` | Replaces the entity with a broader form | Quasi-identifiers (exact date → quarter, city → region) |
| `suppress_inference` | Rewrites the surrounding text to remove cues that enable the inference | Latent entities that are implied rather than stated |
| `remove` | Deletes the entity entirely | Cases where neither replacement nor generalization can preserve meaning without retaining the identifying detail |
| `leave_as_is` | Leaves the entity unchanged | Entities judged not to require protection in context |

---

## Basic usage

```python
from anonymizer import Anonymizer, AnonymizerConfig, AnonymizerInput, Rewrite

anonymizer = Anonymizer()

config = AnonymizerConfig(rewrite=Rewrite())
data = AnonymizerInput(source="data.csv", text_column="text")

preview = anonymizer.preview(config=config, data=data, num_records=3)
preview.display_record()
```

---

## Configuration

| Field | Default | Description |
|-------|---------|-------------|
| `privacy_goal` | Auto-populated | What to protect and what to preserve. |
| `instructions` | `None` | Additional instructions for the rewrite and repair models, passed as literal text (template syntax is not interpreted). The privacy goal takes precedence, and the evaluator and judges do not see them. CLI: `--instructions`. |
| `risk_tolerance` | `low` | Preset controlling repair and review thresholds: `minimal`, `low`, `moderate`, `high`. |
| `max_repair_iterations` | `3` | Maximum repair rounds. Set to 0 to disable repair. |
| `strict_entity_protection` | `False` | If `True`, forces every detected entity to be protected regardless of risk. No entity can be left unchanged. |

### Privacy goal

`PrivacyGoal` tells the rewriter what matters. Defaults work for general-purpose data. Override for domain-specific needs:

```python
from anonymizer.config.rewrite import PrivacyGoal

config = AnonymizerConfig(
    rewrite=Rewrite(
        privacy_goal=PrivacyGoal(
            protect="All patient identifiers and clinical facility names",
            preserve="Clinical findings, treatment plans, and medical terminology",
        )
    )
)
```

!!! tip "Be specific"

    The more precise the `protect` and `preserve` fields, the better the rewriter targets sensitive content while retaining what matters.

### Risk tolerance

Controls the automated repair loop and human review flagging. Each preset bundles a coherent set of behaviors:

| Preset | Repair threshold | Repair on any high leak | Flag utility below | Flag leakage above |
|--------|-----------------|------------------------|--------------------|--------------------|
| `minimal` | 0.6 | Yes | 0.6 | 1.0 |
| `low` | 1.0 | Yes | 0.5 | 2.0 |
| `moderate` | 1.5 | Yes | 0.4 | 2.5 |
| `high` | 2.0 | No | 0.3 | 3.0 |

The **repair threshold** is the leakage mass above which a record is sent for repair.
> Leakage mass is a confidence-weighted sum of leaked entities, where each entity's weight reflects its sensitivity (high=1.0, medium=0.6, low=0.3).
> A leakage mass of 1.0 roughly equals one high-sensitivity entity leaked at full confidence.

Privacy questions are generated only for entities assigned a protective method. Entities assigned `leave_as_is` receive no privacy question and do not contribute to leakage mass. A protected low-sensitivity entity does receive a question: if the judge answers yes with confidence 0.8, it contributes `0.3 × 0.8 = 0.24`.

```python
config = AnonymizerConfig(
    rewrite=Rewrite(
        risk_tolerance="minimal",
        max_repair_iterations=3,
    )
)
```

### Strict entity protection

By default, some entities — particularly quasi-identifiers judged to be low-risk in context — may be left unchanged. Setting `strict_entity_protection=True` overrides this: every detected entity is forced into an active protection method, and no entity can be left as-is. Sensitivity can still be `low`, `medium`, or `high`; strict mode does not promote a low rating merely because the entity must be protected.

`strict_entity_protection` controls which entities require protection. `risk_tolerance` controls repair and human-review decisions after evaluation. Enabling strict protection does not change the preset thresholds.

```python
config = AnonymizerConfig(
    rewrite=Rewrite(
        strict_entity_protection=True,
    )
)
```

!!! tip "When to use this"

    Use `strict_entity_protection` when you need a blanket policy that protects all entities regardless of contextual risk — for example, in medical, legal, or financial data where even seemingly benign attributes (gender, marital status, occupation) must be modified. For finer control over which entity types are always protected, combine this with a specific [`privacy_goal`](#privacy-goal).

---

## Output columns

| Column | When available | Description |
|--------|---------------|-------------|
| `{text_col}_rewritten` | Always | The privacy-safe rewritten text. |
| `utility_score` | Always | Quality preservation (0.0--1.0). Higher is better. |
| `leakage_mass` | Always | Weighted privacy leakage. Lower is better. |
| `weighted_leakage_rate` | Always | Normalized leakage (0.0--1.0) relative to the maximum possible leakage mass. |
| `any_high_leaked` | Always | Whether any high-sensitivity entity leaked through. |
| `needs_human_review` | Always | Flag for records that may need manual review. |
| `entity_coverage` | After `evaluate()` | Fraction of the judge's unique, normalized PII candidate values that the anonymizer detected (`n_covered / n_candidates`); `1.0` if no candidates were missed or the judge found no PII, `None` if judge unavailable. |
| `missed_entities` | After `evaluate()` | Unique candidate values not detected by the anonymizer, each with value, judge-assigned label, and reasoning. |
| `judge_evaluation` | After `evaluate()` | Dict with `privacy`, `quality`, and `style` rubric scores and reasoning. |
| `detection_valid` | After `evaluate(config=EvaluateConfig(compute_detection_validity=True))` | Fraction of detected entities that passed the detection judge (0.0--1.0); `None` if judge unavailable. Opt-in, off by default. |
| `detection_invalid_entities` | After `evaluate(config=EvaluateConfig(compute_detection_validity=True))` | Flagged detections with value, label, and one-sentence reasoning. |

Use `preview.trace_dataframe` for the full pipeline trace (domain, disposition, QA pairs, repair iterations).

The columns marked "Always" are produced by the built-in rewrite runner. With a custom `rewrite_runner` that overrides `run()` or `run_with_detection()` without forwarding to the built-in one, the result holds the columns that runner returns: the output dataframe keeps the public ones and `trace_dataframe` keeps all of them, and a runner that returns no `{text_col}_rewritten` column gets an output shaped like a detection-only result. Anonymizer adds only `needs_human_review` for a record whose augmenter value could not be located (see [Working with flagged records](#working-with-flagged-records)). A `run()` override's rows are matched to the input by record id: a row whose id is missing, unknown or repeated is not returned, and its record is listed in `failed_records` with the reason `unplaced_output` unless the runner already failed it. The rows a `run_with_detection()` override returns are not checked against the input records.

!!! note "No entities? No rewrite."

    Records with neither explicit nor latent entities pass through unchanged with `utility_score=1.0` and
    `leakage_mass=0.0`. A record with only latent entities is rewritten under the privacy goal: the disposition
    decides whether each latent entity is protected. These defaults come from the built-in runner; a custom `rewrite_runner` that overrides `run()` or `run_with_detection()` without forwarding to the built-in one returns its own values for such records.

---

## Working with flagged records

Repair decisions are made from named *findings* about each evaluated record: `high_leak` (a high-sensitivity entity can still be deduced), `leakage_above_repair` and `leakage_above_flag` (leakage mass above the preset's repair or review threshold), `utility_below_flag` (utility score below the preset's review floor), `replacement_unavailable` (no usable replacement map was produced), `rewrite_missing` (no rewritten text), and `unavailable_evidence` (`leakage_mass`, `utility_score`, or `any_high_leaked` is missing or NaN, so the record cannot be judged). Each `risk_tolerance` preset lists which findings send a record to repair: every preset repairs on `leakage_above_repair`, and every preset except `high` also repairs on `high_leak`. Unavailable evidence does not trigger repair. The one exception is a NaN `any_high_leaked`: for compatibility it also counts as `high_leak`, so it triggers repair under every preset except `high`. An evaluation response that still cannot be parsed after its retries does not trigger repair either: the record is kept rather than dropped and is not listed in `failed_records`, and the metrics that response feeds are null. If it was the privacy response, the rewritten text in the output column is withheld (null), `needs_human_review` is `True` and the outcome is `not_met` with `could_not_assess` reasons; `trace_dataframe` keeps the withheld candidate. When no repair ran, it is the first rewrite in `_full_rewrite`, in both modes. After a repair, both the default staged mode and the combined mode (`Rewrite(use_combined_graph=True)`) keep the latest repair candidate in `_rewritten_text__next`. These are internal columns, not a stable interface. A privacy response that parses but leaves a question unanswered (an omitted question or a null answer) is followed by one more request that asks only those questions; an answer it gives replaces the unanswered one. That request does not count toward the early stop, and a stopped step does not refuse it. A question still unanswered after that request is scored as leaked with full confidence, so it still counts toward `leakage_mass` and repair. When this happens in the final evaluation, the outcome is `not_met` with `could_not_assess` on the check `privacy_coverage` (cause `privacy_items_omitted`), the rewritten text is withheld (null, `available=False`) and `needs_human_review` is `True`. An omission in an earlier round does not count against a repaired candidate whose own evaluation answered every question. The run ends with a warning counting the records whose privacy evaluation, in any round, still left a question unanswered after asking again. A domain classification response that cannot be parsed after its retries classifies the record as `OTHER` instead of dropping it. A meaning-unit or quality-question response that cannot be parsed keeps the record too: its quality evaluation is skipped, `utility_score` is null and `needs_human_review` is `True`, while the privacy evaluation runs as usual. A rewrite response that cannot be parsed keeps the record with no rewritten text: nothing is evaluated during the run, the metrics are null, `needs_human_review` is `True` and the outcome is `not_met`. A repair response that cannot be parsed after its retries keeps the record with no rewritten text either, at any repair round: the failing candidate it was repairing is not released (as for a repair that runs out of rounds, below), the metrics are null, `needs_human_review` is `True` and the outcome is `not_met` (terminal `failed` with the reason `repair_unavailable`; a rewrite response that cannot be parsed gives `rewrite_unavailable`); `trace_dataframe` still holds the first rewrite in `_full_rewrite`, but no repaired text. A final candidate that parses but still fails a privacy check (`high_leak` or `leakage_within_threshold`) is not released either: the rewritten text is withheld (null), `needs_human_review` is `True` and the outcome is `not_met` with those checks `failed` and `available=False`, while the metrics describe the withheld candidate; after a repair, `trace_dataframe` keeps it in `_rewritten_text__next` in both modes. The same holds for a record that was never repaired, including every record under `max_repair_iterations=0` and a record whose high leak the `high` preset does not send to repair; `trace_dataframe` keeps that first rewrite in `_full_rewrite`. The built-in runner withholds the text: this holds with a custom `rewrite_runner` whose `run()` or `run_with_detection()` forwards to the built-in one, and a custom `rewrite_runner` that overrides `run()` or `run_with_detection()` without forwarding to the built-in one has its text released as it returns it. A sensitivity disposition response whose number of entries differs from the number of supplied entities is sent back to the model like a response that cannot be parsed; surplus entries are never trimmed, because an entry need not belong to the entity with its position. When no response has the right count after the retries, the record is kept with no disposition: neither the meaning units nor the rewrite is requested, the rewritten text is null, the metrics are null, `needs_human_review` is `True` and the outcome is `not_met` (terminal `failed` with the reason `disposition_unavailable`). Each of these records is logged as a warning naming the column and the request count (for a disposition with the wrong number of entries, both counts, as in `entry_count_mismatch: 4 entries, 2 expected`), and the run ends with one warning counting such records per step, once per record whichever evaluation round had no response. A kept record does not count toward DataDesigner's own early-shutdown error rate; each step stops on its own instead. When, over a step's last `shutdown_error_window` rows, the share without a usable response reaches `shutdown_error_rate` (set through `Anonymizer(data_designer_run_config=RunConfig(...))`; by default 5 of the last 10), that step sends no further requests and logs one warning naming the step, the rate, the window and the threshold. Each repair round counts on its own: staged mode runs each round separately, and combined mode gives each evaluation and repair step name a suffix for its round, starting from `__iteration_0`: `_privacy_qa_reanswer__iteration_0` is the first evaluation and `_rewritten_text__next__iteration_0` the first repair. The stop itself does not raise and never ends the run: rows already past the stopped step finish and are returned, and each row the stopped step refused is listed once in `failed_records` with the reason `stopped_early (<step>)` naming that step, for example `stopped_early (_domain)`; steps that come after the stopped step are not requested for that row, though a step that runs beside it may already have been. A row that failed for another reason keeps that reason, and an error the stop did not cause still fails the run. A dataset smaller than the window never stops, and `disable_early_shutdown=True` turns the stop off. The review flag does not follow a list of findings. After the repair loop, a record has `needs_human_review=True` when one of its final checks fails or cannot be assessed (a high-sensitivity leak, leakage mass above the preset's review threshold, an unanswered privacy question (`privacy_coverage`), or the `replacements_applied` check described below), when its `undetected_value_kept` or `placeholder_in_text` metric is set (described below), when its `augmenter_unlocated` metric is set (the augmenter proposed a value that could not be found in the text; the record stays `met`, its outcome carries the advisory `augmenter_unlocated` naming the count and the configured labels, and a record that passes through because none of its proposals was found is flagged and advised too; a custom `rewrite_runner` that overrides `run()` or `run_with_detection()` without forwarding to the built-in one gets only the review flag, no advisory), or when its utility score is missing or below the preset's review floor. The built-in runner sets the flag for each of these, and so does a custom `rewrite_runner` whose `run()` or `run_with_detection()` forwards to the built-in one; a custom `rewrite_runner` that overrides `run()` or `run_with_detection()` without forwarding to the built-in one sets `needs_human_review` itself, except for `augmenter_unlocated`, which Anonymizer sets. So a record with no rewritten text, with a high leak, with leakage above the review threshold, with utility below the floor, or with unavailable evidence is flagged. A record whose replacement map was unavailable is not flagged for that alone: the final rewritten text decides instead. Values the policy replaces (latent entities excepted) are matched as whole words, ignoring case, accents and invisible format characters (such as a soft hyphen) and with whitespace collapsed, and counted in the source, inside the detected spans, and in the rewritten text. The record is flagged and has the outcome `not_met` (`result.outcome(row)`) when the rewritten text holds such a value more often than the source holds it outside the detected spans, or when the policy's disposition is unavailable: its `replacements_applied` check failed or could not be assessed, so it is not released as protected. A failed `replacements_applied` check also withholds the rewritten text (null, `available=False`), as a failed privacy check does: an original value the record was told to replace is still in the output beyond the bound. `trace_dataframe` keeps the withheld candidate, in `_full_rewrite` or, after a repair, in `_rewritten_text__next`. This holds with a custom `rewrite_runner` whose `run()` forwards to the built-in one, though its result carries no outcome. A check that could not be assessed flags the record but does not withhold its text on its own. A failed check's `cause` lists each value over the bound as `e<i>:N<n>,D<d>,O<o>`, joined by `;`, for example `e0:N2,D1,O2`: the position of the value's first detected span among the record's entities sorted by start, then the counts in the source, inside detected spans, and in the rewritten text; it holds no record text. The record is flagged (its `undetected_value_kept` metric is set) but stays `met` when the rewritten text holds such a value within that bound, that is, a value the source itself holds outside the detected spans, for example a homograph or a repeat that detection missed. A value that detection missed but the rewritten text no longer holds is not flagged by this check; the coverage judge in `Anonymizer.evaluate()` reports missed entities. To see which value an entry names and where it occurs, `result.leftovers(row)` returns one `Leftover` per value, in `cause` order: its `position` (the cause's `i`), the `value` counted, its `key`, the `label` and `span` of the entity at that position, the count `in_source`, the source matches that no detected span contains as `undetected_spans`, and the output matches as `output_spans`; `span` is a `Span(start, end)` and the two collections are `Spans`, ordered sets of them (`text[span.slice]` is the text a span covers). The properties `detected`, `in_output`, `over_bound` (the bound fails) and `undetected_kept` (the output keeps a value the source also holds outside the detected spans) follow from them; for example `[(x.position, x.value, x.output_spans) for x in result.leftovers(0)]`. Unlike `cause`, it returns record text. Both types can be imported for annotations: `from anonymizer import Leftover, MatchKey`. `key` is the value's identity under the folded match `leftovers()` uses. It keeps case, so "Alice" and "alice" are separate entries; values with the same key are counted as one, for example "José" and "Jose", or " Alice " and "Alice". Its text depends on the match mode and is not stable across modes or releases. A row whose rewritten text is null (withheld, as for a failed `replacements_applied` check, or never produced) has no output to count, so `leftovers(row)` raises `ValueError` for it; `result.outcome(row)` keeps the reasons the run assessed, including a failed check's `cause`, and `trace_dataframe` keeps the withheld candidate. A record that is met but flagged has no `cause`; its entries with `undetected_kept` show the kept values. In the presence fallback every occurrence counts as detected, so `undetected_spans` is empty. Every detected span counts, whatever its label, so a value kept under another label (for example "Jordan" detected as a name and kept as a country) still counts against the bound. A record in which no such value has a detected span (none is the value or contains it, for example when `final_entities` is missing) falls back to presence: any occurrence of such a value fails. A value of at most three characters written all in uppercase is matched with its case, so the same code in lower or mixed case in the output is not caught. A value whose first and last characters are Han, Hiragana, Katakana, Thai, Lao, Khmer or Myanmar is matched anywhere in the text when it has two or more characters and is not matched when it has one. The check does not catch a multi-word value of which only one part remains, the original of a generalized value, a value that mixes scripts with only one edge character in the listed scripts, or a Hangul name with a particle attached. A record is also flagged (its `placeholder_in_text` metric is set) but stays `met` when its rewritten text still contains a `[SUBSTITUTE_<LABEL>_<n>]` placeholder from its replacement map: the substitute proposed for a value collided with a value of the record, and the rewriter copied the placeholder. A placeholder leaks nothing, so the record stays protected. The match ignores case, takes the placeholder with or without its brackets, allows `_`, `-` or one space between its words, and allows no separator before the number (`SUBSTITUTE_FIRST_NAME1`). A placeholder without its number, or the label alone, is not matched. `Anonymizer.evaluate()` also sets the review flag when the coverage judge finds entities that detection missed (`missed_entities` is non-empty). To investigate and resolve:

**Diagnose:** Use `trace_dataframe` to inspect the flagged record's intermediate columns — disposition, leakage breakdown, repair iterations, and judge evaluation.

```python
flagged = result.trace_dataframe[result.trace_dataframe["needs_human_review"] == True]
flagged[["utility_score", "leakage_mass", "any_high_leaked"]].head()
```

**Tune and re-run:** Adjust settings and re-run on flagged records:

- Increase `max_repair_iterations` to give the rewriter more attempts.
- Refine `privacy_goal` with more specific `protect` / `preserve` instructions for the domain.
- Lower `risk_tolerance` (e.g. `minimal`) to trigger more aggressive repair.
- Enable `strict_entity_protection=True` to ensure no detected entity is left unchanged in the output regardless of risk.

**Last resort:** Manually edit or exclude records that resist automated repair — some text is inherently difficult to rewrite without losing utility or leaking identifiers, and requires your judgement as the expert.

---

## Known limits

- In Thai, Lao, Khmer, Myanmar, Chinese and Japanese text, which is written without spaces, the `replacements_applied` check can find a value of two or more characters inside a longer word, so a rewrite that uses a different word containing a value the policy replaces fails `replacements_applied` and is withheld; `result.outcome(row)` shows the failed check and `trace_dataframe` keeps the withheld candidate.
- The replacement map given to the rewriter avoids only the originals of the same record, so a proposed replacement can be another record's detected original, such as a name or place from elsewhere in the dataset, and the row can still be released as `met`.

## Model roles

Rewrite uses multiple LLM roles. All default to models in the [bundled configs](models.md):

| Role | Default | Purpose |
|------|---------|---------|
| `domain_classifier` | `gpt-oss-120b` | Classifies text domain. |
| `entity_classifier` | Uses `disposition_analyzer` unless explicitly selected | Classifies custom explicit entity labels as direct or quasi-identifiers. Default labels are classified locally. |
| `disposition_analyzer` | `gpt-oss-120b` | Assigns sensitivity levels. |
| `meaning_extractor` | `gpt-oss-120b` | Extracts meaning units. |
| `qa_generator` | `gpt-oss-120b` | Generates QA pairs for evaluation. |
| `rewriter` | `gpt-oss-120b` | Generates the rewritten text. |
| `evaluator` | `nemotron-30b-thinking` | Evaluates quality and leakage. |
| `repairer` | `gpt-oss-120b` | Repairs high-leakage rewrites. |

The entity-classification LLM classifies the dataset's detected custom labels together once,
then reuses the categories across all records. Default labels are resolved locally without
an LLM call. An explicit `disposition_analyzer` override also supplies the classifier unless
you select `entity_classifier` explicitly; unrelated overrides preserve the bundled default.

Every requested custom label must have a classification. Conflicting categories for the
same label are rejected; identical duplicate classifications are accepted. Invalid responses
receive one correction attempt with validation feedback. If that attempt is also invalid,
the shared classification step fails the run instead of continuing to sensitivity disposition
with incomplete or contradictory classifications.

---

## Evaluating rewrite output

After running rewrite, you can score detection recall and the holistic rewrite quality using LLM-as-judge evaluation. See [Evaluation](evaluation.md) for details on the always-on entity coverage judge, the three rewrite quality rubrics (privacy, quality, style), the opt-in detection judge, and how to call `Anonymizer.evaluate()`.

---

## Reading each row's outcome

`run()` and `preview()` return one outcome per output row: `result.outcome(row)` is a `TargetOutcome`, the type the
[graph SDK](graph-sdk.md) uses. Three of its fields answer separate questions:

| Field | Question | Values |
|---|---|---|
| `terminal` | Did every step run for the row? | `success`, `failed`, `cancelled`, `blocked` |
| `qualification` | Did every required check pass on the final text? | `met`, `not_met`, `not_assessed` |
| `protected` | May the row's output be released? | `True`, `False` |

A row that is not released stays in the output frame, so read its outcome before you use the row. `reasons` says
why a row is `not_met`, and `advisories` holds checks that are reported but never change release. A row position
outside the result raises `IndexError`, as does a result from a custom `replace_runner` or `rewrite_runner`, which
carries no outcomes.

In Rewrite mode, `not_met` means a final check on the rewritten text failed or could not be assessed, such as the
`replacements_applied` check. [Working with flagged records](#working-with-flagged-records) lists those checks and
how a failed check's `cause` names the values involved without record text. Rewrite rows carry no advisory.
