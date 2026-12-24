<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Rewrite

Rewrite changes the text to reduce exposure of explicit identifiers and details that can
identify someone in combination. Even a candidate that passes the configured checks can
retain names or change facts. Review the output against your privacy and utility requirements
before sharing it.

In Python, you can [check a specific value during Rewrite](bound-workflows.md#preserve-a-specific-email-during-rewrite).
Pass a synchronous `evaluator` to `Rewrite` to request repair or withhold a candidate before release.
Use `preserve` for labels to check and an optional `repair` callback for local edits. These options
work in the staged and combined workflows. The CLI's `--preserve` sets the prose privacy goal.

---

## How it works

[Detection](detection.md) runs first (same as [Replace mode](replace.md), plus latent entity detection for context-inferable information). This includes identifying signals that may not be explicitly tagged but can be deduced from combinations of details (e.g., location inferred from contextual cues). The text is then classified by domain, and each entity or attribute is assigned a sensitivity disposition based on contextual risk, recognizing that quasi-identifiers can emerge from any aspect of the text.

The rewriter produces a candidate. The built-in evaluation checks utility and privacy leakage.
The selected risk tolerance determines which findings trigger repair or human review. A local
evaluator can impose an additional requirement. Each repair produces a new candidate that must
be checked again. Neither staged nor combined execution guarantees that repair improves the text.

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

### Require a local check before release

In Python, `Rewrite.evaluator` lets you check each candidate inside the repair loop. Both staged and combined execution keep the stock privacy checks. A local pass cannot override a stock failure.

Use `preserve` for labels whose original text the local evaluator needs to verify. These labels stay out of the replacement map. The evaluator receives one source field, the selected and preserved character ranges, the candidate and its revision. With preservation labels configured, the rule applies only where the detector found a preserved span. Missing detection coverage prevents release. Detection can still miss a value entirely.

This example checks that a field with one detected email address keeps exactly that address. It asks the configured repair model to restore a changed address and withholds ambiguous cases.

```python
import re

from anonymizer import Rewrite
from anonymizer.graph import Span


def check_address(view):
    matches = list(re.finditer(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]+", view.candidate))
    if len(view.preserved) != 1 or len(matches) != 1:
        return view.finding(None, reason="ambiguous_address")
    source = view.preserved[0]
    match = matches[0]
    same = view.source[source.start : source.end] == match.group()
    return view.finding(
        same,
        reason="" if same else "changed_address",
        source_span=source,
        candidate_span=Span(*match.span()),
        repair=not same,
    )


strategy = Rewrite(preserve=("email",), evaluator=check_address, max_repair_iterations=1)
```

You can provide `repair(candidate, finding, remaining)` as the `repair` argument to handle a local correction in Python. Return the revised text. The finding includes only the authorized original slice and the ranges supplied by the evaluator. `remaining` counts attempts left after this call. With two repairs allowed, it takes the values 1 and 0. Stock failures can also trigger the preset's repair process.

A custom evaluator's `reason` stays local. A request for model repair adds
general restoration guidance, the authorized original text if supplied and
any candidate range. Neither full nor targeted model repair receives the
reason as an instruction. For an exact formatting requirement, supply
explicit `Rewrite` instructions or use a local repair callback and check
the result again.

The initial candidate has revision 0. Stock and local repairs share `max_repair_iterations`.
A limit of 0 still allows evaluation of the initial candidate. When both the built-in
checks and your evaluator request repair and you supplied a repair callback, the callback
handles that attempt. Every revision gets a fresh evaluation, even when the text stays
the same. A finding belongs to one field and one revision. A stale finding or an
unresolved required check withholds the entire bound Record.

If a repair fails to produce text, there is no current candidate. The earlier candidate
remains available for diagnosis in the [round history](bound-workflows.md#inspect-rewrite-rounds). Keep that history private.

Callbacks run synchronously in the current process and cannot be saved to JSON. The CLI option `--preserve` still describes the utility goal in `PrivacyGoal`.

### Check for names that survive Rewrite

If your policy requires removing names after titles or in case citations, Python callers can
opt into an extra check. The evaluator looks for names in the source even when the detector
missed them. The repair callback replaces matches in the candidate with `[***]`.

```python
import anonymizer as a


def protect_note(sdk, text):
    data = a.bind([{"id": "note", "text": text}], fields=["text"])
    names = a.Detect(entity_labels=["first_name", "last_name"], builtin_regexes=False)
    strategy = a.Rewrite(
        evaluator=a.check_source_names,
        repair=a.mask_source_names,
        max_repair_iterations=1,
    )
    return sdk.execute(data.detect(names).rewrite(strategy))
```

Suppose the detector found Alice and missed the other names. A rewrite can keep part of
a name even after the title and surname disappear.

| Stage | Example text |
| --- | --- |
| Source | President Amara Davies spoke. See Flores v. Patel, 123 U.S. 456 (2012). Alice left. |
| Candidate | Amara spoke. See Flores v. Patel, 123 U.S. 456 (2012). Maya left. |
| Local edit | `[***] spoke. See [***] v. [***], 123 U.S. 456 (2012). Maya left.` |

The revised text must still pass evaluation. Inspect `result.field("note", "text").rounds`
in a trusted environment. Each entry in a finding's `name_matches` gives a `source_span` and
a `candidate_span` for that revision. Export only from `result.released`.

With `evaluator=a.check_source_names` alone, a match blocks release without requesting
model repair. Built-in privacy checks can still trigger repair independently.
The check rejects `preserve` labels. The mask callback requires this evaluator.
If detection finds no explicit or latent entities, the check still reviews the unchanged
source. A failed check withholds it without invoking the rewriter or repairer.

The same opt-in check uses the built-in local email rule on the source, regardless
of the detection labels. It checks for a whole address, a reused mailbox in another
address, or a complete domain even on its own. For example, if the source contains
`lee@north.example`, local repair turns `alias@NORTH.example` into
`alias@[***]`. It also masks `lee` in `lee@other.example`. Neither result
is a usable contact address. Matching ignores case, so shared domains and
mailboxes can cause unwanted edits. A bare mailbox, a domain suffix or an
obfuscated spelling can still pass.

The check recognizes whole words after Unicode NFC normalization. Besides
titles and citations, it uses cues such as a line starting with `Full name:`,
a professional suffix such as `Esq.`, or a judicial byline such as
`Flores, Circuit Judge.` A changed case needs another cue in the candidate.
That can be a personal title such as `Dr.` just before the word or the
same first name and surname together with at least one uppercase letter.

Other cues include a role or signing phrase before a capitalized pair
(`witness Amara Davies`, `signed by Amara Davies`), a contact field
such as `Contact: Amara Davies`, and a signature line like `Amara J. Davies`.
These cues can mistake an organization or a heading for a person.

For example, after `Dr. Amara Davies` in the source, the candidate
`AMARA DAVIES` supplies both names. An isolated `AMARA` or the lowercase
phrase `amara davies` without a title can still pass. Accents are significant.

Review for missed identifiers and unintended edits. A source containing
`Dr. May` can cause the month `May` to be masked. A citation or date can
still identify the subject. If you have several complete runs, you can
[compare released alternatives](bound-workflows.md#compare-released-rewrite-alternatives)
before choosing an export.

### Limit model repairs to quoted edits

If full repairs lose unrelated details, set `targeted_repair=True` on
`Rewrite`. This changes how the model proposes a repair. It leaves the
initial rewrite and local callbacks unchanged. It works with the stock
runner in both staged and combined execution.

```python
import anonymizer as a

strategy = a.Rewrite(
    targeted_repair=True,
    evaluator=a.check_source_names,
    repair=a.mask_source_names,
)
```

The optional callbacks above handle local masks. You can also use
`a.Rewrite(targeted_repair=True)` alone. For a model repair, the model
quotes each affected phrase from the current draft and supplies a replacement.
It can delete a phrase. Each quote must be unique, exact and disjoint from
the others. Edits stay on a single line and must leave a complete word
untouched (a run of letters or numbers). Text outside the quotes stays verbatim. The whole set of edits
applies together or fails together. Repeated lines, very short drafts and
languages without spaces can make a valid edit difficult.

A rejected response uses the existing correction allowance. If corrections
run out, the repair fails and the draft stays withheld. Each successful
repair still needs a fresh evaluation. No extra repair rounds are granted.
A set of valid edits can delete most facts and still pass evaluation.
Apply a separate retention floor and verify required facts. Repairs cannot reliably recover details
already missing from the initial draft. Check key facts against the source
and inspect review flags before exporting.

### Privacy goal

`PrivacyGoal` tells the rewriter what matters. Defaults work for general-purpose data. Override for domain-specific needs:

```python
from anonymizer import AnonymizerConfig, PrivacyGoal, Rewrite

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
| `{text_col}_rewritten` | Always | The rewritten text, which can be null. Check `result.outcome(row).protected` before export. |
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

!!! note "No entities? No rewrite."

    Records with neither explicit nor latent entities skip generation and start with
    `utility_score=1.0` and `leakage_mass=0.0`. An applicable local check can still withhold
    the unchanged candidate. A record with only latent entities is rewritten under the privacy
    goal. The disposition determines which latent entities receive protection.

---

## Working with flagged records

Repair decisions are made from named *findings* about each evaluated record: `high_leak` (a high-sensitivity entity can still be deduced), `leakage_above_repair` and `leakage_above_flag` (leakage mass above the preset's repair or review threshold), `utility_below_flag` (utility score below the preset's review floor), `replacement_unavailable` (no usable replacement map was produced), `rewrite_missing` (no rewritten text), and `unavailable_evidence` (`leakage_mass`, `utility_score`, or `any_high_leaked` is missing or NaN, so the record cannot be judged). Each `risk_tolerance` preset lists which findings send a record to repair: every preset repairs on `leakage_above_repair`, and every preset except `high` also repairs on `high_leak`. Unavailable evidence does not trigger repair. The one exception is a NaN `any_high_leaked`: for compatibility it also counts as `high_leak`, so it triggers repair under every preset except `high`. An evaluation response that still cannot be parsed after its retries does not trigger repair either: the record is kept rather than dropped and is not listed in `failed_records`, and the metrics that response feeds are null. If it was the privacy response, the rewritten text in the output column is withheld (null), `needs_human_review` is `True` and the outcome is `not_met` with `could_not_assess` reasons; `trace_dataframe` keeps the withheld candidate. When no repair ran, it is the first rewrite in `_full_rewrite`, in both modes. After a repair, both the default staged mode and the combined mode (`Rewrite(use_combined_graph=True)`) keep the latest repair candidate in `_rewritten_text__next`. These are internal columns, not a stable interface. A privacy response that parses but leaves a question unanswered (an omitted question, a null answer, including a null in any of several answers to the same question, or two answers to the same question that differ in answer or confidence) is followed by one more request that asks only those questions; an answer it gives replaces the unanswered one. That request does not count toward the early stop, and a stopped step does not refuse it. A question still unanswered after that request is scored as leaked with full confidence, so it still counts toward `leakage_mass` and repair. When this happens in the final evaluation, the outcome is `not_met` with `could_not_assess` on the check `privacy_coverage` (cause `privacy_items_omitted`), the rewritten text is withheld (null, `available=False`) and `needs_human_review` is `True`. An omission in an earlier round does not count against a repaired candidate whose own evaluation answered every question. The run ends with a warning counting the records whose privacy evaluation, in any round, still left a question unanswered after asking again. A domain classification response that cannot be parsed after its retries classifies the record as `OTHER` instead of dropping it. A meaning-unit or quality-question response that cannot be parsed keeps the record too: its quality evaluation is skipped, `utility_score` is null and `needs_human_review` is `True`, while the privacy evaluation runs as usual. A rewrite response that cannot be parsed keeps the record with no rewritten text: nothing is evaluated during the run, the metrics are null, `needs_human_review` is `True` and the outcome is `not_met`. A repair response that cannot be parsed after its retries keeps the record with no rewritten text either, at any repair round: the failing candidate it was repairing is not released (as for a repair that runs out of rounds, below), the metrics are null, `needs_human_review` is `True` and the outcome is `not_met` (terminal `failed` with the reason `repair_unavailable`; a rewrite response that cannot be parsed gives `rewrite_unavailable`); `trace_dataframe` still holds the first rewrite in `_full_rewrite`, but no repaired text. A final candidate that parses but still fails a privacy check (`high_leak` or `leakage_within_threshold`) is not released either: the rewritten text is withheld (null), `needs_human_review` is `True` and the outcome is `not_met` with those checks `failed` and `available=False`, while the metrics describe the withheld candidate; after a repair, `trace_dataframe` keeps it in `_rewritten_text__next` in both modes. The same holds for a record that was never repaired, including every record under `max_repair_iterations=0` and a record whose high leak the `high` preset does not send to repair; `trace_dataframe` keeps that first rewrite in `_full_rewrite`. A sensitivity disposition response whose number of entries differs from the number of supplied entities is sent back to the model like a response that cannot be parsed; surplus entries are never trimmed, because an entry need not belong to the entity with its position. When no response has the right count after the retries, the record is kept with no disposition: neither the meaning units nor the rewrite is requested, the rewritten text is null, the metrics are null, `needs_human_review` is `True` and the outcome is `not_met` (terminal `failed` with the reason `disposition_unavailable`). Each of these records is logged as a warning naming the column and the request count (for a disposition with the wrong number of entries, both counts, as in `entry_count_mismatch: 4 entries, 2 expected`), and the run ends with one warning counting such records per step, once per record whichever evaluation round had no response. A kept record does not count toward DataDesigner's own early-shutdown error rate; each step stops on its own instead. When, over a step's last `shutdown_error_window` rows, the share without a usable response reaches `shutdown_error_rate` (set through `Anonymizer(data_designer_run_config=RunConfig(...))`; by default 5 of the last 10), that step sends no further requests and logs one warning naming the step, the rate, the window and the threshold. Each repair round counts on its own: staged mode runs each round separately, and combined mode gives each evaluation and repair step name a suffix for its round, starting from `__iteration_0`: `_privacy_qa_reanswer__iteration_0` is the first evaluation and `_rewritten_text__next__iteration_0` the first repair. The stop itself does not raise and never ends the run: rows already past the stopped step finish and are returned, and each row the stopped step refused is listed once in `failed_records` with the reason `stopped_early (<step>)` naming that step, for example `stopped_early (_domain)`; steps that come after the stopped step are not requested for that row, though a step that runs beside it may already have been. A row that failed for another reason keeps that reason, and an error the stop did not cause still fails the run. A dataset smaller than the window never stops, and `disable_early_shutdown=True` turns the stop off. The review flag does not follow a list of findings. After the repair loop, a record has `needs_human_review=True` when one of its final checks fails or cannot be assessed (a high-sensitivity leak, leakage mass above the preset's review threshold, an unanswered privacy question (`privacy_coverage`), or the `replacements_applied` check described below), when its `undetected_value_kept` or `placeholder_in_text` metric is set (described below), or when its utility score is missing or below the preset's review floor. So a record with no rewritten text, with a high leak, with leakage above the review threshold, with utility below the floor, or with unavailable evidence is flagged. A record whose replacement map was unavailable is not flagged for that alone: the final rewritten text decides instead. Values the policy replaces (latent entities excepted) are matched as whole words, ignoring case, accents and invisible format characters (such as a soft hyphen) and with whitespace collapsed, and counted in the source, inside the detected spans, and in the rewritten text. The record is flagged and has the outcome `not_met` (`result.outcome(row)`) when the rewritten text holds such a value more often than the source holds it outside the detected spans, or when the policy's disposition is unavailable: its `replacements_applied` check failed or could not be assessed, so it is not released as protected. A failed `replacements_applied` check also withholds the rewritten text (null, `available=False`), as a failed privacy check does: an original value the record was told to replace is still in the output beyond the bound. `trace_dataframe` keeps the withheld candidate, in `_full_rewrite` or, after a repair, in `_rewritten_text__next`. This holds with a custom `rewrite_runner` whose `run()` forwards to the built-in one, though its result carries no outcome. A check that could not be assessed flags the record but does not withhold its text on its own. A failed check's `cause` lists each value over the bound as `e<i>:N<n>,D<d>,O<o>`, joined by `;`, for example `e0:N2,D1,O2`: the position of the value's first detected span among the record's entities sorted by start, then the counts in the source, inside detected spans, and in the rewritten text; it holds no record text. The record is flagged (its `undetected_value_kept` metric is set) but stays `met` when the rewritten text holds such a value within that bound, that is, a value the source itself holds outside the detected spans, for example a homograph or a repeat that detection missed. A value that detection missed but the rewritten text no longer holds is not flagged by this check; the coverage judge in `Anonymizer.evaluate()` reports missed entities. To see which value an entry names and where it occurs, `result.leftovers(row)` returns one `Leftover` per value, in `cause` order: its `position` (the cause's `i`), the `value` counted, its `key`, the `label` and `span` of the entity at that position, the count `in_source`, the source matches that no detected span contains as `undetected_spans`, and the output matches as `output_spans`; `span` is a `Span(start, end)` and the two collections are `Spans`, ordered sets of them (`text[span.slice]` is the text a span covers). The properties `detected`, `in_output`, `over_bound` (the bound fails) and `undetected_kept` (the output keeps a value the source also holds outside the detected spans) follow from them; for example `[(x.position, x.value, x.output_spans) for x in result.leftovers(0)]`. Unlike `cause`, it returns record text. Both types can be imported for annotations: `from anonymizer import Leftover, MatchKey`. `key` is the value's identity under the folded match `leftovers()` uses. It keeps case, so "Alice" and "alice" are separate entries; values with the same key are counted as one, for example "José" and "Jose", or " Alice " and "Alice". Its text depends on the match mode and is not stable across modes or releases. A row whose rewritten text is null (withheld, as for a failed `replacements_applied` check, or never produced) has no output to count, so `leftovers(row)` raises `ValueError` for it; `result.outcome(row)` keeps the reasons the run assessed, including a failed check's `cause`, and `trace_dataframe` keeps the withheld candidate. A record that is met but flagged has no `cause`; its entries with `undetected_kept` show the kept values. In the presence fallback every occurrence counts as detected, so `undetected_spans` is empty. Every detected span counts, whatever its label, so a value kept under another label (for example "Jordan" detected as a name and kept as a country) still counts against the bound. A record in which no such value has a detected span (none is the value or contains it, for example when `final_entities` is missing) falls back to presence: any occurrence of such a value fails. A value of at most three characters written all in uppercase is matched with its case, so the same code in lower or mixed case in the output is not caught. A value whose first and last characters are Han, Hiragana, Katakana, Thai, Lao, Khmer or Myanmar is matched anywhere in the text when it has two or more characters and is not matched when it has one. The check does not catch a multi-word value of which only one part remains, the original of a generalized value, a value that mixes scripts with only one edge character in the listed scripts, or a Hangul name with a particle attached. A record is also flagged (its `placeholder_in_text` metric is set) but stays `met` when its rewritten text still contains a `[SUBSTITUTE_<LABEL>_<n>]` placeholder from its replacement map: the substitute proposed for a value collided with a value of the record, and the rewriter copied the placeholder. A placeholder leaks nothing, so the record stays protected. The match ignores case, takes the placeholder with or without its brackets, allows `_`, `-` or one space between its words, and allows no separator before the number (`SUBSTITUTE_FIRST_NAME1`). A placeholder without its number, or the label alone, is not matched. `Anonymizer.evaluate()` also sets the review flag when the coverage judge finds entities that detection missed (`missed_entities` is non-empty). To investigate and resolve:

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
