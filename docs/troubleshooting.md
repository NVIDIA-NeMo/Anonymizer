<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Troubleshooting

Symptom-first guide to common problems and how to fix them. Each entry says how to diagnose, what knob to turn, and what to verify after.

For a controlled campaign that establishes quality thresholds before testing concurrency, see [Tune quality before throughput](tuning.md).

For bound fields, inspect `result.released` and `result.field(row_id, name)` as in the [missed name example](#a-name-survives-redact-despite-a-passed-check).

For table results, **first inspect `failed_records`**. Records can be excluded because of model/provider failures, invalid generated responses, or unresolved Substitute mappings. Use each record's `step` and `reason` to distinguish these cases. Once you know the pipeline ran, **run `preview` and inspect rows with quality issues** (`needs_human_review=True`) — the trace columns it produces are where to start.

!!! note "This guide is written against the Python API"

    Diagnostic objects like `result.failed_records` and `result.trace_dataframe` only exist in Python. The CLI is for production batch runs and only emits a per-stage summary line on stderr (`📋 Detection complete — N entities … (K failed) [Xs]`); if `K > 0` you have a problem to investigate, but the CLI can't tell you *which* rows or *why*. Drop into Python (or import the same config from the agent's config file) for everything below.

---

## Diagnostics: what to read first

Most fixes start with one of these.

### Did the run actually complete cleanly?

For tables, inspect workflow and substitution-validation failures. Anonymizer logs a WARNING with the number of failed records, and every reported failed record appears on `result.failed_records` with its step and reason:

```python
for fr in result.failed_records:
    print(fr.record_id, fr.step, fr.reason)
```

Common patterns and what they mean:

| `reason` substring | Likely cause | Action |
|---|---|---|
| `max_tokens` | The model used its whole output budget, often on hidden reasoning, before finishing the answer | Raise `inference_parameters.max_tokens` for that alias in `models.yaml`. See [Models](concepts/models.md) |
| `timed out` | Requests took longer than the alias's timeout, which is 60 seconds when `inference_parameters.timeout` is not set; large `max_tokens` budgets on reasoning models often need longer | Set `inference_parameters.timeout` for that alias in `models.yaml` (the bundled configs use 300). If the reason says local request admission timed out, the request was never sent: lower `max_parallel_requests` instead. See [Models](concepts/models.md) |
| `no error was recorded for this row` | The row never completed and left no error of its own, while other rows failed; `most common:` names their most frequent cause | Investigate the named most-common cause first as a run-level hint; it does not establish why this particular row is missing. Only if rows still go missing, check the shutdown error rate in `data_designer_run_config` |
| `does not match the source span` | The GLiNER server returned entity offsets that are inconsistent with the text | Restart the self-hosted GLiNER server from a current Anonymizer release (see the [self-hosting guide](concepts/self-hosting-gliner.md)); servers started from older code can return offsets that do not match the text |
| `Replacement map incomplete after one retry` | Substitute still lacks one or more exact requested mappings after its missing-pair retry | See [Incomplete Substitute mappings](#incomplete-substitute-mappings) below; this is separate from schema validation retries |
| `Replacement map retry failed` | The missing-pair generation workflow failed before returning a complete map | Inspect the workflow logs for schema, provider, or request errors; already-complete records are retained |
| `Record missing from workflow output` with no other cause, at `step="entity-detection"`, `step="replace-map-generation"` or `step="rewrite-*"` | Often rate limiting (429s) exhausting the retry budget of the model pool | See [Rate limits / dropped rows](#rate-limits-dropped-rows) below |
| `stopped_early (<step>)` | A Rewrite step stopped early: over its last `shutdown_error_window` rows, at least `shutdown_error_rate` of them had no usable model response, so the step sent no further requests and refused this row, whose later steps were not run. Rows already past the step finished and were returned. In combined mode each evaluation and repair step name carries a suffix for its round, starting from `__iteration_0`: `_privacy_qa_reanswer__iteration_0` is the first evaluation and `_rewritten_text__next__iteration_0` the first repair. | Check that step's model; the run's warning names the step, the rate, the window and the threshold. To run every row anyway, set `disable_early_shutdown=True` in `data_designer_run_config` |
| `Output is missing required tracking column` | Internal; file an issue | None |

If `failed_records` is non-empty, **investigate those records first**. Provider failures need model/provider configuration changes; incomplete substitution maps need the [Substitute validation and retry checks](concepts/replace.md#substitute). Treat the reported step and reason as the starting point rather than assuming every failure is an infrastructure problem.

### Rate limits / dropped rows

For rate-limited rows failing at `step="entity-detection"`, a common chain is:
GLiNER candidate set → chunked into validator calls → each call dispatched to a model in the validator pool → `ThrottledModelClient` does AIMD on 429s → if every alias in the pool fails on at least one chunk, the row drops.

Fix in this order:

1. **If failures are at `step="entity-detection"`, add aliases to the validator pool** in `models.yaml`. The validator is the only role that supports a pool — set `entity_validator` to a list of aliases and chunked validation will round-robin across them, giving you failover when one provider rate-limits. Every other role (detector, augmenter, rewriter, evaluator, etc.) is a single alias.
2. **Lower `validator.max_entities_per_call`** (default `100`) on `Detect` if individual validator requests exceed a context or per-request token limit. This is a batching target: an overlapping group larger than the target stays intact in one request and emits a warning. Smaller batches create more calls, each repeating the full resolved label/example section, so they can increase total tokens and may not help with a tokens-per-minute limit.
3. **Switch the heavy alias to a different `provider`** in `providers.yaml`. If you're hammering one tenant's quota, moving to a second deployment of the same model helps more than tuning batch sizes. This is the only lever for non-validator stages (rewrite, evaluate, etc.) since they don't have pools.
4. **Retry only pending keys** after addressing the cause. Use the original private input and the procedure below.

See [Models](concepts/models.md) and [Validator pools](concepts/models.md#validator-pools) for the config shape.

To compare request limits and pool topology without changing accepted quality settings, see [Tune throughput one layer at a time](tuning.md#4-tune-throughput-one-layer-at-a-time).

### Read the preview trace

Rewrite mode `preview` returns intermediate columns alongside the rewritten text. Inspect them via `result.trace_dataframe`:

```python
result = anonymizer.preview(config=config, data=data, num_records=5)
result.trace_dataframe[[
    "_domain",
    "_sensitivity_disposition",
    "leakage_mass",
    "utility_score",
    "needs_human_review",
]]
```

Key columns:

| Column | What it tells you |
|---|---|
| `_domain` | Which domain the classifier picked. Wrong domain → wrong supplement → poor rewrite |
| `_sensitivity_disposition` | Per-entity sensitivity assignments (high/medium/low) |
| `leakage_mass` | Confidence-weighted sum of leaked entities |
| `utility_score` | 0–1 quality preservation score |
| `weighted_leakage_rate` | Leakage normalized by maximum possible leakage |
| `any_high_leaked` | Whether any high-sensitivity entity leaked through |
| `needs_human_review` | Crossed the configured threshold, or (after `evaluate()`) the coverage judge reported missed entities |
| `judge_evaluation` | Final-judge qualitative comments |

### Re-run with `Annotate` to see detection output

When you suspect a detection problem (missed entities, weird labels), run a tiny `preview` with `replace=Annotate()` against the same `Detect` config. The output text shows `<original, label>` for every detected entity in place — easier to eyeball than the trace columns.

```python
from anonymizer import Annotate, AnonymizerConfig

debug_config = AnonymizerConfig(detect=detect, replace=Annotate())
preview = anonymizer.preview(config=debug_config, data=data, num_records=5)
print(preview.dataframe.iloc[0][f"{data.text_column}_with_spans"])
```

---

## Detection problems

### Detection missed an entity I expected

Try in order:

1. **Lower `gliner_threshold`** from `0.3` to `0.2` (or `0.15`). False positives get caught downstream by validation.
2. **Add a configured example** for the relevant default or non-default label. A non-default label must also appear in an explicit `entity_labels` set:

   ```python
   from anonymizer import DEFAULT_ENTITY_LABELS, Detect

   detect = Detect(
       entity_labels=[*DEFAULT_ENTITY_LABELS, "clinical_facility"],
       entity_label_examples={
           "clinical_facility": [
               "North Valley Oncology Center",
               "Lakeside Children's Clinic",
               "Cedar Grove Medical Pavilion",
           ],
       }
   )
   ```

   Providing three or more diverse examples can help show the model the range of values associated with a non-default label. Default labels already have built-in examples, so add only the dataset-specific formats that need extra guidance. Keep configured lists short because they increase prompt size.

   Configured examples are positive guidance, not a format allowlist, so the detector can still find other facility-name formats. A non-default or misspelled label referenced by `entity_label_examples` must appear in the explicit label set or configuration raises a validation error. Use only synthetic examples—the values are included in prompts, exported builders, and explicitly enabled raw message traces.
3. **Set `AnonymizerInput.data_summary`** so the augmenter LLM has domain context. A line like `"De-identified pediatric oncology progress notes"` materially improves coverage.
4. **For rewrite mode**, latent entities are detected separately. If a piece of inferable information (e.g. "during her third round of chemo" → cancer treatment) is being preserved verbatim, the latent detector likely missed it — refine `Rewrite.privacy_goal.protect` to call out the inference category explicitly.

Verify by re-running `preview` with `Annotate` and confirming the entity now appears tagged.

Repeated text is handled occurrence by occurrence. A detected `John Smith` does not automatically create a separate `John` finding elsewhere, and accepting one `May` does not accept every `May`. Inspect the missed occurrence's source context rather than assuming that value propagation or name splitting will fill it in. A grounded augmenter suggestion may match more than one occurrence only when its exact surrounding context also matches.

For augmentation misses, inspect `_augmentation_attempts` in `result.trace_dataframe`. Grounding failures receive one targeted correction attempt; still-ungrounded suggestions are dropped while valid suggestions and existing admitted detections are retained. Check `result.failed_records` separately for delivery or schema failures; a failed record is not a successful output with a missed entity.

### A name survives Redact despite a passed check

A custom detector must report each occurrence. Try this standalone [bound workflow](concepts/bound-workflows.md)
with synthetic text and `NEMO_TELEMETRY_ENABLED=false` set before starting Python. It uses no
model. Both notes have two names, but the first detector returns only the first span.

```python
import re

import anonymizer as a


def all_names(field):
    return tuple(
        a.DetectedSpan(m.start(), m.end(), "first_name", m.group())
        for m in re.finditer(r"\bAlice\b", field.text, re.IGNORECASE)
    )


def first_only(field):
    return all_names(field)[:1]


sdk = a.Anonymizer(data_designer_run_config=a.RunConfig(otel_metrics_port=None))
data = a.bind(
    [{"id": "mixed", "note": "Alice called aLiCe"}, {"id": "exact", "note": "Alice called Alice"}],
    fields=["note"],
)
names = a.Detect(entity_labels=["first_name"], builtin_regexes=False)
result = sdk.execute(data.detect(names, detector=first_only).replace(a.Redact()))

mixed = result.field("mixed", "note")
assert mixed.coverage == "complete" and len(mixed.mentions) == len(mixed.edits) == 1
assert {c.check: c.status for c in mixed.checks}["replacements_applied"] == "passed"
assert {c.check: c.status for c in mixed.outcome.advisories}["undetected_value_kept"] == "failed"
assert result.released["mixed"]["note"] == "[REDACTED_FIRST_NAME] called aLiCe"
assert "exact" not in result.released
assert result.field("exact", "note").reason == "unspanned_value"

fixed = sdk.execute(data.detect(names, detector=all_names).replace(a.Redact()))
for key in ("mixed", "exact"):
    assert len(fixed.field(key, "note").edits) == 2
    assert fixed.released[key]["note"] == "[REDACTED_FIRST_NAME] called [REDACTED_FIRST_NAME]"
```

- **Mixed case.** Complete coverage means the detector answered. The required
  `replacements_applied` check verifies the edit for the one reported span. A separate
  case-folded check finds a surviving copy. Its failed `undetected_value_kept` advisory
  leaves the Record in `released`. Hold it for review before export.
- **Exact repeat.** The missed whole-word `Alice` matches the reported spelling.
  Replace withholds this Record at detection with `unspanned_value`. No edit can fix
  the missing evidence during replacement.

Check source offsets, mentions, edits and advisories privately. Return each intended match
with its original spelling and character offsets, then run detection again. The example
recognizes only one name. Even passing advisories cannot establish that every identifier
was found. If a surviving value must block release, [require a verifier](concepts/graph-sdk/guide-verify-and-require-checks.md#require-an-extra-check-on-a-built-in-workflow)
on the final text.

### Too many false-positive entities

Symptoms: detected entities include obvious common words, dates that aren't dates, etc.

1. **Use `Detect.excluded_entity_labels`** if a whole label type is systematically noisy for your data (e.g. `occupation` tagging generic job words, `age` tagging durations). This is the cleanest fix — excluded labels are removed before GLiNER runs and never appear in results.
   ```python
   Detect(excluded_entity_labels=["occupation", "age"])
   ```
2. **Raise `gliner_threshold`** to `0.5`. This can reduce false positives but also remove real detections; the augmenter may recover misses, but recovery is not guaranteed. Compare annotated previews before and after the change.
3. **Lower `validator.excerpt_window_chars`** (default `500`) if context-driven validation is being misled by far-away sentences. Smaller per-chunk prompts trade context for precision.
4. **Sanity-check the validator with an `Annotate` preview.** A flaky validator (or a misconfigured alias) returns "keep" on almost everything, which presents as recall going way up — easiest spotted by eyeballing the entity list on a handful of rows.

### A new domain isn't being detected well

Symptom: rewrite output is generic-sounding even though the input is clearly in a specialized domain.

1. Inspect `_domain` in `result.trace_dataframe`. If it shows `general` or an unrelated domain, the classifier is missing the cue.
2. Set `AnonymizerInput.data_summary` to name the domain explicitly.
3. If your domain isn't represented in `DOMAIN_SUPPLEMENT_MAP`, the engine falls back to generic supplements and rewrite quality suffers. This is a code-level extension — file an issue, or add the domain to `src/anonymizer/engine/rewrite/domain_classification.py`.

---

## Rewrite quality

### `leakage_mass` is too high

`leakage_mass` is a confidence-weighted sum of leaked entities (high=1.0, medium=0.6, low=0.3). Targets vary by `risk_tolerance`:

| Tolerance | Repair triggers above | Flagged for review above |
|---|---|---|
| `minimal` | 0.6 | 1.0 |
| `low` | 1.0 | 2.0 |
| `moderate` | 1.5 | 2.5 |
| `high` | 2.0 | 3.0 |

If you're consistently above your threshold:

1. **Tighten `risk_tolerance`** one step (e.g. `low` → `minimal`). Cheapest knob.
2. **Refine `privacy_goal.protect`** to name the categories that are leaking. Inspect `_sensitivity_disposition` to see which entities the engine deemed protected — anything classified `low` may be slipping through.
3. **Set `strict_entity_protection=True`** to force every detected entity into a protective disposition.
4. **Increase `max_repair_iterations`** from `3` to `5` if the trace shows leakage shrinking across iterations but not finishing.
5. **Detection coverage** — leakage can't be fixed if the entity wasn't detected. Walk back through "[Detection missed an entity I expected](#detection-missed-an-entity-i-expected)" before giving up.

### `utility_score` is too low

`utility_score` measures how well meaning was preserved (0–1). Below ~0.5 is usually unusable; the human-review threshold depends on `risk_tolerance` (0.3–0.6).

Most common causes:

1. **`protect` is too aggressive** — it's removing things downstream tasks need. Move the over-suppressed content into `preserve`.
2. **`preserve` is too vague** — generic phrasing like "preserve meaning" gives the rewriter no signal. Name the specific facets that matter (clinical findings, argument structure, timeline, etc.).
3. **`risk_tolerance="minimal"` plus `strict_entity_protection=True`** is the most aggressive combination and can over-modify. Loosen one of the two if downstream task quality matters more than blanket coverage.
4. **Repair loop is over-correcting** — inspect repair iterations in the trace. If utility falls each iteration, lower `max_repair_iterations`.

### Most rows have `needs_human_review=True`

Three failure modes look the same in the column:

| Cause | Diagnosis |
|---|---|
| Leakage too high | `weighted_leakage_rate` near 1, or `any_high_leaked=True` |
| Utility too low | `utility_score` below `flag_utility_below` for your tolerance |
| Both | Almost always means `protect` and `preserve` are pulling in opposite directions |

For the third case, the fix is rewriting the privacy goal so it draws a cleaner line between "remove this" and "keep this." See [Choosing a strategy > Privacy goal](concepts/choosing-a-strategy.md#5-rewrite-privacy-goal).

### Repair runs every iteration but never converges

Symptom: every record uses all `max_repair_iterations` and still ends up flagged.

1. The leakage threshold for your `risk_tolerance` may be unreachable for your data. Look at the *floor* of `leakage_mass` across repair iterations — if it plateaus above the threshold, the data has more sensitive content than the threshold permits given current detection coverage.
2. Loosen `risk_tolerance` one step, **only after** confirming detection has caught everything you can see. Loosening before detection is solid just hides the leak.
3. Set `max_repair_iterations=0` for an audit pass. You'll get the metrics without paying for repair attempts that won't succeed, which makes it easy to see how far off you are. Records that fail a privacy check or the `replacements_applied` check have their rewritten text withheld (null); `trace_dataframe` keeps it in `_full_rewrite`.

---

## Pipeline / output issues

### Output rows are missing (`FailedRecord`s)

Start with each failed record's step and reason in [Did the run actually complete cleanly?](#did-the-run-actually-complete-cleanly). Provider errors may require changes to `models.yaml` / `providers.yaml`; incomplete Substitute maps follow the validation and retry behavior below. A workflow-wide error can instead raise `AnonymizerWorkflowError`.

When every record of a batch fails at one model step for a cause of its own (a reply that could not be parsed, or an
input over the model's context width), each record is listed in `failed_records`, as long as the batch is small
enough that DataDesigner does not shut it down early. DataDesigner's early shutdown of a larger all-failed batch still
raises `AnonymizerWorkflowError`: the run stops before every record has an outcome of its own, and Anonymizer does not
invent one for the records the shutdown never reached. For those model failures, you can reduce early shutdown by setting
`disable_early_shutdown=True` in `data_designer_run_config` or running fewer records per call.

### Retry by occurrence

Before the first file run, persist a unique opaque string key per input row, including identical rows.
Set `AnonymizerInput(..., id_column="rid")` if that column is named `rid`. Keep the input and keys private.
A repeated dataframe index, the text itself and a generated ID from a reordered file can all select the wrong rows.

- For each returned `FailedRecord`, `cause` may identify a local regex match cap (`regex_match_limit`)
  or a regex validator exception (`regex_validator_raised`). Check the limit or fix the validator before retrying.
  `None` means no specific code is available. Keep diagnostics private. A code alone does not establish retryability.
- Check that every requested key is accounted for and that no failed key is delivered. Check protection
  outcomes even for returned rows. Record delivery by key in an idempotent sink. Restoring a Session reuses
  assignments and can still return previously delivered rows.
- Filter the saved input to pending keys, keep the same ID column and retry whole records after correction.
  A missing proposal can withhold a record. A thrown proposer exception can abort the call.
  Even a small failed-only regex retry can raise an `AnonymizerError` without per-row results.
  On abort, keep pending keys pending and reconcile with the sink before retrying. Never assign the
  exception's cause to every row or append an entire replay to prior output.

### Incomplete Substitute mappings

Substitute compares the schema-valid, filtered map with the unique `(entity value,
label)` pairs supplied before generation. It retains accepted substitutions and
retries only missing pairs once. If the map is still incomplete, the record is
excluded from successful output and reported at `step="replace-map-generation"`
with `Replacement map incomplete after one retry` in its reason. In `"record"`, a value the
retry still answers twice, with different substitutes, takes its first answer and does not
fail the record.

Check the missing-label counts in the reason, the requested entities, and the
`replacement_generator` model and `Substitute.instructions`. A copied original
that differs only in a supported Unicode space is reconciled only when it has
one unambiguous match under the same label. Other differences or ambiguous matches
remain missing. See [Substitute](concepts/replace.md#substitute) for the exact rules.

A replacement entry with a missing required field, an empty synthetic value, or a
whitespace-only synthetic value fails schema validation instead. DataDesigner
applies its existing whole-response schema retries before the map reaches the
completeness check. Those retries are separate from the single missing-pair retry;
this is not a per-entry recovery mechanism for a schema-rejected response.

### Replacement looks repetitive or unrealistic (Substitute)

Symptoms: every "Alice" becomes "Maya," every city becomes "Springfield," every email becomes `john@example.com`.

1. **Add domain hints to `Substitute.instructions`** — see [Choosing a strategy > Writing Substitute.instructions](concepts/choosing-a-strategy.md#writing-substituteinstructions).
2. **Check the `replacement_generator` model** — small models default-collapse to high-frequency names. Try a stronger model for this role.
3. **If you need stable cross-row mappings**, use `Hash` or post-process `result.trace_dataframe["_replacement_map"]`. `Substitute` is consistent within a row but not across rows: repeated mentions of the same value in one row collapse to one replacement (so a person's name stays consistent in a single document), but across rows the LLM has no shared state, so "Alice" in different rows usually gets different replacements.

### Hash output isn't stable across runs

The digest is deterministic given the same `key`, `digest_length`, and *input text* (casefolded, with runs of whitespace collapsed). The label is **not** part of the digest — but it *is* templated into the output wrapper (default `format_template="<HASH_{label}_{digest}>"`). So:

- **Digest differs across runs**: the key changed, or the detected entity text changed beyond casing and whitespace. Check that every run reads the same key, and check the `<your_text_column>_with_spans` column for the entity text.
- **Only the wrapper differs** (digest is the same, but e.g. `<HASH_FIRST_NAME_abc>` becomes `<HASH_NAME_abc>`): the label changed between runs. The digest is still stable; only the wrapper text moved. To avoid label drift in the output, set `format_template="<HASH_{digest}>"` to drop the label entirely.

### Validation passed but `preview` errors at LLM call

Configuration is structurally valid but a runtime model call failed. Check:

1. The provider for the model alias has an API key set in your environment.
2. The base URL is reachable (corporate VPN / proxy).
3. The model alias actually exists at the provider — `anonymizer validate` checks the alias is in your config; it doesn't dial out to confirm the model is live.
