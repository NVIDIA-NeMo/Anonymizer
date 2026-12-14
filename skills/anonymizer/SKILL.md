---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
name: anonymizer
description: Use when the user wants to anonymize a text dataset, redact PII, de-identify free-text data, or rewrite text to remove sensitive or inferable identifying information. Produces a runnable Python script that calls the NeMo Anonymizer pipeline (detection → replace or rewrite).
license: Apache-2.0
metadata:
  author: Aaron Gonzales <aagonzales@nvidia.com>
---

# Before You Start

Do not explore the workspace first. The workflow's data-inspection step shows you what you need.

# Goal

Anonymize a text dataset using NeMo Anonymizer in the way the user describes:

$ARGUMENTS

The output is a single runnable Python script that builds an `AnonymizerConfig`, previews results on a few rows, inspects failures and quality metrics, optionally scores output with LLM-as-judge evaluation (Replace and Rewrite modes), and (on user approval) runs the full pipeline. The script is the durable artifact — the user keeps it for re-runs, version control, and production.

# Workflow

Read `references/interactive.md` and follow it. Anonymization is high-stakes,
so there is no autopilot mode. Even when the user says "you decide" or "be
opinionated", ask the minimum questions needed to choose `risk_tolerance` and
phrase `privacy_goal`. The user must make those choices based on their
regulatory and business context.

# Rules

- **Always preview before running the full pipeline.** Preview is cheap; a full run can be expensive and slow.
- **If `result.failed_records` is non-empty after preview, fix that *before* tweaking strategy.** Dropped rows are a model/provider/infra problem (rate limits, auth, etc.), not a config problem. Strategy knobs won't help. See `docs/troubleshooting.md` "Did the run actually complete cleanly?" or the [published troubleshooting guide](https://nvidia-nemo.github.io/Anonymizer/dev/troubleshooting/).
- **Ask the user which mode.** Briefly describe both: Replace detects entities and replaces each in place (faster, cheaper, keeps shape); Rewrite transforms the full text to also remove inferable identifiers (more expensive, may restructure). Use the data shape as a hint — free-text with implicit identifiers (clinical notes, biographies, depositions) leans Rewrite; structured records / log lines lean Replace — but the user picks.
- **For cross-record consistency** (same value → same replacement everywhere), use `Hash`, not `Substitute`. `Substitute` is consistent within a row only.
- **In Replace mode, default to `Substitute`** if the user hasn't specified a strategy. It's the most general-purpose choice and matches the bulk of production usage.
- **`Annotate` is for inspection, not production.** Its output keeps the original entity text and is not privacy-safe. Use it during iteration to confirm detection is working, then switch.
- **Evaluation is opt-in and runs as a separate step** (Replace and Rewrite modes). After `preview()` / `run()`, call `anonymizer.evaluate(result)` to score the output with LLM-as-judge. **Entity coverage always runs** in both modes — it reports detection recall over the judge's unique candidate values (`entity_coverage` + `missed_entities`). On top of that: Replace `Substitute` adds three quality judges (type fidelity, relational consistency, attribute fidelity); Rewrite adds the holistic privacy/quality/style judge. Detection validity is **opt-in** via `EvaluateConfig(compute_detection_validity=True)` (off by default). Evaluation is diagnostic — it scores quality, it does not change the anonymized output.
- **Always set `data_summary` on the input**, even briefly. It is the single cheapest quality lever and it improves both detection and rewrite.
- **Use `TextRecordsInput` when text is already in memory.** Give every `TextRecord` a unique caller ID; completed rows and `failed_records` retain it. Keep `AnonymizerInput` for CSV or Parquet sources.
- **Never claim privacy guarantees.** Anonymizer is best-effort. Outputs may need human review depending on `risk_tolerance`. Tell the user this when you finalize.

# Usage Tips and Common Pitfalls

- **`Detect.entity_labels=None` (the default) is permissive** — the augmenter LLM may invent labels not in `DEFAULT_ENTITY_LABELS`. Setting an explicit list switches to **strict mode** where *only* the listed labels are detected.
- **Label terminology:** A **default label** is present in `DEFAULT_ENTITY_LABELS`, while any label not present in this list is called a  **non-default label**. An **explicit label set** is supplied through `entity_labels` and may contain either kind.
- **`Detect.entity_label_examples` provides configured positive examples for detection.** For a default label, configured examples are appended to its built-in examples. Every non-default label referenced by `entity_label_examples` must also appear in the explicit `entity_labels` set. To keep every default while adding one, use `entity_labels=[*DEFAULT_ENTITY_LABELS, "clinical_facility"]`. Configured examples are soft detection guidance: they do not limit detection to the listed value formats, and they are not passed to substitution or evaluation. Keep configured examples concise and lists short to limit prompt growth, token cost, latency, and context-window pressure. Use synthetic values because configured examples are included in prompts, exported builders, provider requests, and explicitly enabled raw message traces.
- **`Detect.excluded_entity_labels`** removes specific label types from the active detection scope and final results. Use it when a label type is systematically noisy for your data or should never be anonymized (e.g. `Detect(excluded_entity_labels=["occupation", "gender"])`). Exclusions take precedence over labels and examples; configured examples for excluded labels are ignored with a warning. If exclusions empty the default or explicit label set, `Detect` raises a `ValueError`.
- **`Detect.ignored_entity_values`** adds exact, case-sensitive whole values to a built-in set of literal values that should never be tagged, such as `credit card`, `Visa`, and `email`. Matches apply across all labels at final explicit entity filtering; no whitespace normalization or substring matching occurs. Blank entries are rejected and exact duplicates are removed. Earlier traces retain the detections and `_detected_tagged_text`; public span tags reflect filtered `final_entities`. Exported detection builders apply the same filter and serialize the effective ignored-value list; consume `final_entities` for filtered output. This does not exclude latent entities or independent evaluation candidates, or guarantee unchanged rewritten text.
- **GLiNER is zero-shot** — entity labels are natural-language concept names (e.g. `"clinical_facility"`, `"internal_project_codename"`), not codes or enum values. Any concept you can name in English is a label GLiNER can detect.
- **`Rewrite.instructions` is a dead field today** — it exists on the model but the rewrite engine never reads it. Do not use it. Put rewriter guidance in `privacy_goal.protect` / `privacy_goal.preserve` instead.
- **`risk_tolerance` only applies to Rewrite mode**, not Replace.
- **`PrivacyGoal.protect` and `.preserve` must each be 10–1000 chars and at least 3 words.** Be specific (categories, named identifiers, structural facets); avoid generic phrasing like "preserve meaning".
- **Validator pool is the only model role with built-in load-spreading.** Set `entity_validator: [a, b, c]` in `models.yaml` if rate limits drop rows. Other roles (rewriter, evaluator, etc.) are single-alias.
- **Self-hosted GLiNER2:** When detection must stay local (PHI on-prem, air-gapped, latency), run the reference server from a **source checkout** with `python tools/serve_gliner.py`. The server is not installed by `pip install nemo-anonymizer`. Add a provider with `endpoint: http://localhost:8001/v1`, then route `entity_detector` through a `gliner-pii-detector` alias whose model is `fastino/gliner2-privacy-filter-PII-multi`, whose provider points to that endpoint (the bundled name is `local-gliner2`), and whose `skip_health_check` is `true`. Match any custom `--port` or `--host` in the provider endpoint. `model_configs` is a **complete** model pool, not an overlay. Copy `src/anonymizer/config/default_model_configs/models.yaml` and change only the provider name or endpoint as needed, keeping the LLM entries. See [`docs/concepts/self-hosting-gliner.md`](../../docs/concepts/self-hosting-gliner.md) or the [published self-hosting guide](https://nvidia-nemo.github.io/Anonymizer/dev/concepts/self-hosting-gliner/).
- **The evaluation judges use their own model roles** (`entity_coverage_judge`, `detection_validity_judge`, `replace_type_fidelity_judge`, `replace_relational_consistency_judge`, `replace_attribute_fidelity_judge`, `rewrite_judge`), configured in the `evaluate` section of `models.yaml`. They are **not** consumed by `preview()` / `run()`, so a config that anonymizes fine can still fail validation at `evaluate()` if those roles are unset. Defaults ship in `src/anonymizer/config/default_model_configs/evaluate.yaml` (`entity_coverage_judge` defaults to `nemotron-super`).
- **Verdict columns are null when the judge was unavailable** — `None` means "unscored", never a pass. `entity_coverage` is a `0–1` float (`1.0` = no missed candidate values or no PII found) or `None`; `missed_entities` lists unique candidate values the anonymizer failed to detect. Replace verdict columns (`type_fidelity_valid`, etc.) are `True` / `False` / `None`. Rewrite `detection_valid` is a `0–1` float fraction (or `None` if unscored). Inspect verdicts per record with `evaluated.display_record(i)`.
- **`EvaluateConfig.compute_privacy_inference` defaults to `None`: Rewrite includes saved inference by default; Replace skips it by default.** Explicit True/False overrides the mode default. Judge summaries/issues always appear; inference summaries/issues appear only when enabled. The resolved choice is saved as `privacy_inference_enabled` on results. Rewrite repair scoring still runs regardless of this report flag. The old `compute_privacy_leakage` parameter was removed (no alias); unknown config fields are rejected. `compute_detection_validity` remains opt-in and defaults False. Plain `anonymizer.evaluate(result)` runs entity coverage + the mode's quality judges. `compute_detection_validity=True` additionally scores detection validity (an internal-facing tag-precision metric). For Replace, `compute_privacy_inference=True` evaluates recovery of all original detected entities, including low-sensitivity ones, without latent discovery, a privacy goal, rewriting, or repair. It adds `leakage_mass` and `weighted_leakage_rate` to the result dataframe; sensitivities, QA, answers, per-entity contributions, and errors are available in `trace_dataframe`. Failed privacy evaluation leaves the score unavailable, not zero. Rewrite already computes leakage and does not repeat it for this option. Replace uses original text and optional dataset summary, without domain classification or domain supplements. The evaluation roles are `privacy_sensitivity_analyzer` and `privacy_qa_judge`, with optional `privacy_entity_classifier` (omitted means reuse the sensitivity analyzer). Replace shares Rewrite’s classification workflow: resolve known labels from the default map, classify the dataset union of unmapped labels in one upfront call, and supply the resulting fixed categories to sensitivity assessment. No classifier call runs for all-default labels. The sensitivity model returns only ID, sensitivity, and reason; code restores category and identity. These aliases are validated only when Replace privacy evaluation is enabled. `privacy_qa_batch_size=5` limits Replace privacy answering to five questions per call, with full replaced text in every batch and original IDs preserved. The default is `5`; explicit `None` keeps one call per record. If any batch fails, the entire record remains unscored. For Rewrite, set `Rewrite(privacy_qa_batch_size=5)` instead: privacy answering runs during anonymization and after each repair, including the combined graph. Each batch receives the full current rewritten text; answers are merged before scoring. The default is `5`; explicit `None` keeps one call per record.

- **Replace has a dedicated privacy-answering prompt.** It checks specific original
  values in the requested semantic role, does not recover values from placeholders
  alone, considers surviving contextual clues despite conflicting substitutes,
  and preserves geographic/equivalent-form inference with subject/attribute scope.
  Confidence is confidence in the selected answer; quotes must be verbatim.
  Rewrite's existing answering prompt is unchanged. Reports use saved answers;
  re-evaluate Replace output to apply the new prompt.

# Reference Docs

Use `result.display_evaluation_report()` or
`result.export_evaluation_report("evaluation_report.html")` for the combined
NeMo Anonymizer Evaluation Report. The strategy and unique failed-record count are shown at the top (saved pipeline
and evaluation failures are preserved and record IDs deduplicated). A Failed
Record Summary groups unique records by stage and exact saved reason, with
expandable record IDs and full reasons; group counts may overlap and duplicate
failure entries are omitted from display. Generic reasons are not embellished.
Run Warnings is collapsed when populated. Structured `warning_metadata` is saved
per run/evaluation phase, counting grounding attempts, map entries, skipped spans,
and unavailable evaluations separately from unique affected records. Details
include record IDs and value-free diagnostics. No events says None; missing
historical metadata says Warning information unavailable. Evaluation preserves
run warnings and refreshes its evaluation warnings without duplication. This is
pipeline diagnostics, not all provider/network/library logs; no console scraping.
Models Used appears before the summaries, with anonymization and evaluation tasks
in two columns. `model_metadata` stores safe snapshots of task, alias, model name,
and provider (no credentials/endpoints). Run/preview snapshots persist through
evaluation; repeated evaluation refreshes judge roles without duplication.
These are task assignments, not per-request usage: conditional tasks may skip.
Missing older metadata says Model information unavailable.
Labels Used follows Models Used: omitted `entity_labels` says Default label list;
explicit custom labels are listed in full. Excluded labels are shown separately.
This is configured detection scope, not a list of labels found in the output.
Data Summary follows Labels Used: saved `data_summary` is expandable and shown
in full with line breaks preserved; None/empty/whitespace-only values say None.
Batching Settings shows saved `privacy_qa_batch_size` and
`validation_max_entities_per_call` from `execution_settings`. The privacy value
comes from Rewrite's run or Replace's evaluation; None means one call per record.
Evaluation preserves the original detection-validation batch size. Rewrite
Settings also displays saved `strict_entity_protection` even when inference
is hidden; missing historical values are Unavailable.
The Privacy & Quality Judge Summary and Privacy Inference Summary sit side by side (stacked
on narrow screens or print), followed by problems-only issues for both. Judges
with no saved columns are omitted. Boolean checks show record pass counts;
Rewrite privacy/quality/style show categorical rating counts, with medium/low
ratings in issues. Rewrite judge issues use separate subsections for entity
coverage, privacy, quality, and style, plus detection validity when enabled.
Entity checks show only applicable entity columns; rubrics show Row, Record ID,
Rating, Reason. Clean subsections say None; missing judges say Not evaluated;
unavailable results remain explicit. Replace keeps its combined judge issue table, omitting Result and marking
unavailable evaluations in Reason with Evaluation unavailable.
Unavailable evaluations are separate from passes. Pooled
entity coverage uses candidate counts rather than average record scores.
Entity-level issues include Source (detector, augment, latent, or multiple saved
origins), matched by exact original value and label. Detector means GLiNER in the
standard pipeline. Unknown/tagged preserve missing or coarse older provenance;
Entity coverage and Relational consistency show N/A in Source. Record-level
issues have no single entity source.
These methods use saved traces only, make no model calls, and support both
result types. Exports return a Path and include original sensitive values.

Use `result.export_privacy_report("report.html")` to save the same report as
standalone UTF-8 HTML with embedded styles (returns a `Path`, overwrites existing
files, and requires an existing parent directory). Open in a browser to print to
PDF. The export includes original entity values and requires no model calls or IPython.
Use `result.display_privacy_report()` for a summary followed by **problems only**
(reported leaks and unavailable evaluations). Full reasons and evidence wrap without
truncation. Rewrite reports include saved risk tolerance and repair threshold
(leakage mass), max repair iterations allowed, and the maximum repair iterations
taken across records (excluding initial rewrite/evaluation); older results without these settings omit those rows.
`result.privacy_summary` returns coverage, record/entity recovery counts,
high-sensitivity leaks, leakage mass by sensitivity, and the pooled weighted rate.
The weighted rate is summed leakage mass / summed possible sensitivity weight,
excluding unavailable records and Rewrite QA exemptions from both sums.
`result.privacy_findings` returns the same problems table with record index/ID,
entity value/label, sensitivity, confidence/reason/evidence, contribution, and
`Can entity still be inferred?` (`yes` or `Unavailable`). Negative answers and
unevaluated entities are omitted. Indexes are zero-based. Complete saved details
remain in `trace_dataframe`. Both result types support these accessors without
model calls; they preserve the judge's findings rather than independently verifying them.

The agent should consult these as it goes — *do not* try to enumerate field reference inline:

- [`docs/concepts/choosing-a-strategy.md`](../../docs/concepts/choosing-a-strategy.md) or the [published strategy guide](https://nvidia-nemo.github.io/Anonymizer/dev/concepts/choosing-a-strategy/) for choosing a mode, replacement strategy, risk tolerance, privacy goal, and detection settings.
- [`docs/troubleshooting.md`](../../docs/troubleshooting.md) or the [published troubleshooting guide](https://nvidia-nemo.github.io/Anonymizer/dev/troubleshooting/) for dropped rows, leakage, low utility, and pipeline failures. Read the relevant section when a symptom appears.
- [`docs/concepts/detection.md`](../../docs/concepts/detection.md) or the [published detection guide](https://nvidia-nemo.github.io/Anonymizer/dev/concepts/detection/) for GLiNER threshold semantics, entity labels, augmentation, and validation.
- [`docs/concepts/evaluation.md`](../../docs/concepts/evaluation.md) or the [published evaluation guide](https://nvidia-nemo.github.io/Anonymizer/dev/concepts/evaluation/) for Replace and Rewrite evaluation, judge roles, result columns, and saved-result evaluation.
- [`docs/concepts/models.md`](../../docs/concepts/models.md) or the [published models guide](https://nvidia-nemo.github.io/Anonymizer/dev/concepts/models/) for model roles and validator pools.
- [`docs/concepts/self-hosting-gliner.md`](../../docs/concepts/self-hosting-gliner.md) or the [published self-hosting guide](https://nvidia-nemo.github.io/Anonymizer/dev/concepts/self-hosting-gliner/) for the local `entity_detector` server, OpenAI-compatible contract, and YAML configuration.

# Troubleshooting

This section covers environment-level issues. For quality and pipeline issues,
read `docs/troubleshooting.md` or the
[published troubleshooting guide](https://nvidia-nemo.github.io/Anonymizer/dev/troubleshooting/).

- **`anonymizer` not installed:** Tell the user `nemo-anonymizer` is not in this Python environment (requires Python ≥ 3.11). Ask if they want you to install it (`pip install nemo-anonymizer`) or do it themselves. Do not install without permission.
- **Model/provider setup:** Plain `Anonymizer()` ships with bundled `models.yaml` and `providers.yaml` (see `src/anonymizer/config/default_model_configs/`). For the default path, confirm `OPENROUTER_API_KEY` is set. Pass custom `model_configs` or `model_providers` only for non-default endpoints or model pools. A custom setup is two objects: `model_providers` (name, endpoint, API key) and `model_configs` (aliases that each name a provider). A custom `model_providers` replaces the bundled list, so keep `local-gliner2` in it as long as any model config, including the bundled detector entry, uses that provider. Reasoning models need a larger `inference_parameters.max_tokens` than non-reasoning ones because hidden reasoning spends the budget; the bundled configs use 8192-16384. Raise it when dropped rows' reason names `max_tokens`. Pair a large budget with `inference_parameters.timeout` (the bundled configs use 300 seconds; unset, requests time out after 60), and raise the timeout when dropped rows' reason says `timed out`. See `docs/concepts/models.md` or the [published models guide](https://nvidia-nemo.github.io/Anonymizer/dev/concepts/models/).
- **LLM calls failing at preview:** Check for a missing or invalid API key, a network problem, or a wrong endpoint URL. See `docs/troubleshooting.md` "Validation passed but `preview` errors at LLM call" or the [published troubleshooting guide](https://nvidia-nemo.github.io/Anonymizer/dev/troubleshooting/).
- **Local / on-prem GLiNER2:** Clone or download `tools/serve_gliner.py` from the Anonymizer repo, start the server, add a provider with `endpoint: http://localhost:8001/v1`, and point the `fastino/gliner2-privacy-filter-PII-multi` detector config at that provider (`local-gliner2` in the bundled defaults) with `skip_health_check: true`. Preflight errors about missing aliases usually mean `model_configs` lists only the detector. Include the full default pool. A wrong endpoint or stopped server raises an actionable configuration error before detection starts. See [`docs/concepts/self-hosting-gliner.md`](../../docs/concepts/self-hosting-gliner.md) or the [published self-hosting guide](https://nvidia-nemo.github.io/Anonymizer/dev/concepts/self-hosting-gliner/).

# Output Template

Write a Python script to the current directory. Name it after the dataset (for
example, `anonymize_clinical_notes.py` or `anonymize_support_logs.py`). Fill in
the TODO markers in this template and remove unused sections.

```python
"""Anonymize <dataset> using NeMo Anonymizer.

Generated by the anonymizer agent skill.

Usage:
    python <this_script>.py                 # preview on 5 rows (fast, cheap)
    python <this_script>.py --full          # run on the full dataset
    python <this_script>.py --evaluate      # preview 5 rows, then LLM-judge-score those rows
    python <this_script>.py --full --evaluate  # run full dataset, then score the full output
"""

from __future__ import annotations

import argparse
import sys

from anonymizer import (
    Anonymizer,
    AnonymizerConfig,
    AnonymizerInput,
    Detect,
    # Pick what you need:
    # Replace mode:
    Substitute, Redact, Annotate, Hash,
    # Rewrite mode:
    Rewrite, PrivacyGoal,
)


def build_config() -> tuple[AnonymizerInput, AnonymizerConfig]:
    """Single source of truth for what we anonymize and how."""
    data = AnonymizerInput(
        source="TODO: path to .csv / .parquet / .jsonl",
        text_column="TODO: name of the text column",
        data_summary="TODO: one-line description of the data (domain, genre, anything non-obvious)",
    )

    detect = Detect(
        # Every non-default label referenced by entity_label_examples must also be in this explicit label set.
        # entity_labels=["clinical_facility", "diagnosis_code"],
        # entity_label_examples={
        #     "clinical_facility": ["North Valley Oncology Center"],
        #     "diagnosis_code": ["C50.919"],
        # },
        # ignored_entity_values=["Example Corp", "Sample User"],
        gliner_threshold=0.3,  # default; lower (0.2) for recall, raise (0.5) for cost savings
    )

    # ---- Pick ONE of the two strategies below ----

    # Replace mode (Substitute | Redact | Annotate | Hash):
    # config = AnonymizerConfig(detect=detect, replace=Substitute(
    #     instructions="TODO: short hint about the domain (e.g. names should remain plausible "
    #                  "for the original cultural context)",
    # ))

    # Rewrite mode (free-text de-identification with inferable-identifier suppression):
    config = AnonymizerConfig(
        detect=detect,
        rewrite=Rewrite(
            privacy_goal=PrivacyGoal(
                protect="TODO: what must not appear in the output, even by inference",
                preserve="TODO: what must be kept so the rewritten text is still useful",
            ),
            risk_tolerance="low",          # minimal | low | moderate | high
            strict_entity_protection=False, # True = force every detected entity into a protective disposition
            max_repair_iterations=3,
        ),
    )
    return data, config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run on full dataset (default: preview 5 rows)")
    parser.add_argument("--num-records", type=int, default=5, help="Rows to preview (ignored with --full)")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="LLM-judge-score the output produced this run (preview rows, or full output with --full)",
    )
    args = parser.parse_args()

    anonymizer = Anonymizer()
    data, config = build_config()

    if args.full:
        result = anonymizer.run(config=config, data=data)
        out_path = "output.parquet"  # TODO: change path/format (.csv, .jsonl) as needed
        result.dataframe.to_parquet(out_path)
        print(f"Wrote {len(result.dataframe)} rows to {out_path}")
    else:
        result = anonymizer.preview(config=config, data=data, num_records=args.num_records)
        print(f"Previewed {len(result.dataframe)} rows.")

        # Save preview output so you can investigate without re-running.
        # trace_dataframe is a superset of dataframe — it has the user-facing
        # columns plus internal columns (validation decisions, sensitivity
        # dispositions, etc.) that explain why entities were kept, dropped,
        # or rewritten. Some internal columns do not round-trip through
        # parquet, so save the trace frame as a pickle.
        result.dataframe.to_parquet("preview.parquet")
        result.trace_dataframe.to_pickle("preview_trace.pkl")
        print("Saved: preview.parquet (pd.read_parquet), preview_trace.pkl (pd.read_pickle)")

    # Failure-first protocol: dropped rows are infra issues, not strategy issues.
    if result.failed_records:
        print(f"\n⚠️  {len(result.failed_records)} record(s) failed:")
        for fr in result.failed_records[:3]:
            print(f"   - record_id={fr.record_id} step={fr.step} reason={fr.reason}")
        print("\nFix dropped rows before tweaking strategy. See docs/troubleshooting.md or https://nvidia-nemo.github.io/Anonymizer/dev/troubleshooting/.")
        sys.exit(1)

    # Optional LLM-as-judge evaluation (Replace and Rewrite modes). Opt-in, separate
    # step — scores quality without changing the anonymized output.
    # Both modes: entity_coverage (judge-anchored recall) always runs.
    # Replace: Substitute adds type fidelity, relational consistency, attribute fidelity.
    # Rewrite: adds the holistic privacy/quality/style judge.
    # Detection validity is opt-in (EvaluateConfig(compute_detection_validity=True)).
    # Needs the `evaluate` model roles in models.yaml
    # (see src/anonymizer/config/default_model_configs/evaluate.yaml).
    if args.evaluate:
        result = anonymizer.evaluate(result)
        df = result.dataframe
        # entity_coverage is a per-record 0–1 float (1.0 = no missed candidate values or no PII found by judge); aggregate mean shown below.
        if "entity_coverage" in df.columns:
            scored = int(df["entity_coverage"].notna().sum())
            mean_cov = df["entity_coverage"].mean()
            print(f"entity_coverage: mean={mean_cov:.2f}  scored={scored}/{len(df)}")
        if config.replace is not None:
            for col in (
                "type_fidelity_valid",
                "relational_consistency_valid",
                "attribute_fidelity_valid",
                "detection_valid",  # present only with compute_detection_validity=True
            ):
                if col in df.columns:
                    passed = int(df[col].eq(True).sum())  # None = unscored, never a pass
                    scored = int(df[col].notna().sum())
                    print(f"{col}: {passed}/{scored} passed ({len(df) - scored} unscored)")
        else:
            # Rewrite: detection_valid is a 0–1 fraction (present only when opted in).
            if "detection_valid" in df.columns:
                scored = int(df["detection_valid"].notna().sum())
                mean_val = df["detection_valid"].mean()
                print(f"detection_valid: mean={mean_val:.2f}  scored={scored}/{len(df)}")
            if "judge_evaluation" in df.columns:
                scored = int(df["judge_evaluation"].notna().sum())
                print(f"judge_evaluation: {scored}/{len(df)} scored")
        # In a notebook, inspect per-record verdicts visually:
        #   result.display_record(0)

    # Rewrite-mode quality summary (skip for Replace mode).
    if config.rewrite is not None:
        df = result.dataframe
        print(f"\nleakage_mass:   mean={df['leakage_mass'].mean():.3f}  max={df['leakage_mass'].max():.3f}")
        print(f"utility_score:  mean={df['utility_score'].mean():.3f}  min={df['utility_score'].min():.3f}")
        print(f"flagged for review: {int(df['needs_human_review'].sum())} / {len(df)}")


if __name__ == "__main__":
    main()
```

The evaluation report includes saved **Execution Time** tables for anonymization
and evaluation. Detection task spans include GLiNER, LLM validation, and LLM
augmentation when available. Stages may overlap and are not additive. Repeated
`evaluate()` calls refresh evaluation timings and preserve run timings. Older
results without timing metadata show Unavailable; report display/export does not
rerun model calls.

Rewrite evaluation reports include the number of saved `leave_as_is`
assignments. The final **Entities Assigned leave_as_is** detail table is off by
default; enable it with `EvaluateConfig(show_leave_as_is=True)`. When enabled and
nonzero, it shows entity values, labels, sources, types, sensitivities, and saved
reasons in notebook and HTML reports. The summary count remains visible either way.
This is a report option; it adds no model calls and does not change dispositions.
It has no effect on Replace reports.
Counts are distinct value/label pairs per record, including latent entities;
repeated spans count once. These are assignments, not final-text retention checks.
