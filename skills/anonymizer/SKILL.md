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
- **For ordinary inputs, if `result.failed_records` is non-empty after preview, inspect each failure's `step` and `reason` before quality tuning.** Failed rows can indicate model/provider/infra issues (rate limits, auth, etc.) or invalid or incomplete substitution maps. Treat them as failed records, not successful anonymization. See `docs/troubleshooting.md` "Did the run actually complete cleanly?" or the [published troubleshooting guide](https://nvidia-nemo.github.io/Anonymizer/dev/troubleshooting/).
- **Ask the user which mode.** Briefly describe both: Replace detects entities and replaces each in place (faster, cheaper, keeps shape); Rewrite transforms the full text to also remove inferable identifiers (more expensive, may restructure). Use the data shape as a hint — free-text with implicit identifiers (clinical notes, biographies, depositions) leans Rewrite; structured records / log lines lean Replace — but the user picks.
- **For cross-record consistency** across eligible occurrences, use `Hash` (it needs a secret key: write `Hash(key=os.environ["ANONYMIZER_HASH_KEY"])` and never put the key itself in the script), or `Substitute(consistency="session")` when linking records across the output is acceptable. Default `Substitute` is consistent within a Record. A Record can contain multiple selected fields or rows.
- For Session substitution in Python, offer `fallback_pool` only with approved synthetic alternatives by label.
  A collision can still yield a placeholder, and the pool cannot supply a missing answer. Review released values
  even after restore because the Session can reuse placeholders.
- **In Replace mode, default to `Substitute`** if the user hasn't specified a strategy. It's the most general-purpose choice and matches the bulk of production usage.
- **`Substitute` can fail a record whose replacement map stays incomplete.** If the model omits an entity, Anonymizer retries the missing entities once; a record still incomplete is reported in `failed_records` with step `replace-map-generation`. Re-run those records; don't treat them as anonymized. A custom map workflow that overrides `generate_validated_maps()` is rejected with `InvalidConfigError` before detection.
- **`Annotate` is for inspection, not production.** Its output keeps the original entity text and is not privacy-safe. Use it during iteration to confirm detection is working, then switch.
- **Evaluation of ordinary Replace and Rewrite results is opt-in and runs as a separate step.** After `preview()` / `run()`, call `anonymizer.evaluate(result)` to score the output with LLM-as-judge. **Entity coverage always runs** in both modes — it reports detection recall over the judge's unique candidate values (`entity_coverage` + `missed_entities`). On top of that: Replace `Substitute` adds three quality judges (type fidelity, relational consistency, attribute fidelity); Rewrite adds the holistic privacy/quality/style judge. Detection validity is **opt-in** via `EvaluateConfig(compute_detection_validity=True)` (off by default). Evaluation is diagnostic — it scores quality, it does not change the anonymized output.
- **Set `data_summary` on inputs that support it**, even briefly. It is the single cheapest quality lever and it improves both detection and rewrite.
- **Use `TextRecordsInput` for independent texts in memory.** Give every `TextRecord` a unique caller ID; completed rows and `failed_records` retain it. Keep `AnonymizerInput` for CSV or Parquet sources.
- **Never claim privacy guarantees.** Anonymizer is best-effort. Outputs may need human review depending on `risk_tolerance`. Tell the user this when you finalize.

- For custom Python checks, use the public `anonymizer.graph` names and the built-in bound workflow.
  Attach a verifier with `sdk.stock(plan).verify(operation)`. Declare inputs and subjects with handles such
  as `(g.TEXT,)` and accept matching keyword arguments. Export only released Records.
  Custom runner interfaces can change in later releases. Use them only when the requested workflow needs
  an override, and check the installed version.

# Usage Tips and Common Pitfalls

- **`Detect.entity_labels=None` (the default) is permissive** — the augmenter LLM may invent labels not in `DEFAULT_ENTITY_LABELS`. Setting an explicit list switches to **strict mode** where *only* the listed labels are detected.
- **Label terminology:** A **default label** is present in `DEFAULT_ENTITY_LABELS`, while any label not present in this list is called a  **non-default label**. An **explicit label set** is supplied through `entity_labels` and may contain either kind.
- **`Detect.entity_label_examples` provides configured positive examples for detection.** For a default label, configured examples are appended to its built-in examples. Every non-default label referenced by `entity_label_examples` must also appear in the explicit `entity_labels` set. To keep every default while adding one, use `entity_labels=[*DEFAULT_ENTITY_LABELS, "clinical_facility"]`. Configured examples are soft detection guidance: they do not limit detection to the listed value formats, and they are not passed to substitution or evaluation. Keep configured examples concise and lists short to limit prompt growth, token cost, latency, and context-window pressure. Use synthetic values because configured examples are included in prompts, exported builders, provider requests, and explicitly enabled raw message traces.
- **`Detect.excluded_entity_labels`** removes specific label types from the active detection scope and final results. Use it when a label type is systematically noisy for your data or should never be anonymized (e.g. `Detect(excluded_entity_labels=["occupation", "gender"])`). Exclusions take precedence over labels and examples; configured examples for excluded labels are ignored with a warning. If exclusions empty the effective allowlist (`entity_labels` if set, otherwise `DEFAULT_ENTITY_LABELS` plus labels from enabled custom regex rules), `Detect` raises a `ValueError`.
- **GLiNER is zero-shot** — entity labels are natural-language concept names (e.g. `"clinical_facility"`, `"internal_project_codename"`), not codes or enum values. Any concept you can name in English is a label GLiNER can detect.
- **Built-in regex recognition is on by default** for `credit_debit_card`, `email`, `ipv4`, `ipv6`, `mac_address`, and `url` whenever those labels are in scope. Users normally omit `builtin_regexes=True`; use `builtin_regexes=False` to disable all built-ins. The single `regex_rules` list accepts `BuiltinRegex(label="email", enabled=False)` to configure one built-in and `RegexRule(...)` for custom patterns. Set `validate_matches_with_llm=False` to accept locally valid regex matches directly. Set `detect_additional_matches=False` to prevent GLiNER and augmentation from finding other spans for the label. Both settings default to `True`.
- **An entity for a label whose enabled rules set `detect_additional_matches=False` must match regex evidence at the exact label and character span.** Model reclassification and derived spans cannot create entities for that label without matching regex evidence.
- **Discover supported built-in regex labels with `from anonymizer import BUILTIN_REGEX_LABELS`.** This immutable tuple describes supported recognizers, not which labels are active in a config; detection scope and exclusions still apply.
- **`Detect.regex_limits`** accepts `RegexLimits` (importable from `anonymizer`) for built-in and custom rules. Defaults are `max_matches_per_rule=10_000` locally validated matches and a per-rule, per-record timeout of `max(0.05, len(text) / 1_000_000)` seconds, measured in Unicode code points. Configure `min_timeout_seconds` and `timeout_seconds_per_million_characters` to change that budget. Exhaustion fails the record rather than returning partial protection; review custom pattern/validator efficiency before raising limits. Settings are preserved in exported workflows.
- **`Rewrite.instructions` steers the rewrite and repair models only** (style, format, domain hints such as "keep clinical terminology"). The evaluator and judges never see it, and the privacy goal wins on conflict, so put what to protect or keep in `privacy_goal.protect` / `privacy_goal.preserve`, not in `instructions`.
- **`risk_tolerance` only applies to Rewrite mode**, not Replace.
- **`PrivacyGoal.protect` and `.preserve` must each be 10–1000 chars and at least 3 words.** Be specific (categories, named identifiers, structural facets); avoid generic phrasing like "preserve meaning".
- **Validator pool is the only model role with built-in load-spreading.** Set `entity_validator: [a, b, c]` in `models.yaml` if rate limits drop rows. Other roles (rewriter, evaluator, etc.) are single-alias.
- **Self-hosted GLiNER2:** Use `with native_runtime(device="auto") as session:` and `session.create_anonymizer()` for an explicitly scoped native runtime; run the client inside the context. `create_anonymizer(gliner=NativeGliner(device="auto"))` uses a process-global singleton. Precision is float32 and attention is standard by default; pass `dtype="bfloat16"` to either for higher batch throughput at slightly different scores, and `attention="disentangled_flash"` only for fixed-length batch workloads (in gliner2 2.1.0 its per-length preparation grows latency and GPU memory with the number of distinct input lengths). Use `create_anonymizer(gliner=GlinerEndpoint(url=..., model=..., api_key_env=...))` for an already-managed compatible endpoint. The endpoint path preserves unrelated model configs, providers, and selected roles; it does not start or stop the service. On a Linux/NVIDIA GPU host from a source checkout, compile and launch `tools/inference_service_profiles/gliner2-native.toml` (or a vLLM profile) with `tools/inference_service.py`, then read non-secret client values with its `connection` command. See [`docs/concepts/self-hosting-gliner.md`](../../docs/concepts/self-hosting-gliner.md) or the [published self-hosting guide](https://nvidia-nemo.github.io/Anonymizer/dev/concepts/self-hosting-gliner/).
- **The evaluation judges use their own model roles** (`entity_coverage_judge`, `detection_validity_judge`, `replace_type_fidelity_judge`, `replace_relational_consistency_judge`, `replace_attribute_fidelity_judge`, `rewrite_judge`), configured in the `evaluate` section of `models.yaml`. They are **not** consumed by `preview()` / `run()`, so a config that anonymizes fine can still fail validation at `evaluate()` if those roles are unset. Defaults ship in `src/anonymizer/config/default_model_configs/evaluate.yaml` (`entity_coverage_judge` defaults to `nemotron-super`).
- **Verdict columns are null when the judge was unavailable** — `None` means "unscored", never a pass. `entity_coverage` is a `0–1` float (`1.0` = no missed candidate values or no PII found) or `None`; `missed_entities` lists unique candidate values the anonymizer failed to detect. Replace verdict columns (`type_fidelity_valid`, etc.) are `True` / `False` / `None`. Rewrite `detection_valid` is a `0–1` float fraction (or `None` if unscored). Inspect verdicts per record with `evaluated.display_record(i)`.
- **`EvaluateConfig` has one knob today: `compute_detection_validity`** (default `False`). Plain `anonymizer.evaluate(result)` runs entity coverage + the mode's quality judges; pass `EvaluateConfig(compute_detection_validity=True)` only to additionally score detection validity (an internal-facing tag-precision metric).

# Selected fields and grouped release

Use this Python pattern when several fields must be protected together. Keep the ordinary output template
below for independent texts. Confirm which fields are in scope, which rows belong together, and whether
linking repeated values across Records is acceptable. Choose opaque unique row IDs. Unselected values
stay outside the transformation and can still contain identifiers.

```python
import anonymizer as a


def protect_tickets(sdk, rows, *, preview=True):
    data = a.bind(rows, fields=["subject", "body"], id_column="id")
    config = a.AnonymizerConfig(detect=a.Detect(), replace=a.Substitute())
    if preview:
        return sdk.preview(config=config, data=data, num_records=3)
    return sdk.run(config=config, data=data)


def export_tickets(result):
    return result.released


def inspect_tickets(sdk, rows):
    data = a.bind(rows, fields=["subject", "body"])
    return sdk.assess(data=data, detect=a.Detect(), check=lambda field: len(field.mentions))
```

- Adapt the fields, labels and strategy to the user's policy. Inspect `result.field(row_id, field_name)`
  for coverage, checks and reasons in a trusted environment. Review the preview before running with
  `preview=False`. Only export complete groups from `result.released`. A candidate or a successful
  sibling can still belong to a withheld group.
- Use `group_by` and `order_by` for ordered rows of one Record. For nested traces use `a.bind_traces`
  and review unselected structural values before sharing `result.traces`. For serialized tool arguments,
  declare trusted JSON paths with `TraceInput.structured` and check for sensitive object keys, which stay unchanged.
- Assessment can make detection calls. It returns findings without transforming text or releasing output.
  Read `field.coverage` with `field.assessment`. A zero count does not prove the input is safe.
- For a required check on the final text, use `sdk.stock(plan).verify(operation)` with a bound protection plan.
  Execute the returned workflow. Inspect `field.observation` and `field.occurrences` privately.
- For an exact retention rule in Rewrite, confirm that keeping the identifier is authorized. The Python
  `Rewrite(preserve=("email",), evaluator=...)` checks detected spans. The CLI's `--preserve` sets prose
  guidance. A missing detection can leave the rule with nothing to check.
- To check for names after titles or in case citations, see the optional Python
  [check for retained names](../../docs/concepts/rewrite.md#check-for-names-that-survive-rewrite)
  or the [published guide](https://nvidia-nemo.github.io/Anonymizer/dev/concepts/rewrite/#check-for-names-that-survive-rewrite).
  It also checks retained email components. It can miss identifiers and mask unrelated words or shared
  domains. Confirm that masking is authorized.
- For stock Rewrite, `Rewrite(targeted_repair=True)` asks the repair model for exact edits to the
  current draft. Check important facts against the source and review withheld groups before export.

To reuse detection for assessment and replacement, pass the observation from `sdk.observe(...)` as `observation=` with the same binding, detector and detection settings.
See [bound workflows](../../docs/concepts/bound-workflows.md) or the [published guide](https://nvidia-nemo.github.io/Anonymizer/dev/concepts/bound-workflows/) for examples of custom detection, proposals, assessment and repair.

# Reference Docs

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
- For a known deployment window and tokenizer, see the Python deployment sizing example in `docs/concepts/models.md`. Never infer token capacity from the model name or character ratios. The payload counter receives sensitive text and must run locally.
- **LLM calls failing at preview:** Check for a missing or invalid API key, a network problem, or a wrong endpoint URL. See `docs/troubleshooting.md` "Validation passed but `preview` errors at LLM call" or the [published troubleshooting guide](https://nvidia-nemo.github.io/Anonymizer/dev/troubleshooting/).
- **Local / on-prem GLiNER2:** For native development, install the notebook extra and use `native_runtime(device="auto")` as a context manager. For an existing service, pass its URL, served model, and credential environment-variable name through `GlinerEndpoint`. Do not call `stop_local_runtime()` for external endpoints; their launcher owns shutdown. A wrong endpoint or stopped service fails when detection sends its request. See [`docs/concepts/self-hosting-gliner.md`](../../docs/concepts/self-hosting-gliner.md) or the [published self-hosting guide](https://nvidia-nemo.github.io/Anonymizer/dev/concepts/self-hosting-gliner/).

# Output Template

Write a Python script to the current directory. Name it after the dataset (for
example, `anonymize_clinical_notes.py` or `anonymize_support_logs.py`). Fill in
the TODO markers in this template and remove unused sections. For native detection,
import `native_runtime`, move the pipeline work into its `with` block, and replace
`Anonymizer()` with `session.create_anonymizer()`. For an existing endpoint, import
`GlinerEndpoint` and `create_anonymizer` and construct the client as shown in the
self-hosting guide.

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
    Detect, LLMValidator,
    BuiltinRegex, RegexCandidate, RegexRule, RegexValidationResult,
    # Optional discovery: from anonymizer import BUILTIN_REGEX_LABELS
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
        gliner_threshold=0.3,  # default; lower (0.2) for recall, raise (0.5) for cost savings
        # Built-in regexes are enabled by default for supported labels in scope.
        # regex_rules=[RegexRule(label="ticket_id", pattern=r"TKT-\d+")],
        # validator=LLMValidator(max_entities_per_call=100),
    )

    # ---- Pick ONE of the two strategies below ----

    # Replace mode (Substitute | Redact | Annotate | Hash; a Redact template must render nonempty text):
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

    # Inspect failure reasons: infrastructure and substitution validation can both fail rows.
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
