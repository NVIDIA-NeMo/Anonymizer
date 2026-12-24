<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Interactive workflow

For a question, answer the question first. For a script, work through the steps below with the user.
Use decisions already supplied. Ask only for missing choices, grouping related questions together.
Do not inspect the workspace or sample records just to answer a strategy question.

## 1. Establish the scope

- Ask what the output is for, what must be removed or preserved, who may see it and where
  it can be processed. Confirm the authorized source, approved model endpoints, review location
  and export destination. Prefer schema, aggregate lengths and a synthetic example over raw rows.
  Inspect the minimum authorized sample locally. Never paste source or diagnostics into chat.
- Identify the selected fields and format. CSV and Parquet support one text column on the
  file route. Use independent in-memory text records for separate documents, or bind selected
  fields with an opaque row ID. Ask which fields and rows must release together, in what order,
  and whether a failed group blocks the entire delivery.
- For traces ask for the schema, paths to process or drop, JSON-encoded strings, preserved
  keys and required links. Repeated masks can destroy distinct references. Do not assume that
  all unselected fields, key names or numeric IDs are safe.
- Confirm whether the same value can link separate Records, including across runs. Ask how to
  tell homonyms apart. Do not infer identity from spelling. Choose fresh history when linking
  is forbidden and avoid deterministic cross-record joins.

## 2. Agree on the policy

Explain Replace (edit identified spans while keeping structure) and Rewrite (also address
inferable information, with greater cost and possible changes to facts). Logs can favor Replace.
Clinical prose may need Rewrite. Let the user choose. See
[choosing a strategy](../../../docs/concepts/choosing-a-strategy.md) or the
[published guide](https://nvidia-nemo.github.io/Anonymizer/dev/concepts/choosing-a-strategy/).

- For Replace, offer Substitute for plausible alternatives, Redact for visible masks, and keyed
  Hash for approved deterministic joins. Keep the key in an environment variable. Verify eligible
  spans, normalized values, stable labels and matching key, digest length and format. Default tokens
  include the label. Use `format_template="{digest}"` only if cross-label linkage is authorized.
  Check for collisions and missed detections. A token alone cannot establish identity. Annotate
  exposes originals. It is suitable only for private inspection. Default Substitute works within
  a Record, which can contain several fields and ordered rows. For stable eligible assignments
  across batches, discuss Session linkage, snapshot custody and collision exceptions first.
- For Rewrite, get the user's protection goal, preservation goal and risk tolerance, even when
  asked to choose everything. Discuss retention requirements, review flags and repair cost.
  Use bound fields for groups. Trace inputs support only Redact and Substitute.
- Confirm domain labels, exclusions and examples. Explain scope limits and use synthetic examples
  even in prompts and configuration. Summarize the intended script, providers, review criteria
  and cost boundaries. Confirm any unresolved choices before writing it.

## 3. Check the environment and build

Run `python -c "import anonymizer; print(anonymizer.__version__)"` in the target environment.
If unavailable, follow the installation guidance in the skill. Check the installed API against
the selected example. A released package may differ from the source checkout.

Ask separately whether aggregate run telemetry (such as counts and timing) and its destination
are authorized. The SDK defaults to NVIDIA's `events.telemetry.data.nvidia.com`. Check for a
`NEMO_TELEMETRY_ENDPOINT` override privately. The file template sets `emit_telemetry=False`.
For restricted jobs set `NEMO_TELEMETRY_ENABLED=false` before starting Python, including previews.
This does not disable model calls or change provider policies.

A local-only regex policy with Redact needs no model credentials. Follow the offline examples
in the skill and disable telemetry before Python starts. For the default model-backed path,
confirm a compatible local GLiNER2 detector and check that `OPENROUTER_API_KEY` is present
without printing it. Moving only GLiNER does not move validation, augmentation, generation,
repair or judges. Confirm each active destination. See
[model configuration](../../../docs/concepts/models.md) or the
[published guide](https://nvidia-nemo.github.io/Anonymizer/dev/concepts/models/).

Write a single script named for the task, for example `anonymize_tickets.py`.
Choose the matching recipe from `SKILL.md`. Keep private inputs, working artifacts, logs and
snapshots in a restricted location outside source control. Keep raw message tracing off.
For repeated execution, separate preview history from production history.

## 4. Preview, diagnose and iterate

Run a small authorized preview first. For the file template, `python anonymize_tickets.py`
previews up to five rows. For bound data or traces, use `sdk.preview(..., num_records=...)`
on whole Records or traces. A custom stock verifier needs its own execution on a small complete
binding. A plain config preview does not include that verifier.

1. For tables, inspect `failed_records` first. Read each `step` and `reason` privately. Check provider,
   model, malformed output and incomplete map failures before changing strategy. Reconcile counts
   with the expected input. Consult [troubleshooting](../../../docs/troubleshooting.md) or the
   [published guide](https://nvidia-nemo.github.io/Anonymizer/dev/troubleshooting/).
2. Check `result.outcome(i).protected`, availability and qualification by output position. For
   Replace inspect `result.findings(i)` where supported. Check the original source cells privately
   for missing or blank text, even when a replacement appears nonempty. For Rewrite check missing text,
   `needs_human_review`, leakage, utility, partial leaks and lost facts. For optional
   `--evaluate`, budget separate judge calls and inspect per-row scores privately.
   Treat missing evidence as unresolved. A scored judge supplies a score, not clearance.
3. For groups, compare expected row IDs and fields to `result.released`. Inspect
   `result.field(row_id, name)`, coverage, observation failures, checks and withholding causes
   privately. For traces, inspect `result.withheld`, original positions, structure and references.
   Do not export candidates or copy withheld values out of diagnostics.
4. Have the user review in a private terminal or approved review system. Discuss only sanitized
   counts and issues. Adjust choices with the user and preview again after changes. Never relax
   the privacy goal or remove a required check just to get a result.

## 5. Run and export separately

Do not start the full job without explicit authorization. Discuss sample size, provider cost and
repair limits. `--full` processes the full file and reports a summary. It writes no result file.
For actual delivery the user can run the template once with
`--full --review --export reviewed.parquet` in a private terminal, optionally adding `--evaluate`.
Choose a trusted, owner-only POSIX directory (mode 0700) and a new filename. Check the
displayed destination and every row against policy before approval. Do not type approval for the user.
Each invocation creates a new result and requires fresh review. Keep the exact reviewed text in
memory through export. Never rerun to reproduce approval or save a full dataframe, preview or pickle.

For grouped or trace scripts, implement the equivalent review on the exact approved projection
of released groups or reconstructed traces. Verify that each output field, row ID and copied value
is authorized. Leave unresolved Records on hold. Report failures, held groups and release counts
separately and remind the user that undetected identifiers can survive.
