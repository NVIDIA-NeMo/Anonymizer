<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AGENTS.md

This file is for agents **developing** NeMo Anonymizer — the codebase you are working in.
If you are an agent helping a user **anonymize data**, use the [product documentation](https://nvidia-nemo.github.io/Anonymizer/) or the bundled agent skill at [`skills/anonymizer/`](skills/anonymizer/SKILL.md) instead.

**NeMo Anonymizer** detects and protects PII through context-aware entity replacement and LLM-powered rewriting. Users supply a text dataset and a strategy; Anonymizer detects entities and transforms the text.

## Agent compatibility

`AGENTS.md` is the canonical instruction file for coding agents working in this repository. Keep it tool-neutral:

- Use plain Markdown and repository-relative links.
- Do not rely on vendor-specific include syntax, slash commands, MCP names, or IDE-only behavior.
- Put tool-specific adapter instructions in thin wrapper files such as `CLAUDE.md`.

## Find the implementation

Start with the public call the user made. Reproduce it with synthetic inputs through
[`anonymizer`](src/anonymizer/__init__.py) or [`anonymizer.graph`](src/anonymizer/graph/__init__.py).
Keep application examples on these public imports. See [bound workflows](docs/concepts/bound-workflows.md)
and the [graph SDK](docs/concepts/graph-sdk.md).

| Area | Where to look |
| --- | --- |
| User options, validators, strategies, goals and local Rewrite callbacks | [config](src/anonymizer/config/) |
| File and in-memory records, preview, execution, evaluation and CLI | [Anonymizer](src/anonymizer/interface/anonymizer.py), [results](src/anonymizer/interface/results.py), [CLI](src/anonymizer/interface/cli/) |
| Selected fields and Records, source handles and plans | [binding](src/anonymizer/interface/binding.py), [admission](src/anonymizer/interface/plan_admission.py), [projection](src/anonymizer/interface/bound_run.py) |
| Detection evidence and selected trace leaves | [observation](src/anonymizer/interface/observation.py), [trace binding](src/anonymizer/interface/trace_records.py), [serialized JSON](src/anonymizer/interface/trace_json.py) |
| Stock plan extensions and graph execution | [stock workflow](src/anonymizer/graph/stock.py), [graph internals](src/anonymizer/engine/graph_core/) |
| Detection, replacement, Rewrite, judges, adapters and column constants | [engine](src/anonymizer/engine/), internal to the package |
| Public logging configuration and run telemetry | [logging](src/anonymizer/logging.py), [telemetry](src/anonymizer/telemetry.py) |

## Follow one execution

- **Task API.** `preview` and `run` take an `AnonymizerConfig` and a file, independent texts,
  bound fields or a trace binding. A bound preview selects whole Records. A trace preview selects
  whole traces. Processing counts can count individual fields or leaves.
- **Composition.** `data.detect(...)` builds a plan. `sdk.execute(...)` runs it. For bound protection,
  `sdk.stock(plan).verify(...)` adds required final checks and `.depend(...)` adds release prerequisites.
  `.inspect(observation=...)` validates compatibility and reports intended reuse alongside the
  declarations. Read evidence on the observation itself. Inspection does not execute the workflow.
  Use the returned workflow when executing. A plain config cannot carry those additions.
- **Shared route.** Follow `Anonymizer._submit` and [`execute_protection`](src/anonymizer/interface/execution.py).
  Stock runners execute detection inside the protection graph. A legacy runner overriding `run`
  receives the detected frame and needs placement by record ID. Its result can lack outcomes.
  Keep compatibility logic at that boundary. Do not duplicate policy in a wrapper, CLI or reader.
- **Graph authoring.** For custom workflows use `g.prepare(graph, workflow, ...)` before
  `g.protect(prepared, ...)`. Preparation admits declarations without running operations. Keep
  prepared plans separate from observations and live Sessions. Pass the same Session mode for
  execution. Keep [graph internals](src/anonymizer/engine/graph_core/) independent of domain
  workflows and provider clients.

### Detection and source identity

[Stock detection](src/anonymizer/engine/detection/detection_workflow.py) combines in-scope regex
and GLiNER results with augmentation. Augmentation proposes values from plain source text **before**
validation. Located occurrences and detector candidates can be judged together. Locally accepted
regex matches bypass model validation. `Detect.augmenter_values` defaults to `protect` with the LLM
validator and `validate` with a caller's `EntityValidator`. Check exclusions and exact evidence
for regex-only labels. Preserve accepted provenance through [reconciliation](src/anonymizer/engine/detection/candidates.py).
An exact repeat can receive protection even after a drop. A custom detector must cover its own repeats.

Use original field coordinates and half-open character spans. Preserve typed row IDs, distinct
source handles for equal text, overlapping read origins, and original trace positions. A Record
groups selected fields or ordered rows for consistency and release. It grants no additional
permission to send context. Serialized JSON spans refer to decoded strings. Keys and preserved
siblings can contain identifiers.

`sdk.observe` and executed detection plans produce process-local evidence. Reuse explicitly with
`observation=` on compatible assessment or replacement. Preserve source, detector identity, policy
and model checks. A fresh binding of rows needs fresh detection. Rewrite needs fresh detection too.
An assessment releases nothing. Distinguish blank, missing and incomplete reads from a complete
answer with no mentions. Complete coverage does not establish recall.

### Replace and Session state

[ReplacementRoute](src/anonymizer/engine/replace/route.py) declares replacement and verification
for inspection and execution. Redact, Hash and Annotate apply locally after detection. Annotate keeps
the original text. Substitute resolves [occurrences](src/anonymizer/engine/replace/occurrence_plan.py)
and eligible held assignments before requesting unresolved slots. Keep request aliases scoped to
their request. Verify actual edits and retain collision, identity and current-use checks on reuse.

Default Substitute consistency is per Record. `consistency="session"` without a supplied Session
creates fresh stable history for that call. Pass the same stable Session across calls to retain
assignments. A preview can mutate it. For bound Substitute, `require_bound=True` requires an
association for every detected mention. Names alone cannot prove identity. Keep local exceptions
distinct from durable assignments. Test release and Session changes together, including restore.
Bound and trace projections accept uses from released outputs. Direct `g.protect` can retain
decisions from available but withheld candidates. See the [Session contract](docs/concepts/graph-sdk/reference.md#session).

### Rewrite and evaluation

[Staged](src/anonymizer/engine/rewrite/rewrite_workflow.py) and
[combined](src/anonymizer/engine/rewrite/combined_rewrite_workflow.py) workflows handle explicit
and latent entities. Rows without either can pass through unchanged with default metrics.
Use `Rewrite.evaluation` for risk thresholds and repair limits. The engine also receives the
Rewrite config where local callbacks, targeted repair or bound execution need it.

Keep findings tied to the evaluated candidate and re-evaluate every repair within the existing
budget. Missing or contradictory privacy evidence cannot qualify a candidate. A withheld text can
still have metrics. Review flags can coexist with release. Separately, `sdk.evaluate(result)` adds
optional table judges, including coverage and `missed_entities`, and can update review flags.
Judges do not change the run's release decision.

## Verify release and privacy

- Test success and withholding through the public caller. Separate execution, qualification,
  availability, release and advisory findings. A successful operation can deny a check.
- For tables inspect `failed_records` and `outcome(i)` by output position. Use
  `resolved_text_column` after input column collisions. For bound results read `released`.
  Resolve `outcome.withheld_by` through `data.sources[datum]`. For traces check `withheld`
  and reconstructed `traces`. For low-level graphs use `protected`. Assembly reads available
  candidates and does not itself enforce release.
- Never use full dataframes, observations, diagnostic traces, candidates or Session snapshots as
  sanitized exports. Use synthetic fixtures and report only non-sensitive evidence. Review the
  exact released projection before export. Rerunning creates a different result.
- When changing public calls, defaults, output or failure handling, check the
  [skill](skills/anonymizer/SKILL.md), [interactive flow](skills/anonymizer/references/interactive.md),
  [examples](examples/graph_sdk/) and [tests](tests/skills/). Follow the
  [focused checks](DEVELOPMENT.md#public-workflows-and-the-bundled-skill).

## DataDesigner (NDD) adapter

`NddAdapter.run_workflow()` ([`adapter.py`](src/anonymizer/engine/ndd/adapter.py)) is the engine boundary for *executing* DataDesigner workflows. See its docstring for the contract (input/output shapes, `FailedRecord` semantics).

## Prompt Conventions

NDD prompts are inline triple-quoted strings in the workflow file that uses them; there is no separate registry. For DataFrame column references inside templates, use `_jinja()`; for dynamic prompt values, use `substitute_placeholders()`. See each function's docstring for details.

## Structural Invariants

Code conventions enforced in review (future-annotations import, absolute imports, type annotations, SPDX headers, column-name constants) live in [STYLEGUIDE.md](STYLEGUIDE.md).

One pipeline-specific fact worth knowing: `COL_TEXT` is the internal name for the input text column; it's renamed to the resolved user column in final output.

## What NOT To Do

- **Don't duplicate the `Rewrite` → `EvaluationCriteria` mapping** when production code starts from a `Rewrite`; route it through `Rewrite.evaluation`.
- **Don't execute DataDesigner workflows directly** — call `DataDesigner.create()` / `.preview()` only via `NddAdapter.run_workflow()`. Declaring column configs (`LLMStructuredColumnConfig`, etc.) is fine.
- **Use `COL_*` constants** from `engine/constants.py` for shared pipeline columns. Public callers use documented result names.
- **Don't add a domain to only one supplement map** — see `engine/rewrite/domain_classification.py` for the sync invariant
- **Don't hardcode `gliner_threshold`** — it belongs in `Detect` config (default 0.3)

## Development

During the MkDocs / Fern migration, update paired `docs/**/*.md` and `.mdx`
pages together, using each renderer's syntax. New prose pages need both formats
and navigation entries in `mkdocs.yml` and `docs/fern/versions/nightly.yml`.
Keep legacy sources until cutover. Notebook Python sources remain authoritative;
see [DEVELOPMENT.md](DEVELOPMENT.md#notebooks) for generation. Standalone
repository Markdown does not need an MDX counterpart. `mise run check:docs:pairs`
(part of `mise run check`) enforces the pairing. See the
[migration status](docs/fern/FERN_MIGRATION.md) for temporary requirements.

```bash
mise run setup         # install pinned tools, dev dependencies, and hooks
mise run setup all     # install pinned tools, every dependency group, and hooks
mise run test          # run all unit tests
mise run test:all      # run unit and opt-in end-to-end tests
mise run format        # format and safely fix Python files and notebooks
mise run check         # run all read-only static checks
mise run check ::: test # run static checks and unit tests before opening a PR
mise run docs:serve    # local MkDocs server at http://127.0.0.1:8000
mise run docs:fern:check  # Fern configuration, MDX, and internal links
mise run docs:fern:serve  # local Fern server
```

For contributor workflow and branch naming see [CONTRIBUTING.md](CONTRIBUTING.md). For local setup, tests, docs, and day-to-day development tasks see [DEVELOPMENT.md](DEVELOPMENT.md). For code style and naming conventions see [STYLEGUIDE.md](STYLEGUIDE.md).

Local vLLM and native GLiNER2 services are compiled and managed through [`tools/inference_service.py`](tools/inference_service.py), and [`tools/serve_gliner.py`](tools/serve_gliner.py) runs the native GLiNER2 server directly — see [`docs/concepts/inference-services.md`](docs/concepts/inference-services.md) and [`docs/concepts/self-hosting-gliner.md`](docs/concepts/self-hosting-gliner.md).
