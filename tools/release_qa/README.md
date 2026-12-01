<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Release QA

Two scripts for a live check of a build against your own models before a release: `run.py` runs each mode over a
record set and saves what a caller sees, and `compare.py` compares two such runs, for example the released wheel
and a release candidate. They are developer tools, not product entry points, and CI runs them only against a
scripted backend (`tests/tools/test_release_qa.py`).

Most of what a live run finds is not a difference between builds: a record that fails in every run, a leaked
value, or a `[SUBSTITUTE_*]` placeholder left in the output. `compare.py` therefore prints two things: the
differences between the builds, and the defects present in every run of one side, whether or not the other side
has them too.

## Set up two builds

Each build is its own virtual environment; the scripts do not create them. `run.py` uses only the public
`anonymizer` API, so the same script runs in both.

```bash
# Baseline: a released wheel.
uv venv release-env
uv pip install --python release-env nemo-anonymizer==<released-version> data-designer==<version>

# Candidate: a checkout of the branch.
uv sync --locked
```

Install the same `data-designer` version in both environments, within the range the candidate's
`pyproject.toml` declares. Otherwise a difference can come from the dependency rather than from Anonymizer.

## Models

The tool has no default models or endpoints. Pass your own model configs and providers files; they are given to
`Anonymizer(model_configs=..., model_providers=...)` as they are. See
`src/anonymizer/config/default_model_configs/README.md` for the format. For example:

```yaml
# providers.yaml
providers:
  - name: my-provider
    endpoint: https://<your-endpoint>/v1
    provider_type: openai
    api_key: MY_PROVIDER_API_KEY  # name of the environment variable that holds the key
```

```yaml
# models.yaml
model_configs:
  - alias: my-model
    model: <model-id>
    provider: my-provider
selected_models:
  detection:
    entity_validator: my-model
  # ... one entry per role you point at your own models
```

The roles each mode uses, and how a role you leave out is filled, are in that README.

Use the same two files for both builds. Hash reads its key from `ANONYMIZER_HASH_KEY`; set it, or leave `hash` out
of `--modes`. Builds before v1.0.0 ignore the key and use an unkeyed digest, so against such a build every Hash
output reads as changed, as the changelog describes.

## Run

The record set is JSONL with one `{"id": ..., "text": ...}` object per line.

```bash
release-env/bin/python tools/release_qa/run.py records.jsonl out/release \
  --model-configs models.yaml --model-providers providers.yaml
.venv/bin/python tools/release_qa/run.py records.jsonl out/candidate \
  --model-configs models.yaml --model-providers providers.yaml
python tools/release_qa/compare.py out/release out/candidate --json diff.json
```

- `--modes` takes a comma-separated subset of `redact,hash,annotate,substitute,rewrite`, each with its default
  config. All five run by default.
- `--repeats` is the number of runs per mode, 3 by default. Repeats are the only noise model; with one run per
  side, `compare.py` cannot call any difference a change.
- The output directory must not exist or must be empty, so `compare.py` never reads runs left from an earlier
  call.

The two builds can run at the same time. Each `run()` takes as long as it does in your application, so a full
check (five modes, three repeats, two builds) can take hours on a slow endpoint.

## What run.py writes

One `<out>/<mode>/run<n>/result.json` per run, plus the run's `artifacts/` directory. The file holds:

- the build: `anonymizer.__version__` and the module path, and the wall time;
- per row: the id, the output text, the entities as `[value, label, start, end]`, `needs_human_review`, and, on
  builds that have `result.outcome(row)`, the outcome's qualification, terminal and advisories. For Rewrite, the
  entities come from `trace_dataframe`, because the user frame has none;
- per row, the release decision `protected`: the outcome's `protected`, true when the run released the row's text.
  A build without it (v0.6.0 and older have no `result.outcome`) records `"unavailable"`, never `false`;
- the failed records as `[id, step]`.

When `run()` raises, the file keeps the exception type and stack frames. The message goes to stderr only, because
it can carry record text. The output text, entities and artifacts do hold record text: keep the output directory
wherever the records may be kept.

## What compare.py prints

**A record × mode table.** Each field of each record gets a verdict from every run on both sides:

| Verdict | Meaning |
|---|---|
| same | Every run on both sides gave the same value. |
| noise | A side varies across its own repeats, even when both sides gave the same set of values. |
| changed | Each side gave one value in all of its runs (two or more), and the two values differ. |
| unconfirmed | The sides do not agree, and one side has fewer than two runs: a single run, or none because that build did not run the mode. |
| text | Substitute or Rewrite output text differs in a way that would otherwise be "changed". |

The fields are the error type, the failed steps, a missing row, the entities, the leaked values, the placeholder
count, the output, `needs_human_review`, the outcome's qualification, terminal and advisories, and the release
decision `protected`. A cell shows the strongest verdict among its fields and the fields that have it. A row released
by one build and withheld by the other reads as a change of `protected` even when every other field matches. Against
a build that records `protected` as `"unavailable"`, a build that exposes it reads as changed in every row, as the
outcome fields do; read those fields as missing from the older build, not as a regression. Substitute and Rewrite output text is sampled by a
model, so it is never "changed"; the checks derived from it (leaked values, placeholder count) are compared instead.

**A per-mode table** of run counts and median wall time.

**The defects present in every run of a side.** An error, a failed step, a leaked value or a placeholder count that
holds, with one value, in every run of a side. A row appears even when both sides have the same defect, which the
diff table shows as "same".

**Each changed field with both values.** `--json FILE` also writes every differing field of every cell.

`compare.py` exits 1 when any cell is changed, and 0 otherwise.

## What it does not do

- A leak is a detected value that survives as a whole word in its own row's output. A value that detection
  missed is not a leak here; a detection change shows up as `entities` changed. Annotate has no leak check,
  because it keeps each value inside its tag by design.
- It does not compare column order, dtypes or trace columns, and it does not run `evaluate()`.
- A difference that comes out the same in every repeat by chance is reported as changed. Three repeats make that
  less likely than two, not impossible; read each changed field before calling it a regression.
- It does not create environments, start a detector or model server, or log requests.
