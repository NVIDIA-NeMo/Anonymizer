<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# 🕵️ NeMo Anonymizer

[![GitHub](https://img.shields.io/badge/github-repo-952fc6?logo=github)](https://github.com/NVIDIA-NeMo/Anonymizer) [![License](https://img.shields.io/badge/License-Apache_2.0-0074df.svg)](https://opensource.org/licenses/Apache-2.0) [![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/downloads/)

NeMo Anonymizer detects and protects PII through context-aware replacement and rewriting. It offers high-quality user-guided entity detection, followed by modification options that maintain context while inducing privacy. You can review what sensitive information was found, adjust your masking strategy, and generate anonymized text.

![NeMo Anonymizer query flow: detect entities, choose a replace or rewrite strategy, then evaluate the anonymized output.](assets/anonymizer_query_flow_clean.png){ loading=lazy }

Pick a strategy:
> Alice met with Bob and his daughter to review kindergarten application #A9349.

=== "Substitute"

    Maya met with Daniel and his daughter to review kindergarten application #B5821.

=== "Redact"

    [REDACTED_FIRST_NAME] met with [REDACTED_FIRST_NAME] and his daughter to review kindergarten application #[REDACTED_ID].

=== "Annotate"

    &lt;Alice, first_name&gt; met with &lt;Bob, first_name&gt; and his daughter to review kindergarten application #&lt;A9349, id&gt;.

=== "Hash"

    &lt;HASH_FIRST_NAME_3bc51062973c&gt; met with &lt;HASH_FIRST_NAME_cd9fb1e148cc&gt; and his daughter to review kindergarten application #&lt;HASH_ID_f2a5f83e2a4c&gt;.

=== "Rewrite"

    The family met with the admissions counselor to review their school application.

---

# Get Started

## Install

```bash
pip install nemo-anonymizer
```
## Setup

```bash
# Get an API key from OpenRouter
export OPENROUTER_API_KEY="your-openrouter-api-key"
```
By default, Anonymizer runs GLiNER2 detection locally and uses OpenRouter for LLM-based anonymization. You can also [bring your own models](concepts/models.md).

!!! warning "Review the default provider's data policies"

    OpenRouter's terms of service and privacy practices apply independently of the NeMo Framework
    library. Review those terms and the data policies of the models you select before sending
    sensitive data to the default endpoint.

!!! info "Record length"

    Records up to 2,000 tokens each work with the bundled model configs. Longer text will require adjustment of model providers and model configs.

## Anonymize

**Choose where working files go before processing real data.** The SDK and CLI can leave original values
in Parquet files under `.anonymizer-artifacts` in the working directory, even with telemetry off.
Use `artifact_path` in Python or `--artifact-path` on the CLI to select a directory with the same
access and retention controls as the input. Check who can read it and whether it is shared, synced
or backed up. Remove working files when you no longer need them. If you supply a DataDesigner
instance, configure storage on that instance.


=== "Python"

    ```python
    from anonymizer import Anonymizer, AnonymizerConfig, AnonymizerInput, Substitute

    input_data = AnonymizerInput(
        source="https://raw.githubusercontent.com/NVIDIA-NeMo/Anonymizer/refs/heads/main/docs/data/NVIDIA_synthetic_biographies.csv",
        text_column="biography",
        data_summary="Biographical profiles of individuals",
    )
    anonymizer = Anonymizer()
    config = AnonymizerConfig(replace=Substitute())

    anonymizer.validate_config(config)

    preview = anonymizer.preview(
        config=config,
        data=input_data,
        num_records=5,
    )
    preview.display_record()

    # Inspect the preview, adjust parameters if needed, then run full data.
    output = anonymizer.run(
        config=config,
        data=input_data,
    )
    ```

=== "CLI"

    ```bash
    # Preview a few rows first
    anonymizer preview substitute \
      --source "https://raw.githubusercontent.com/NVIDIA-NeMo/Anonymizer/refs/heads/main/docs/data/NVIDIA_synthetic_biographies.csv" \
      --text-column biography \
      --data-summary "Biographical profiles of individuals" \
      --num-records 5

    # Then run the full dataset
    anonymizer run substitute \
      --source "https://raw.githubusercontent.com/NVIDIA-NeMo/Anonymizer/refs/heads/main/docs/data/NVIDIA_synthetic_biographies.csv" \
      --text-column biography \
      --data-summary "Biographical profiles of individuals" \
      --output biographies_anonymized.csv
    ```

!!! note "`data_summary` improves detection"

    `data_summary` is optional but recommended for domain-specific data. It helps the LLM find more entities and reduce false drops.

### What the CLI writes

The output file of `anonymizer run` holds one column: the transformed text of each released record, in input
order. Ids, source text, detections, and withheld or failed records are left out. The command prints
`Records released: N. Withheld: N. Failed: N.` and exits 0 even when the output is partial, so read the counts.
Add `--working-file working.csv` to inspect ids, originals and withheld rows privately. Failed rows may be
absent from the working table. Use distinct files for the input, output and working table.

For `rows.csv`, the default output is `rows_anonymized.csv` for Redact, Hash and Substitute, or
`rows_rewritten.csv` for Rewrite. Annotate keeps original values and writes the private working table to
`rows_annotated.csv` by default. Keep explicit diagnostic paths separate from protected files across runs.
`anonymizer preview` prints the working table too. Both preview and run preserve leading zeros and literal
`NA` in the selected CSV text column. Empty text cells are missing.

In Python, `result.delivery()` returns the approved values with a fresh index. Edits to the private working
table (`result.dataframe`) or trace leave those values and their order unchanged. Rerun anonymization to
approve changed text. Older saved results without the approved values also require a rerun before delivery.

### Keep CLI settings in a file

`--config FILE` reads a YAML or JSON file in the same shape as `AnonymizerConfig`: `detect`, then `replace` or
`rewrite`, and `emit_telemetry`. An optional `input` section holds `source`, `text_column`, `id_column` and
`data_summary`. Flags you pass on the command line replace the file's values: nested settings merge field by field
(`--preserve` keeps the file's `protect`), while a list or mapping given by a flag (`--entity-labels`,
`--entity-label-examples`) replaces the file's whole value. A flag you leave out keeps the file's value. A relative
`input.source` is read from the working directory, not from the file's directory. Telemetry is off if either the file
or `--no-emit-telemetry` turns it off.

A replace file, for `anonymizer run substitute --config substitute.yaml`:

```yaml
input:
  source: biographies.csv
  text_column: biography
  data_summary: Biographical profiles of individuals
detect:
  gliner_threshold: 0.4
  entity_label_examples:
    first_name: ["Ada"]
replace:
  kind: substitute
  instructions: Keep names culturally consistent.
```

A rewrite file, for `anonymizer run rewrite --config rewrite.yaml --output rewritten.csv`:

```yaml
input:
  source: clinical_notes.csv
  text_column: note
rewrite:
  privacy_goal:
    protect: Patient names, dates of birth, and facility names
    preserve: Clinical findings and treatment course
  risk_tolerance: moderate
emit_telemetry: false
```

The file must match the subcommand: a `rewrite` file with `run redact`, or `replace.kind: annotate` with
`run hash`, is refused. `kind` may be left out. A file for `run hash` must not hold the key, which is read from
`ANONYMIZER_HASH_KEY` only. A dump of an SDK config (`config.model_dump(mode="json")` or
`config.model_dump_json()`) works as a file: the unused mode written as `null`, and a key written as `null` or
masked, are ignored. A key the settings do not have, such as a misspelt `glinr_threshold`, is refused. A bad
file prints one line naming the file and the field, and exits 2.

## Language And Regional Coverage

Anonymizer has been tested most extensively on English-language data. Multilingual quality has not yet been evaluated systematically across languages, domains, and models.

Although testing so far has been primarily in English, the supported entity set is not limited to U.S.-specific identifiers. Detection and anonymization can also apply to international formats such as non-U.S. phone numbers, addresses, legal references, and national or regional identification numbers, though coverage will vary by language, region, and model configuration.

If you are working with another language, we encourage you to experiment on a small sample first with `preview()`, validate detected entities and transformed output carefully, and adjust your [model providers and model configs](concepts/models.md) as needed.

## Inspect
View an interactive visualization with entity highlights.
```python
preview.display_record()
```
Access the main results -- original text, entities, and transformed text.
```python
preview.dataframe
```
Access the full pipeline trace with all internal columns.
```python
preview.trace_dataframe
```
---
## Telemetry and Privacy

NeMo Anonymizer shares anonymous run-level telemetry with NVIDIA for product improvement by default.
A protection call through `run()`, `preview()` or `execute()` can send one event, even with local
callbacks or a reused observation. Inspecting a workflow, observing detection alone and running
an assessment skip this protection event. The event contains the following technical metadata.

- **Run outcome** — final task status (`completed` / `error` / `canceled`) and wall-clock duration
- **Pipeline configuration** — transformation type (`annotate`, `redact`, `hash`, `substitute`, `rewrite`), whether `data_summary` / `privacy_goal` / `Substitute(instructions=...)` were customized, `max_repair_iterations`, `strict_entity_protection`
- **Models used per step** — model aliases for the detector, validator, augmenter, rewriter, etc. (whichever steps ran in this mode)
- **Model hosts** — coarse classification of the inference endpoints used (`nvidia-build`, `nvidia-internal`, `openrouter`, `local`, `other`)
- **Aggregate counts** — number of input records, success and failure counts, average tokens per record (estimated with `tiktoken cl100k_base`), and failure attribution by pipeline workflow
- **Deployment type** — `sdk` or `cli`

**No user data, record contents, prompts, model outputs, or device information are collected.** Aggregate usage data (such as which models are most popular) will be shared back with the community; it is not used to track any individual user behavior.

You may opt out of telemetry collection at any time. Opting out applies only to data collection by NeMo Anonymizer itself.

To disable telemetry in the SDK, set `emit_telemetry=False` on `AnonymizerConfig`:

```python
config = AnonymizerConfig(replace=Redact(), emit_telemetry=False)
```

To disable telemetry for one CLI invocation, pass `--no-emit-telemetry`:

```bash
uv run anonymizer run redact --source data.csv --text-column text --no-emit-telemetry
```

To disable telemetry for the current shell, set `NEMO_TELEMETRY_ENABLED=false` (other accepted disabling values: `0`, `no`) in your environment before running:

```bash
export NEMO_TELEMETRY_ENABLED=false
```

Set this variable before launching Python to opt out when running composed plans.
`RunConfig(otel_metrics_port=None)` disables the DataDesigner metrics listener separately.
Neither setting prevents configured model providers, callbacks or dependencies from accessing
the network. For a strictly offline run, use local resources and enforce network isolation.

**Use of third-party endpoints, including OpenRouter and NVIDIA Build:** Anonymizer can be configured to use various inference endpoints, including [OpenRouter](https://openrouter.ai), [build.nvidia.com](https://build.nvidia.com), or local model servers. If you choose to use a third-party endpoint, that endpoint's own terms of service and privacy practices apply independently of this library. Any opt-out you exercise within Anonymizer does not extend to data collection by your chosen endpoint.

---
## Next up

<div class="grid cards" markdown>

-   :material-text-search: [**Detect**](concepts/detection.md)

    Refine how to search for entities.

-   :material-find-replace: [**Replace**](concepts/replace.md)

    Customize how to replace entities -- substitute, redact, annotate, or hash.

-   :material-auto-fix: [**Rewrite**](concepts/rewrite.md)

    Generate a privacy-safe paraphrase of the entire text.

-   :material-book-open-variant: [**Tutorials**](tutorials/index.md)

    End-to-end notebooks for replace and rewrite.


</div>
