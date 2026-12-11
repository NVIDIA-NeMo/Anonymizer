# Default Model Configs

This directory contains the default model configurations used by the Anonymizer when no custom `model_configs` are provided to `Anonymizer.__init__`.

## Files

- **`models.yaml`** — Defines the pool of available models (alias, provider, inference parameters). Each entry becomes a `ModelConfig` that NeMo Data Designer can route requests to.
- **`providers.yaml`** — Defines named API endpoints (provider name, endpoint, API key env var). Loaded automatically when `Anonymizer(model_providers=None)`.
- **`detection.yaml`** — Maps detection workflow roles (`entity_detector`, `entity_decider`, `entity_augmenter`, `latent_detector`) to model aliases from `models.yaml`.
- **`replace.yaml`** — Maps replacement workflow roles (e.g. `replacement_generator`) to model aliases from `models.yaml`.
- **`rewrite.yaml`** — Maps rewrite workflow roles (`domain_classifier`, `entity_classifier`, `disposition_analyzer`, `meaning_extractor`, `qa_generator`, `rewriter`, `evaluator`, `repairer`) to model aliases from `models.yaml`.

## Relationship to `config/models.py`

These YAML files are the single source of truth for default role-to-alias mappings. The pydantic classes in `config/models.py` (`DetectionModelSelection`, `ReplaceModelSelection`, etc.) define the schema (which roles exist and their types) without hardcoded model aliases. `RewriteModelSelection` defaults an omitted `entity_classifier` to its `disposition_analyzer` alias.

At startup, `load_default_model_selection()` reads these YAML files and constructs the default `ModelSelection`. Users override roles via the unified YAML passed to `Anonymizer(model_configs=...)`.

When a user omits `selected_models.rewrite.entity_classifier`, it follows the effective
`disposition_analyzer` selection, including a user override. An explicit `entity_classifier`
selection takes precedence. This role classifies custom explicit entity labels as direct or
quasi-identifiers and skips the LLM call for records containing only default labels.

The default `gliner-pii-detector` alias targets a compatible GLiNER2 server on loopback. Plain
`Anonymizer()` is only the client and does not start that service. Tutorial notebooks use
`anonymizer.notebooks.create_anonymizer()` to own an ephemeral local process; production callers
should configure a separately managed endpoint.

## Unified YAML Format

Users provide a single YAML with the model pool and optional role overrides:

```yaml
selected_models:          # optional — omitted roles use defaults
  detection:
    entity_detector: my-custom-detector
  replace:
    replacement_generator: my-fast-model

model_configs:
  - alias: my-custom-detector
    model: some/model
    provider: openrouter
  # ...
```

## Adding a New Workflow

1. Create `<workflow_name>.yaml` with a top-level `selected_models` mapping.
2. Each key should be a role name; each value should be an alias defined in `models.yaml`.
3. Add a corresponding entry to `WorkflowName` enum in `model_loader.py`.

Alias references are validated at runtime when `load_workflow_config()` is called. A future `Anonymizer.validate_config()` step will surface these errors earlier.
