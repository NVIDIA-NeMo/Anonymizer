# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import threading
from collections.abc import Callable

import pytest
from data_designer.config.models import ModelConfig, ModelProvider
from pydantic import ValidationError

from anonymizer.config.models import (
    DetectionModelSelection,
    ModelSelection,
    ReplaceModelSelection,
    RewriteModelSelection,
)
from anonymizer.engine.ndd.model_loader import (
    DEFAULT_CONFIG_DIR,
    WorkflowName,
    _describe_validation_error,
    _merge_selections,
    get_model_alias,
    load_default_model_providers,
    load_default_model_selection,
    load_models_config,
    load_workflow_config,
    load_workflow_selections,
    parse_model_configs,
    parse_model_providers,
    validate_model_alias_references,
    validate_model_configs_reference_providers,
)


def test_load_workflow_config_contains_selected_models() -> None:
    config = load_workflow_config(WorkflowName.detection)
    assert "model_configs" in config
    assert "selected_models" in config
    entity_detector = config["selected_models"]["entity_detector"]
    assert isinstance(entity_detector, str) and entity_detector


def test_load_workflow_config_accepts_list_valued_entity_validator(tmp_path) -> None:
    """A list-valued role in detection.yaml must not blow up the alias check.

    Regression test for ``set(selections.values())`` raising
    ``TypeError: unhashable type: 'list'`` once any role is list-valued.
    """
    (tmp_path / "models.yaml").write_text(
        "model_configs:\n"
        "  - alias: gliner\n"
        "    model: test/gliner\n"
        "  - alias: v1\n"
        "    model: test/v1\n"
        "  - alias: v2\n"
        "    model: test/v2\n"
        "  - alias: a\n"
        "    model: test/a\n"
    )
    (tmp_path / "detection.yaml").write_text(
        "selected_models:\n"
        "  entity_detector: gliner\n"
        "  entity_validator: [v1, v2]\n"
        "  entity_augmenter: a\n"
        "  latent_detector: gliner\n"
    )
    config = load_workflow_config(WorkflowName.detection, tmp_path)
    assert config["selected_models"]["entity_validator"] == ["v1", "v2"]


def test_load_workflow_config_raises_on_unknown_alias_in_validator_pool(tmp_path) -> None:
    """An unknown alias inside a list-valued pool should surface by name."""
    (tmp_path / "models.yaml").write_text(
        "model_configs:\n"
        "  - alias: gliner\n"
        "    model: test/gliner\n"
        "  - alias: v1\n"
        "    model: test/v1\n"
        "  - alias: a\n"
        "    model: test/a\n"
    )
    (tmp_path / "detection.yaml").write_text(
        "selected_models:\n"
        "  entity_detector: gliner\n"
        "  entity_validator: [v1, does-not-exist]\n"
        "  entity_augmenter: a\n"
        "  latent_detector: gliner\n"
    )
    with pytest.raises(ValueError, match="does-not-exist"):
        load_workflow_config(WorkflowName.detection, tmp_path)


def test_get_model_alias_reads_workflow_mapping() -> None:
    alias = get_model_alias(workflow_name=WorkflowName.detection, role="entity_validator")
    assert isinstance(alias, str) and alias


def test_load_workflow_selections_preserves_list_values(tmp_path) -> None:
    """A YAML pool under ``selected_models`` must round-trip as ``list[str]``.

    Stringifying would silently collapse the pool to a single garbled alias
    ("['v1', 'v2']"), and Pydantic's ``normalize_entity_validator`` would
    then treat that repr as one alias. Pinning the native-type preservation
    here keeps that trap closed.
    """
    config_dir = tmp_path
    (config_dir / "detection.yaml").write_text(
        "selected_models:\n"
        "  entity_detector: d\n"
        "  entity_validator:\n"
        "    - v1\n"
        "    - v2\n"
        "  entity_augmenter: a\n"
        "  latent_detector: l\n"
    )
    selections = load_workflow_selections(WorkflowName.detection, config_dir)
    assert selections["entity_validator"] == ["v1", "v2"]
    assert selections["entity_detector"] == "d"


def test_get_model_alias_rejects_list_valued_role(tmp_path) -> None:
    """Calling the scalar accessor on a pool-valued role raises ``TypeError``."""
    config_dir = tmp_path
    (config_dir / "detection.yaml").write_text(
        "selected_models:\n"
        "  entity_detector: d\n"
        "  entity_validator: [v1, v2]\n"
        "  entity_augmenter: a\n"
        "  latent_detector: l\n"
    )
    with pytest.raises(TypeError, match="list-valued"):
        get_model_alias(WorkflowName.detection, "entity_validator", config_dir)


WORKFLOW_YAMLS = [p.stem for p in DEFAULT_CONFIG_DIR.glob("*.yaml") if p.stem not in {"models", "providers"}]


@pytest.mark.parametrize("workflow_name", WORKFLOW_YAMLS)
def test_default_workflow_aliases_exist_in_models(workflow_name: str) -> None:
    """Every alias referenced in a workflow YAML must be defined in models.yaml."""
    models_config = load_models_config()
    known_aliases = {m["alias"] for m in models_config.get("model_configs", [])}
    selections = load_workflow_selections(WorkflowName(workflow_name))
    referenced: set[str] = set()
    for value in selections.values():
        if isinstance(value, list):
            referenced.update(value)
        else:
            referenced.add(value)
    unknown = referenced - known_aliases
    assert not unknown, f"Workflow '{workflow_name}' references unknown aliases: {unknown}. Known: {known_aliases}"


def test_load_default_model_selection_populates_all_workflows() -> None:
    selection = load_default_model_selection()
    # Detection
    assert selection.detection.entity_detector
    assert selection.detection.entity_validator  # list[str]
    assert isinstance(selection.detection.entity_validator, list)
    assert all(isinstance(alias, str) and alias for alias in selection.detection.entity_validator)
    assert selection.detection.entity_augmenter
    assert selection.detection.latent_detector
    # Replace
    assert selection.replace.replacement_generator
    # Rewrite — all 7 roles must be populated
    assert selection.rewrite.domain_classifier
    assert selection.rewrite.disposition_analyzer
    assert selection.rewrite.meaning_extractor
    assert selection.rewrite.qa_generator
    assert selection.rewrite.rewriter
    assert selection.rewrite.evaluator
    assert selection.rewrite.repairer
    # Evaluate — includes rewrite_judge
    assert selection.evaluate.rewrite_judge


def test_parse_model_configs_rejects_missing_provider() -> None:
    yaml_str = """
model_configs:
  - alias: custom-detector
    model: test/model
"""
    with pytest.raises(ValueError, match="missing required field 'provider'"):
        parse_model_configs(yaml_str)


def test_parse_model_configs_rejects_empty_provider_string() -> None:
    yaml_str = """
model_configs:
  - alias: custom-detector
    model: test/model
    provider: "   "
"""
    with pytest.raises(ValueError, match="missing required field 'provider'"):
        parse_model_configs(yaml_str)


def test_parse_model_configs_rejects_non_dict_model_config_entry() -> None:
    yaml_str = """
model_configs:
  - not-a-mapping
"""
    with pytest.raises(ValueError, match="model_configs\\[0\\] must be a mapping"):
        parse_model_configs(yaml_str)


def test_bundled_model_providers_cover_bundled_model_configs() -> None:
    """Every provider name in bundled models.yaml must exist in providers.yaml."""
    models_config = load_models_config()
    provider_names = {provider.name for provider in load_default_model_providers()}
    referenced = {entry["provider"] for entry in models_config.get("model_configs", []) if entry.get("provider")}
    unknown = referenced - provider_names
    assert not unknown, f"Bundled models.yaml references unknown providers: {unknown}"


def test_bundled_external_models_use_openrouter_without_changing_model_ids() -> None:
    """The hosted defaults use OpenRouter while preserving their model IDs."""
    providers = {provider.name: provider for provider in load_default_model_providers()}
    assert set(providers) == {"local-gliner2", "openrouter"}
    assert providers["openrouter"].endpoint == "https://openrouter.ai/api/v1"
    assert providers["openrouter"].api_key == "OPENROUTER_API_KEY"

    models = {entry["alias"]: entry for entry in load_models_config()["model_configs"]}
    expected_model_ids = {
        "gpt-oss-120b": "openai/gpt-oss-120b",
        "nemotron-30b-thinking": "nvidia/nemotron-3-nano-30b-a3b",
        "nemotron-super": "nvidia/nemotron-3-super-120b-a12b",
    }
    for alias, expected_model_id in expected_model_ids.items():
        assert models[alias]["model"] == expected_model_id
        assert models[alias]["provider"] == "openrouter"


def test_validate_model_configs_reference_providers_rejects_unknown_provider() -> None:
    configs = [ModelConfig(alias="detector", model="test/detector", provider="missing-provider")]
    providers = [ModelProvider(name="nvidia", endpoint="https://example.com/v1")]
    with pytest.raises(ValueError, match="missing-provider"):
        validate_model_configs_reference_providers(configs, providers)


def test_parse_model_configs_none_uses_defaults() -> None:
    result = parse_model_configs(None)
    assert len(result.model_configs) > 0
    assert all(model_config.provider is not None for model_config in result.model_configs)
    assert result.selected_models.detection.entity_detector == "gliner-pii-detector"


def test_parse_model_configs_yaml_string_extracts_selections() -> None:
    yaml_str = """
selected_models:
  detection:
    entity_detector: custom-detector
model_configs:
  - alias: custom-detector
    model: test/model
    provider: stub
  - alias: gpt-oss-120b
    model: test/gpt
    provider: stub
"""
    result = parse_model_configs(yaml_str)
    assert result.selected_models.detection.entity_detector == "custom-detector"
    assert result.selected_models.replace.replacement_generator == "gpt-oss-120b"
    assert len(result.model_configs) == 2


def test_parse_model_configs_yaml_without_selections_uses_defaults() -> None:
    yaml_str = """
model_configs:
  - alias: stub-model
    model: test/stub
    provider: stub
"""
    result = parse_model_configs(yaml_str)
    assert len(result.model_configs) == 1
    assert result.selected_models.detection.entity_detector == "gliner-pii-detector"


# parse_model_configs regression tests: user overrides in selected_models must
# rerun field validators. model_copy(update=...) in Pydantic v2 silently skips
# them, so the three DetectionModelSelection.normalize_entity_validator checks
# (non-empty, deduped, whitespace-stripped) would be bypassed on override
# unless _merge_selections re-validates.


@pytest.mark.parametrize("classifier", [None, "custom-classifier"])
def test_rewrite_model_selection_defaults_classifier_to_disposition(
    classifier: str | None, stub_rewrite_model_selection: RewriteModelSelection
) -> None:
    payload = stub_rewrite_model_selection.model_dump(exclude={"entity_classifier"})
    payload["disposition_analyzer"] = "custom-disposition"
    if classifier is not None:
        payload["entity_classifier"] = classifier
    selection = RewriteModelSelection.model_validate(payload)
    assert selection.entity_classifier == (classifier or "custom-disposition")


@pytest.mark.parametrize("classifier", [None, "custom-classifier"])
def test_parse_model_configs_rewrite_classifier_fallback(classifier: str | None) -> None:
    classifier_override = f"    entity_classifier: {classifier}\n" if classifier is not None else ""
    yaml_str = (
        "selected_models:\n"
        "  rewrite:\n"
        "    disposition_analyzer: custom-disposition\n"
        f"{classifier_override}"
        "model_configs:\n"
        "  - alias: custom-disposition\n"
        "    model: test/disposition\n"
        "    provider: nvidia\n"
    )
    result = parse_model_configs(yaml_str)
    assert result.selected_models.rewrite.entity_classifier == (classifier or "custom-disposition")


@pytest.mark.parametrize(
    "selections",
    [None, {}, {"detection": {"entity_detector": "custom-detector"}}, {"rewrite": {"rewriter": "custom-rewriter"}}],
)
def test_unrelated_model_overrides_preserve_default_classifier(
    selections: dict[str, dict[str, str]] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    defaults = load_default_model_selection()
    defaults.rewrite.entity_classifier = "default-classifier"
    defaults.rewrite.disposition_analyzer = "default-disposition"
    monkeypatch.setattr("anonymizer.engine.ndd.model_loader.load_default_model_selection", lambda: defaults)

    selection = _merge_selections(selections)

    assert selection.rewrite.entity_classifier == "default-classifier"
    assert selection.rewrite.disposition_analyzer == "default-disposition"


def test_parse_model_configs_rejects_empty_entity_validator_override() -> None:
    yaml_str = """
selected_models:
  detection:
    entity_validator: []
model_configs:
  - alias: gliner-pii-detector
    model: test/gliner
    provider: stub
"""
    with pytest.raises(ValueError, match="at least one model alias"):
        parse_model_configs(yaml_str)


def test_parse_model_configs_dedupes_duplicate_override_aliases_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    yaml_str = """
selected_models:
  detection:
    entity_validator: [v1, v2, v1, v3, v2]
model_configs:
  - alias: gliner-pii-detector
    model: test/gliner
    provider: stub
  - alias: v1
    model: test/v1
    provider: stub
  - alias: v2
    model: test/v2
    provider: stub
  - alias: v3
    model: test/v3
    provider: stub
"""
    with caplog.at_level("WARNING", logger="anonymizer.config.models"):
        result = parse_model_configs(yaml_str)
    assert result.selected_models.detection.entity_validator == ["v1", "v2", "v3"]
    assert any("duplicate aliases" in r.getMessage() for r in caplog.records)


def test_parse_model_configs_strips_whitespace_only_override_entries() -> None:
    yaml_str = """
selected_models:
  detection:
    entity_validator: ["  v1  ", "  ", "v2"]
model_configs:
  - alias: gliner-pii-detector
    model: test/gliner
    provider: stub
  - alias: v1
    model: test/v1
    provider: stub
  - alias: v2
    model: test/v2
    provider: stub
"""
    result = parse_model_configs(yaml_str)
    assert result.selected_models.detection.entity_validator == ["v1", "v2"]


def test_validate_model_alias_references_accepts_valid_detection_aliases(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    validate_model_alias_references(
        stub_known_model_configs,
        stub_slim_model_selection,
    )


def test_validate_model_alias_references_raises_on_unknown_detection_alias(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    selected_models = stub_slim_model_selection.model_copy(
        update={
            "detection": DetectionModelSelection(
                entity_detector="bad-detection-alias",
                entity_validator="known",
                entity_augmenter="known",
                latent_detector="known",
            )
        }
    )

    with pytest.raises(ValueError, match="bad-detection-alias"):
        validate_model_alias_references(
            stub_known_model_configs,
            selected_models,
        )


def test_validate_model_alias_references_skips_latent_detector_when_not_rewrite(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    selected_models = stub_slim_model_selection.model_copy(
        update={
            "detection": stub_slim_model_selection.detection.model_copy(update={"latent_detector": "bad-latent-alias"})
        }
    )

    validate_model_alias_references(
        stub_known_model_configs,
        selected_models,
    )


def test_validate_model_alias_references_raises_on_unknown_replace_alias_when_enabled(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    selected_models = stub_slim_model_selection.model_copy(
        update={
            "replace": ReplaceModelSelection(
                replacement_generator="bad-replace-alias",
            )
        }
    )

    with pytest.raises(ValueError, match="bad-replace-alias"):
        validate_model_alias_references(
            stub_known_model_configs,
            selected_models,
            check_substitute=True,
        )


def test_validate_model_alias_references_skips_replace_alias_when_not_enabled(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    selected_models = stub_slim_model_selection.model_copy(
        update={
            "replace": ReplaceModelSelection(
                replacement_generator="bad-replace-alias",
            )
        }
    )

    validate_model_alias_references(
        stub_known_model_configs,
        selected_models,
    )


def test_validate_model_alias_references_raises_on_unknown_rewrite_alias_when_enabled(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    selected_models = stub_slim_model_selection.model_copy(
        update={"rewrite": stub_slim_model_selection.rewrite.model_copy(update={"rewriter": "bad-rewrite-alias"})}
    )

    with pytest.raises(ValueError, match="bad-rewrite-alias"):
        validate_model_alias_references(
            stub_known_model_configs,
            selected_models,
            check_rewrite=True,
        )


def test_validate_model_alias_references_raises_on_unknown_latent_detector_when_rewrite_enabled(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    selected_models = stub_slim_model_selection.model_copy(
        update={
            "detection": stub_slim_model_selection.detection.model_copy(update={"latent_detector": "bad-latent-alias"})
        }
    )

    with pytest.raises(ValueError, match="bad-latent-alias"):
        validate_model_alias_references(
            stub_known_model_configs,
            selected_models,
            check_rewrite=True,
        )


def test_validate_model_alias_references_skips_rewrite_alias_when_not_enabled(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    selected_models = stub_slim_model_selection.model_copy(
        update={"rewrite": stub_slim_model_selection.rewrite.model_copy(update={"rewriter": "bad-rewrite-alias"})}
    )

    validate_model_alias_references(
        stub_known_model_configs,
        selected_models,
    )


def test_validate_model_alias_references_raises_on_unknown_rewrite_judge_when_check_rewrite_judge_enabled(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    selected_models = stub_slim_model_selection.model_copy(
        update={
            "evaluate": stub_slim_model_selection.evaluate.model_copy(
                update={"rewrite_judge": "bad-rewrite-judge-alias"}
            )
        }
    )

    with pytest.raises(ValueError, match="bad-rewrite-judge-alias"):
        validate_model_alias_references(
            stub_known_model_configs,
            selected_models,
            check_evaluate=True,
            check_rewrite_judge=True,
        )


def test_validate_model_alias_references_skips_rewrite_judge_without_check_rewrite_judge(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    selected_models = stub_slim_model_selection.model_copy(
        update={
            "evaluate": stub_slim_model_selection.evaluate.model_copy(
                update={"rewrite_judge": "bad-rewrite-judge-alias"}
            )
        }
    )

    # check_evaluate=True but check_rewrite_judge not set — rewrite_judge must be skipped
    validate_model_alias_references(
        stub_known_model_configs,
        selected_models,
        check_evaluate=True,
    )


def test_validate_model_alias_references_raises_on_unknown_detection_validity_judge_when_enabled(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    selected_models = stub_slim_model_selection.model_copy(
        update={
            "evaluate": stub_slim_model_selection.evaluate.model_copy(
                update={"detection_validity_judge": "bad-detection-validity-alias"}
            )
        }
    )

    with pytest.raises(ValueError, match="bad-detection-validity-alias"):
        validate_model_alias_references(
            stub_known_model_configs,
            selected_models,
            check_evaluate=True,
            check_detection_validity_judge=True,
        )


def test_validate_model_alias_references_skips_detection_validity_judge_when_not_enabled(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    selected_models = stub_slim_model_selection.model_copy(
        update={
            "evaluate": stub_slim_model_selection.evaluate.model_copy(
                update={"detection_validity_judge": "bad-detection-validity-alias"}
            )
        }
    )

    # check_evaluate=True but check_detection_validity_judge not set — alias must be skipped
    validate_model_alias_references(
        stub_known_model_configs,
        selected_models,
        check_evaluate=True,
    )


class TestEntityValidatorNormalization:
    """``DetectionModelSelection.entity_validator`` accepts scalar or list input.

    Scalars normalize to single-item lists so every downstream consumer
    sees ``list[str]``.
    """

    def test_scalar_normalizes_to_single_item_list(self) -> None:
        selection = DetectionModelSelection(
            entity_detector="d",
            entity_validator="v",
            entity_augmenter="a",
            latent_detector="l",
        )
        assert selection.entity_validator == ["v"]

    def test_list_preserved(self) -> None:
        selection = DetectionModelSelection(
            entity_detector="d",
            entity_validator=["v1", "v2", "v3"],
            entity_augmenter="a",
            latent_detector="l",
        )
        assert selection.entity_validator == ["v1", "v2", "v3"]

    def test_tuple_coerced_to_list(self) -> None:
        # Tuples are accepted for parity with Pydantic v2's default coercion
        # for ``list[str]`` fields; programmatic callers should not need to
        # care about the concrete sequence type. The normalizer must return
        # a real ``list`` so downstream ``isinstance(value, list)`` branches
        # (e.g. in ``resolve_model_alias``) behave consistently.
        selection = DetectionModelSelection(
            entity_detector="d",
            entity_validator=("v1", "v2"),  # type: ignore[arg-type]
            entity_augmenter="a",
            latent_detector="l",
        )
        assert selection.entity_validator == ["v1", "v2"]
        assert isinstance(selection.entity_validator, list)

    def test_empty_list_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least one model alias"):
            DetectionModelSelection(
                entity_detector="d",
                entity_validator=[],
                entity_augmenter="a",
                latent_detector="l",
            )

    def test_whitespace_only_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least one model alias"):
            DetectionModelSelection(
                entity_detector="d",
                entity_validator=["  ", ""],
                entity_augmenter="a",
                latent_detector="l",
            )

    def test_non_string_non_list_rejected(self) -> None:
        with pytest.raises((ValueError, TypeError)):
            DetectionModelSelection(
                entity_detector="d",
                entity_validator=42,
                entity_augmenter="a",
                latent_detector="l",
            )

    def test_duplicate_aliases_are_deduped_with_warning(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # A duplicate alias in the pool would burn a failover attempt on an
        # already-exhausted endpoint. The normalizer collapses duplicates to
        # the first occurrence (preserving order) and logs a warning so the
        # user can see their config wasn't applied exactly as written.
        with caplog.at_level("WARNING", logger="anonymizer.config.models"):
            selection = DetectionModelSelection(
                entity_detector="d",
                entity_validator=["v1", "v2", "v1", "v3", "v2"],
                entity_augmenter="a",
                latent_detector="l",
            )
        assert selection.entity_validator == ["v1", "v2", "v3"]
        # caplog may double-capture when pytest-caplog and the root logger
        # both propagate the record; dedupe on message content instead of
        # asserting a raw count.
        dedupe_messages = {
            r.getMessage() for r in caplog.records if r.levelname == "WARNING" and "duplicate aliases" in r.getMessage()
        }
        assert len(dedupe_messages) == 1

    def test_no_warning_when_all_aliases_unique(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level("WARNING", logger="anonymizer.config.models"):
            selection = DetectionModelSelection(
                entity_detector="d",
                entity_validator=["v1", "v2", "v3"],
                entity_augmenter="a",
                latent_detector="l",
            )
        assert selection.entity_validator == ["v1", "v2", "v3"]
        dedupe_warnings = [
            r for r in caplog.records if r.levelname == "WARNING" and "duplicate aliases" in r.getMessage()
        ]
        assert dedupe_warnings == []


class TestValidateAliasReferencesHandlesValidatorPool:
    """``validate_model_alias_references`` must expand list-valued roles to one check per alias."""

    def test_accepts_all_pool_aliases_present(
        self,
        stub_slim_model_selection: ModelSelection,
    ) -> None:
        """Pool of aliases all present in the model pool — passes."""
        configs = [
            ModelConfig(alias="v1", model="test/v1", provider="stub"),
            ModelConfig(alias="v2", model="test/v2", provider="stub"),
            ModelConfig(alias="known", model="some/model", provider="stub"),
        ]
        selected_models = stub_slim_model_selection.model_copy(
            update={
                "detection": stub_slim_model_selection.detection.model_copy(update={"entity_validator": ["v1", "v2"]})
            }
        )
        validate_model_alias_references(configs, selected_models)

    def test_raises_on_any_pool_alias_missing(
        self,
        stub_known_model_configs: list[ModelConfig],
        stub_slim_model_selection: ModelSelection,
    ) -> None:
        """If any alias in the validator pool is unknown, error names that alias by index."""
        selected_models = stub_slim_model_selection.model_copy(
            update={
                "detection": stub_slim_model_selection.detection.model_copy(
                    update={"entity_validator": ["known", "missing-one"]}
                )
            }
        )
        with pytest.raises(ValueError, match=r"entity_validator\[1\].*missing-one"):
            validate_model_alias_references(stub_known_model_configs, selected_models)


# --- validator messages in model-config errors ---------------------------------------------------------------------

_FAKE_KEY = "sk-test-not-a-real-key"
_ENTRY = "model_configs:\n  - alias: {alias}\n    model: m\n    provider: nvidia\n"
_RANGE = "inference_parameters: temperature defined in model config must be between 0.0 and 2.0"


@pytest.mark.parametrize(
    ("extra", "alias", "expected"),
    [
        pytest.param("    inference_parameters: {temperature: 3.0}\n", "a", _RANGE, id="temperature"),
        pytest.param(
            "    inference_parameters: {top_p: 1.5}\n",
            "a",
            "inference_parameters: top_p defined in model config must be between 0.0 and 1.0",
            id="top_p",
        ),
        pytest.param(
            "    inference_parameters: {max_tokens: -5}\n",
            "a",
            "inference_parameters.max_tokens: Input should be greater than or equal to 1",
            id="built-in-message",
        ),
        pytest.param(
            "    inference_parameters: {top_p: {distribution_type: uniform, params: {low: 0.9, high: 0.1}}}\n",
            "a",
            "inference_parameters.top_p.UniformDistribution.params: `low` must be less than `high`",
            id="uniform",
        ),
        pytest.param(
            f"    api_key: {_FAKE_KEY}\n    inference_parameters: {{temperature: 3.0}}\n",
            "a",
            f"{_RANGE}; api_key: Extra inputs are not permitted",
            id="api-key-in-entry",
        ),
        pytest.param("    inference_parameters: {temperature: 3.0}\n", _FAKE_KEY, _RANGE, id="api-key-as-alias"),
        # A value of the entry that appears in the message hides it: the cost of the rule, pinned.
        pytest.param(
            "    inference_parameters: {temperature: 0.0, top_p: 1.5}\n",
            "a",
            "inference_parameters: value_error",
            id="coincidence-value",
        ),
        pytest.param(
            "    inference_parameters: {temperature: 3.0}\n",
            "temperature",
            "inference_parameters: value_error",
            id="coincidence-alias",
        ),
        # 2 is not 2.0: a value matches only as a whole token.
        pytest.param(
            "    inference_parameters: {max_parallel_requests: 2, temperature: 3.0}\n", "a", _RANGE, id="near-miss"
        ),
    ],
)
def test_model_config_error_shows_validator_messages_without_values(extra: str, alias: str, expected: str) -> None:
    with pytest.raises(ValueError) as raised:
        parse_model_configs(_ENTRY.format(alias=alias) + extra)
    message = str(raised.value)
    assert expected in message
    assert _FAKE_KEY not in message
    assert raised.value.__cause__ is None and raised.value.__context__ is None


# No DataDesigner 1.0.0 validator prints a value. These rows stand for one that would: if an upgrade starts quoting a
# value, the rows above change.
@pytest.mark.parametrize("quoted", [_FAKE_KEY, _FAKE_KEY[:8]], ids=["whole-key", "first-8-characters"])
def test_validator_message_quoting_a_value_shows_the_error_type(quoted: str) -> None:
    given = {"model_configs": [{"alias": "a", "inference_parameters": {"extra_body": {"token": _FAKE_KEY}}}]}
    exc = ValidationError.from_exception_data(
        "ModelConfig",
        [
            {
                "type": "value_error",
                "loc": ("inference_parameters",),
                "input": None,
                "ctx": {"error": ValueError(f"bad token {quoted}")},
            }
        ],
    )
    assert _describe_validation_error(exc, given) == "inference_parameters: value_error"


def test_a_value_in_another_entry_also_hides_the_message() -> None:
    # DataDesigner does not say which entry failed, so every entry's values count: 2.0 in the second entry is in the
    # first entry's range message.
    raw = (
        _ENTRY.format(alias="a")
        + "    inference_parameters: {temperature: 3.0}\n"
        + "  - alias: b\n    model: m\n    provider: nvidia\n    inference_parameters: {temperature: 2.0}\n"
    )
    with pytest.raises(ValueError, match=r"^Invalid model config: inference_parameters: value_error$"):
        parse_model_configs(raw)


@pytest.mark.parametrize("loop", ["&loop [zqxLOOP, *loop]", "&loop {k: zqxLOOP, again: *loop}"])
@pytest.mark.parametrize(
    ("parse", "raw", "prefix"),
    [
        (parse_model_configs, _ENTRY.format(alias="a") + "    api_key: {loop}\n", "Invalid model config: "),
        (
            parse_model_providers,
            "providers:\n  - name: p\n    endpoint: http://x\n    api_key: {loop}\n",
            "Invalid model provider: ",
        ),
    ],
)
def test_a_value_that_contains_itself_ends_with_the_usual_error(
    parse: Callable[[str], object], raw: str, prefix: str, loop: str
) -> None:
    # A YAML alias can make a list or mapping contain itself; the walk over the given values must still end.
    outcome: list[BaseException] = []

    def run() -> None:
        try:
            parse(raw.format(loop=loop))
        except BaseException as exc:  # handed to the test thread
            outcome.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=10)
    assert not worker.is_alive(), "parsing did not end"
    assert len(outcome) == 1 and isinstance(outcome[0], ValueError)
    message = str(outcome[0])
    assert message.startswith(prefix)
    assert "zqxloop" not in message.lower()
