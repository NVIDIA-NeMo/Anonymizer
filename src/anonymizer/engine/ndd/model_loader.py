# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path
from typing import Any, TypeVar, cast

from data_designer.config.models import ModelConfig, ModelProvider, load_model_configs
from pydantic import BaseModel, ValidationError

from anonymizer.config.models import (
    DetectionModelSelection,
    EvaluateModelSelection,
    ModelSelection,
    ReplaceModelSelection,
    RewriteModelSelection,
)
from anonymizer.folds import value_key

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config" / "default_model_configs"

_ModelSelectionT = TypeVar("_ModelSelectionT", bound=BaseModel)


class WorkflowName(StrEnum):
    detection = auto()
    replace = auto()
    rewrite = auto()
    evaluate = auto()


@dataclass(frozen=True)
class ParsedModelConfigs:
    """Result of parsing a unified model configs YAML."""

    model_configs: list[ModelConfig]
    selected_models: ModelSelection


def parse_model_configs(raw: str | Path | None) -> ParsedModelConfigs:
    """Parse a unified YAML into a model pool and role selections.

    The YAML may contain an optional ``selected_models`` section alongside
    the standard ``model_configs`` list. Omitted roles fall back to the
    bundled YAML defaults.
    """
    if raw is None:
        default_yaml = _load_yaml_dict(DEFAULT_CONFIG_DIR / "models.yaml")
        return ParsedModelConfigs(
            model_configs=load_model_configs(default_yaml),  # ty: ignore[invalid-argument-type]
            selected_models=load_default_model_selection(),
        )

    if isinstance(raw, Path):
        parsed = _load_yaml_dict(raw)
    else:
        candidate = Path(raw.strip()).expanduser()
        if "\n" not in raw and candidate.suffix in (".yaml", ".yml"):
            parsed = _load_yaml_dict(candidate)
        else:
            parsed = _parse_yaml_string(raw)

    user_selections = parsed.pop("selected_models", None)
    _validate_raw_model_configs_have_provider(parsed)
    # Raised outside the handler so the error has no __context__ either: pydantic's error holds the entries' values.
    problem = ""
    try:
        model_configs = load_model_configs(parsed)  # ty: ignore[invalid-argument-type]
    except ValidationError as exc:
        problem = _describe_validation_error(exc, parsed)
    if problem:
        raise ValueError(f"Invalid model config: {problem}")
    return ParsedModelConfigs(
        model_configs=model_configs,
        selected_models=_merge_selections(user_selections),
    )


def load_default_model_selection(config_dir: Path | None = None) -> ModelSelection:
    """Load default ``ModelSelection`` from YAML workflow files.

    This is the single source of truth for default role-to-alias mappings.
    """
    resolved_dir = config_dir or DEFAULT_CONFIG_DIR
    return ModelSelection(
        detection=DetectionModelSelection.model_validate(
            load_workflow_selections(WorkflowName.detection, resolved_dir)
        ),
        replace=ReplaceModelSelection.model_validate(load_workflow_selections(WorkflowName.replace, resolved_dir)),
        rewrite=RewriteModelSelection.model_validate(load_workflow_selections(WorkflowName.rewrite, resolved_dir)),
        evaluate=EvaluateModelSelection.model_validate(load_workflow_selections(WorkflowName.evaluate, resolved_dir)),
    )


def load_default_model_providers(config_dir: Path | None = None) -> list[ModelProvider]:
    """Load bundled provider definitions from ``providers.yaml``."""
    resolved_dir = config_dir or DEFAULT_CONFIG_DIR
    config_dict = _load_yaml_dict(resolved_dir / "providers.yaml")
    raw_providers = config_dict.get("providers")
    if not isinstance(raw_providers, list):
        raise ValueError("Bundled providers YAML must contain a top-level 'providers' list.")
    return [ModelProvider.model_validate(provider) for provider in raw_providers]


def parse_model_providers(raw: list[ModelProvider] | str | Path | None) -> list[ModelProvider]:
    """Parse provider definitions using the public ``Anonymizer`` input shapes."""
    if raw is None:
        return load_default_model_providers()
    if isinstance(raw, list):
        if not raw:
            raise ValueError("model_providers must contain at least one provider.")
        return raw
    if isinstance(raw, str) and "\n" not in raw:
        candidate = Path(raw.strip()).expanduser()
        if candidate.suffix in (".yaml", ".yml"):
            if not candidate.is_file():
                raise FileNotFoundError(f"Providers config file not found: {candidate}")
            raw = candidate
    config_dict = _load_yaml_dict(raw) if isinstance(raw, Path) else _parse_yaml_string(raw, "model_providers")
    raw_providers = config_dict.get("providers")
    if not isinstance(raw_providers, list):
        raise ValueError("model_providers YAML must contain a top-level 'providers' list.")
    if not raw_providers:
        raise ValueError("model_providers must contain at least one provider.")
    # Raised outside the handler so the error has no __context__ either: pydantic's error holds the entries' values.
    problem = ""
    try:
        return [ModelProvider.model_validate(provider) for provider in raw_providers]
    except ValidationError as exc:
        problem = _describe_validation_error(exc, raw_providers)
    raise ValueError(f"Invalid model provider: {problem}")


def load_models_config(config_dir: Path | None = None) -> dict[str, Any]:
    """Load raw model definitions from models.yaml.

    Returns the unparsed YAML dict; callers pass this to DD's
    ``load_model_configs()`` for deserialization into ``ModelConfig`` objects.
    """
    resolved_dir = config_dir or DEFAULT_CONFIG_DIR
    return _load_yaml_dict(resolved_dir / "models.yaml")


def load_workflow_selections(
    workflow_name: WorkflowName,
    config_dir: Path | None = None,
) -> dict[str, str | list[str]]:
    """Load selected model aliases for a workflow.

    Scalar roles (e.g. ``entity_detector``) come back as strings and
    list-valued roles (e.g. ``entity_validator``, which accepts a pool) come
    back as ``list[str]``. Native types are preserved rather than stringified
    so downstream Pydantic selection models see the shape the YAML actually
    declared — stringifying a list would silently collapse the pool to a
    single garbled alias.
    """
    resolved_dir = config_dir or DEFAULT_CONFIG_DIR
    workflow_file = resolved_dir / f"{workflow_name.value}.yaml"
    workflow_config = _load_yaml_dict(workflow_file)
    selected_models = workflow_config.get("selected_models", {})
    if not isinstance(selected_models, dict):
        raise ValueError(f"{workflow_file} must define a top-level 'selected_models' mapping.")
    normalized: dict[str, str | list[str]] = {}
    for key, value in selected_models.items():
        if isinstance(value, list):
            normalized[str(key)] = [str(item) for item in value]
        else:
            normalized[str(key)] = str(value)
    return normalized


def load_workflow_config(workflow_name: WorkflowName, config_dir: Path | None = None) -> dict[str, Any]:
    """Load merged workflow config with model definitions and role selections.

    Returns a raw dict combining models.yaml and the workflow's role mappings.
    Downstream code passes this to DD's ``load_model_configs()`` for parsing.
    """
    models_config = load_models_config(config_dir=config_dir)
    selections = load_workflow_selections(workflow_name=workflow_name, config_dir=config_dir)
    _validate_alias_references(models_config, selections, workflow_name.value)
    merged = dict(models_config)
    merged["selected_models"] = selections
    return merged


def get_model_alias(workflow_name: WorkflowName, role: str, config_dir: Path | None = None) -> str:
    """Return the scalar model alias assigned to a workflow role.

    Raises ``TypeError`` if the role is list-valued in the YAML (e.g. a
    validator pool). Callers that need the full pool should read the
    populated selection model via ``load_default_model_selection()`` and
    ``resolve_model_aliases`` instead.
    """
    selected_models = load_workflow_selections(workflow_name=workflow_name, config_dir=config_dir)
    if role not in selected_models:
        available = ", ".join(sorted(selected_models.keys()))
        raise ValueError(f"Role '{role}' not found in workflow '{workflow_name.value}'. Available roles: {available}")
    value = selected_models[role]
    if isinstance(value, list):
        raise TypeError(
            f"Role '{role}' in workflow '{workflow_name.value}' is list-valued (a pool); "
            f"use resolve_model_aliases() on the populated selection model instead."
        )
    return value


def resolve_model_alias(
    role: str,
    selection_model: DetectionModelSelection | ReplaceModelSelection | RewriteModelSelection | EvaluateModelSelection,
) -> str:
    """Read a scalar model alias directly from the selection model.

    The selection model is already populated with defaults from YAML
    (via ``load_default_model_selection``) or user overrides.

    For list-valued roles (e.g. ``entity_validator``), use
    ``resolve_model_aliases`` instead.
    """
    value = getattr(selection_model, role)
    if isinstance(value, list):
        raise TypeError(f"Role {role!r} is list-valued; use resolve_model_aliases() to read it.")
    return value


def resolve_model_aliases(
    role: str,
    selection_model: DetectionModelSelection | ReplaceModelSelection | RewriteModelSelection | EvaluateModelSelection,
) -> list[str]:
    """Read model aliases from the selection model as a list.

    Returns the stored list for list-valued roles (e.g. ``entity_validator``)
    or a one-element list wrapping the scalar for scalar roles. Callers
    that need to iterate a possible model pool should prefer this helper.
    """
    value = getattr(selection_model, role)
    if isinstance(value, list):
        if all(isinstance(alias, str) for alias in value):
            return value
        raise TypeError(f"Role {role!r} contains a non-string model alias.")
    if isinstance(value, str):
        return [value]
    raise TypeError(f"Role {role!r} does not contain a model alias.")


def _merge_selection(section: _ModelSelectionT, overrides: dict[str, Any]) -> _ModelSelectionT:
    """Merge overrides into a typed model-selection section and revalidate it."""
    if not overrides:
        return section
    merged = {**section.model_dump(), **overrides}
    return type(section).model_validate(merged)


def _merge_selections(user_selections: dict[str, dict[str, str]] | None) -> ModelSelection:
    """Merge user-provided role selections onto YAML defaults.

    Re-validates via ``type(section).model_validate(merged)`` rather than
    ``model_copy(update=...)``. Pydantic v2's ``model_copy`` silently skips
    field validators, which would let invalid pool configs (empty list,
    duplicate aliases, whitespace-only entries) bypass
    ``DetectionModelSelection.normalize_entity_validator`` at parse time
    and surface as opaque runtime failures later.
    """
    defaults = load_default_model_selection()
    if not user_selections or not isinstance(user_selections, dict):
        return defaults

    detection_overrides = user_selections.get(WorkflowName.detection.value, {})
    replace_overrides = user_selections.get(WorkflowName.replace.value, {})
    rewrite_overrides = user_selections.get(WorkflowName.rewrite.value, {})
    if "disposition_analyzer" in rewrite_overrides and "entity_classifier" not in rewrite_overrides:
        rewrite_overrides = {
            **rewrite_overrides,
            "entity_classifier": rewrite_overrides["disposition_analyzer"],
        }
    evaluate_overrides = user_selections.get(WorkflowName.evaluate.value, {})

    return ModelSelection(
        detection=_merge_selection(defaults.detection, detection_overrides),
        replace=_merge_selection(defaults.replace, replace_overrides),
        rewrite=_merge_selection(defaults.rewrite, rewrite_overrides),
        evaluate=_merge_selection(defaults.evaluate, evaluate_overrides),
    )


def validate_model_configs_reference_providers(
    model_configs: list[ModelConfig],
    providers: list[ModelProvider],
) -> None:
    """Validate that every model config ``provider`` name exists in ``providers``."""
    known_providers = {provider.name for provider in providers}
    unknown_by_alias = {
        model_config.alias: model_config.provider
        for model_config in model_configs
        if model_config.provider is not None and model_config.provider not in known_providers
    }
    if unknown_by_alias:
        details = ", ".join(f"{alias}={provider!r}" for alias, provider in sorted(unknown_by_alias.items()))
        raise ValueError(
            f"Model config provider names not found in model_providers: {details}. "
            f"Known providers: {sorted(known_providers)}"
        )


def validate_model_alias_references(
    model_configs: list[ModelConfig],
    selected_models: ModelSelection,
    *,
    check_substitute: bool = False,
    check_rewrite: bool = False,
    check_evaluate: bool = False,
    check_rewrite_judge: bool = False,
    check_detection_validity_judge: bool = False,
) -> None:
    """Validate that active workflow model aliases exist in the model pool.

    ``check_evaluate`` validates the shared evaluation roles (``entity_coverage_judge``
    is always checked when on; the three ``replace_*_judge`` roles are additionally
    checked when ``check_substitute`` is also True). ``check_rewrite_judge`` validates
    ``evaluate.rewrite_judge`` and must be set independently when evaluating a rewrite
    result — it is separate from ``check_rewrite`` so that full rewrite pipeline roles
    are not required just to call ``evaluate()`` on an existing rewrite result.
    ``check_detection_validity_judge`` validates ``evaluate.detection_validity_judge``
    and must be set independently because detection validity is disabled by default
    (``EvaluateConfig.compute_detection_validity=False``).
    """
    known_aliases = {model_config.alias for model_config in model_configs}
    detection_roles = selected_models.detection.model_dump()

    roles_to_check: dict[str, str] = {}
    for role in ("entity_detector", "entity_validator", "entity_augmenter", "additional_entity_detectors"):
        _collect_role(roles_to_check, f"detection.{role}", detection_roles[role])
    if check_rewrite:
        _collect_role(roles_to_check, "detection.latent_detector", detection_roles["latent_detector"])
        for role, alias in selected_models.rewrite.model_dump().items():
            _collect_role(roles_to_check, f"rewrite.{role}", alias)
    if check_substitute:
        for role, alias in selected_models.replace.model_dump().items():
            _collect_role(roles_to_check, f"replace.{role}", alias)
    if check_evaluate:
        evaluate_roles = selected_models.evaluate.model_dump()
        _collect_role(roles_to_check, "evaluate.entity_coverage_judge", evaluate_roles["entity_coverage_judge"])
        if check_detection_validity_judge:
            _collect_role(
                roles_to_check, "evaluate.detection_validity_judge", evaluate_roles["detection_validity_judge"]
            )
        if check_rewrite_judge:
            _collect_role(roles_to_check, "evaluate.rewrite_judge", evaluate_roles["rewrite_judge"])
        if check_substitute:
            for role in (
                "replace_type_fidelity_judge",
                "replace_relational_consistency_judge",
                "replace_attribute_fidelity_judge",
            ):
                _collect_role(roles_to_check, f"evaluate.{role}", evaluate_roles[role])

    unknown = {path: alias for path, alias in roles_to_check.items() if alias not in known_aliases}
    if unknown:
        unknown_str = ", ".join(f"{path}={alias!r}" for path, alias in sorted(unknown.items()))
        raise ValueError(
            f"Selected model aliases not found in model pool: {unknown_str}. Known aliases: {sorted(known_aliases)}"
        )


def _collect_role(bucket: dict[str, str], path: str, value: object) -> None:
    """Flatten a role entry into ``bucket`` so list-valued roles produce one entry per alias."""
    if isinstance(value, list):
        for idx, alias in enumerate(value):
            bucket[f"{path}[{idx}]"] = str(alias)
    else:
        bucket[path] = str(value)


def _validate_alias_references(
    models_config: dict[str, Any],
    selections: dict[str, str | list[str]],
    workflow_name: str,
) -> None:
    """Validate that bundled workflow YAMLs reference aliases defined in models.yaml.

    Handles both scalar-valued roles and list-valued roles (e.g. a validator
    pool). A plain ``set(selections.values())`` would raise
    ``TypeError: unhashable type: 'list'`` once any role is list-valued.
    """
    known_aliases = {m["alias"] for m in models_config.get("model_configs", [])}
    referenced: set[str] = set()
    for value in selections.values():
        if isinstance(value, list):
            referenced.update(value)
        else:
            referenced.add(value)
    unknown = referenced - known_aliases
    if unknown:
        raise ValueError(
            f"Workflow '{workflow_name}' references unknown model aliases: {unknown}. Known aliases: {known_aliases}"
        )


def _provider_field_missing(entry: dict[str, Any]) -> bool:
    provider = entry.get("provider")
    if provider is None:
        return True
    if isinstance(provider, str):
        return not provider.strip()
    return False


def _validate_raw_model_configs_have_provider(parsed: dict[str, Any]) -> None:
    """Require an explicit ``provider`` on every user-supplied model config entry."""
    raw_configs = parsed.get("model_configs")
    if raw_configs is None:
        return
    if not isinstance(raw_configs, list):
        raise ValueError("model_configs must be a list.")
    missing: list[str] = []
    for idx, entry in enumerate(raw_configs):
        if not isinstance(entry, dict):
            raise ValueError(f"model_configs[{idx}] must be a mapping.")
        typed_entry = cast(dict[str, Any], entry)
        if _provider_field_missing(typed_entry):
            missing.append(str(typed_entry.get("alias", f"<index {idx}>")))
    if missing:
        aliases = ", ".join(repr(alias) for alias in missing)
        raise ValueError(
            f"Model config entries missing required field 'provider': {aliases}. "
            "Each entry in model_configs must specify provider= explicitly."
        )


# A string value at least this long also counts as quoted when a message holds any run of this many of its characters.
_FRAGMENT = 8


def _scalar_texts(given: object) -> set[str]:
    """Every scalar value in ``given`` as a message could print it, folded with ``value_key``: a string as written, a
    number in Python's spelling (a whole float also as an int), a bool as true or false. Mapping keys are names."""
    texts: set[str] = set()
    seen: set[int] = set()  # containers already walked: a YAML alias can make one contain itself
    stack = [given]
    while stack:
        item = stack.pop()
        if isinstance(item, (Mapping, list, tuple)):
            if id(item) in seen:
                continue
            seen.add(id(item))
        if isinstance(item, Mapping):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
        elif isinstance(item, bool):
            texts.add(value_key(str(item)))
        elif isinstance(item, float):
            texts.add(repr(item))
            if item.is_integer():
                texts.add(str(int(item)))
        elif isinstance(item, (int, str)):
            if text := value_key(str(item)):
                texts.add(text)
    return texts


def _quotes_any(message: str, texts: set[str]) -> bool:
    """Whether ``message`` holds one of ``texts`` as a whole token (not inside a word or a longer number), or any
    ``_FRAGMENT``-character run of one at least that long."""
    folded = value_key(message)
    for text in texts:
        if re.search(rf"(?<!\w)(?<!\d\.){re.escape(text)}(?!\w)(?!\.\d)", folded):
            return True
        if len(text) >= _FRAGMENT and any(text[i : i + _FRAGMENT] in folded for i in range(len(text) - _FRAGMENT + 1)):
            return True
    return False


def _describe_validation_error(exc: ValidationError, given: object) -> str:
    """Each error's field path and problem, never the input: an entry can hold an API key.

    pydantic's built-in messages are shown as they are. A validator's own message (``value_error``,
    ``assertion_error``) is shown only when it holds none of the scalar values in ``given``, matched as whole tokens
    after folding, or any 8-character run of a string at least 8 long; otherwise its error type is shown. ``given`` is every
    entry, not just the failing one, since DataDesigner does not say which entry failed. The rule fails closed on a
    coincidence (``temperature: 0.0`` hides a range message that prints ``0.0``), and it has a limit: a value printed
    in another spelling, such as ``1e-05`` as ``0.00001``, is not matched.
    """
    texts = _scalar_texts(given)
    parts = []
    for item in exc.errors(include_input=False, include_url=False, include_context=False):
        where = ".".join(str(part) for part in item["loc"]) or "value"
        problem = item["msg"]
        if item["type"] in ("value_error", "assertion_error"):
            own = problem.removeprefix("Value error, ").removeprefix("Assertion failed, ")
            problem = item["type"] if _quotes_any(own, texts) else own
        parts.append(f"{where}: {problem}")
    return "; ".join(parts)


def _safe_load_yaml(text: str, source: str) -> object:
    """``text`` read as YAML; an error names ``source``, the position and the error class only.

    yaml's message quotes the offending line or token (a tag or an alias), which may hold an API key, so none of it is
    printed, and the error is raised outside the handler so it has no ``__context__`` either. The position is where
    the problem starts (``context_mark``) when yaml gives one, else where it was found (``problem_mark``).
    """
    import yaml

    problem = ""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "context_mark", None) or getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        problem = f"{source} is not valid YAML{where}: {type(exc).__name__}"
    raise ValueError(problem)


def _parse_yaml_string(raw: str, source: str = "Model config") -> dict[str, Any]:
    parsed = _safe_load_yaml(raw, source)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected YAML mapping, got {type(parsed).__name__}")
    return parsed


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = _safe_load_yaml(path.read_text(encoding="utf-8"), f"Config file {path.name}")
    if data is None:
        raise ValueError(f"Configuration file is empty: {path}")
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}, got {type(data).__name__}")
    return data
