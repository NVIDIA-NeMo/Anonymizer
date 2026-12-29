# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from copy import deepcopy
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any
from urllib.parse import urlparse

import cyclopts
from pydantic import ConfigDict, Field, ValidationInfo, field_serializer, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from anonymizer.config.base import FrozenConfig, HiddenInputModel
from anonymizer.config.entity_labels import (
    in_label_scope,
    label_keys,
    merge_entity_label_examples,
    normalize_entity_label,
    normalize_entity_label_examples,
    reject_reserved_entity_label,
)
from anonymizer.config.options import AugmenterValues, DetectionOptions
from anonymizer.config.regex import BuiltinRegex, RegexLimits, RegexRule
from anonymizer.config.replace_strategies import HASH_KEY_REQUIRED_MESSAGE, Hash, ReplaceMethod
from anonymizer.config.rewrite import (
    EvaluationCriteria,
    PrivacyGoal,
    RiskTolerance,
)
from anonymizer.config.rewrite_review import (
    RewriteEvaluator,
    RewriteRepair,
    check_callback,
    check_source_names,
    mask_source_names,
)
from anonymizer.config.validator import (
    REMOVED_DETECT_FIELDS,
    EntityValidator,
    LLMValidator,
    Validator,
    removed_detect_fields_message,
)
from anonymizer.engine.constants import DEFAULT_ENTITY_LABELS

logger = logging.getLogger(__name__)


def resolve_effective_detection_labels(
    entity_labels: list[str] | None,
    *,
    regex_rules: list[BuiltinRegex | RegexRule] | None = None,
    excluded_entity_labels: list[str] | set[str] | None = None,
) -> list[str]:
    """Resolve the labels used by detection after custom rules and exclusions.

    An explicit ``entity_labels`` list is authoritative. When it is ``None``,
    detection starts with ``DEFAULT_ENTITY_LABELS`` and appends labels from
    enabled custom ``RegexRule`` entries. Only enabled custom rules extend the
    effective label set: disabled custom rules are inert, and ``BuiltinRegex``
    settings configure existing built-ins without adding labels. Exclusions
    are applied last using normalized label comparisons.

    This helper intentionally returns only the resolved labels. Callers must
    retain the original ``entity_labels is None`` state because it separately
    controls permissive versus strict augmentation.
    """
    labels = list(DEFAULT_ENTITY_LABELS) if entity_labels is None else list(entity_labels)
    if entity_labels is None:
        known = {normalize_entity_label(label) for label in labels}
        for rule in regex_rules or []:
            if not isinstance(rule, RegexRule) or not rule.enabled:
                continue
            normalized = normalize_entity_label(rule.label)
            if normalized not in known:
                labels.append(rule.label)
                known.add(normalized)

    excluded = label_keys(excluded_entity_labels)
    return [label for label in labels if in_label_scope(label, excluded=excluded)]


def is_remote_input_source(value: str) -> bool:
    """Return True when the input source is an HTTP(S) URL."""
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"}


def has_unsupported_url_scheme(value: str) -> bool:
    """Return True when the input looks like a URL but uses an unsupported scheme."""
    parsed = urlparse(value)
    return "://" in value and bool(parsed.scheme) and parsed.scheme not in {"http", "https"}


def infer_input_source_suffix(value: str) -> str:
    """Infer the lowercase file suffix from a local path or remote URL path."""
    if is_remote_input_source(value):
        return Path(urlparse(value).path).suffix.lower()
    return Path(value).suffix.lower()


class AnonymizerInput(HiddenInputModel):
    """Input source definition for the anonymizer pipeline.

    Format is inferred from the file extension of a local path or HTTP(S) URL.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    source: str = Field(description="Local path or HTTP(S) URL for a .csv or .parquet input file.")
    text_column: str = Field(default="text", min_length=1, description="Column containing the text to anonymize.")
    id_column: str | None = Field(
        default=None,
        description="Optional column whose values, compared as text, are the record ids; they must be present and unique.",
    )
    data_summary: str | None = Field(
        default=None, description="Short description of the data. Improves LLM detection accuracy."
    )

    @field_validator("source")
    @classmethod
    def validate_source_path(cls, value: str) -> str:
        if is_remote_input_source(value):
            return value
        if has_unsupported_url_scheme(value):
            scheme = urlparse(value).scheme
            raise ValueError(f"Unsupported input URL scheme: {scheme!r}. Use http:// or https:// URLs.")
        source = Path(value)
        # A relative path is read from the working directory; the error names where it looked.
        where = "" if source.is_absolute() else f" (resolved from the working directory: {source.absolute()})"
        if not source.exists():
            raise ValueError(f"Input path does not exist: {source}{where}")
        if not source.is_file():
            raise ValueError(f"Input path is not a file: {source}{where}")
        return value


class TextRecord(HiddenInputModel):
    """One in-memory text record to anonymize. Keys other than `id` and `text` are ignored."""

    model_config = ConfigDict(extra="ignore", hide_input_in_errors=True)

    id: str = Field(min_length=1, description="Caller-defined record identifier.")
    text: str = Field(description="Text to anonymize.")


class TextRecordsInput(HiddenInputModel):
    """Ordered in-memory text records and their dataset context."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    records: list[TextRecord] = Field(min_length=1, description="Text records to anonymize in order.")
    data_summary: str | None = Field(
        default=None, description="Short description of the data. Improves LLM detection accuracy."
    )

    @model_validator(mode="after")
    def validate_record_ids(self) -> TextRecordsInput:
        record_ids = [record.id for record in self.records]
        if len(record_ids) != len(set(record_ids)):
            raise ValueError("In-memory record IDs must be unique.")
        return self


class DetectionScope(FrozenConfig):
    """The detection scope a run used. Finding no entities describes the result under this scope only."""

    effective_labels: tuple[str, ...] = Field(description="Labels detection looked for, after exclusions.")
    allowed_labels: tuple[str, ...] | None = Field(
        description=(
            "Labels final entities are restricted to (effective_labels when entity_labels is set). "
            "None when entity_labels is unset: final entities may then carry labels outside effective_labels."
        )
    )
    excluded_labels: tuple[str, ...] = Field(description="Configured exclusions (normalized).")
    gliner_threshold: float = Field(description="GLiNER detection confidence threshold.")
    augmenter_values: AugmenterValues = Field(
        default=AugmenterValues.PROTECT, description="What a validator drop did to augmenter values."
    )

    @classmethod
    def of(cls, options: DetectionOptions) -> DetectionScope:
        """The scope of a call that detected with `options`."""
        labels = tuple(sorted(options.ordered_labels))
        return cls(
            effective_labels=labels,
            allowed_labels=labels if options.strict_labels else None,
            excluded_labels=options.excluded_labels,
            gliner_threshold=options.gliner_threshold,
            augmenter_values=options.augmenter_values,
        )


def _decode_json(text: str, field: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field} given as text must be JSON: {exc}") from exc


DEFAULT_DETECTOR_VIEW_CHARS = 8000
MIN_DETECTOR_VIEW_CHARS = 1000


def resolve_augmenter_values(detect: Detect) -> AugmenterValues:
    """Honor an explicit policy. By default, let a caller's validator decide every augmenter value."""
    if detect.augmenter_values is not None:
        return detect.augmenter_values
    return AugmenterValues.VALIDATE if isinstance(detect.validator, EntityValidator) else AugmenterValues.PROTECT


class Detect(FrozenConfig):
    """Configuration for the entity detection stage."""

    entity_labels: list[str] | None = Field(
        default=None,
        description=(
            "Labels to detect. None uses the built-in default detection label set. "
            "To inspect the default set, use `from anonymizer import DEFAULT_ENTITY_LABELS`."
        ),
    )
    entity_label_examples: Annotated[dict[str, list[str]], cyclopts.Parameter(accepts_keys=False, n_tokens=1)] = Field(
        default_factory=dict,
        repr=False,
        description=(
            "Configured positive detection examples organized by entity label. For default labels, these "
            "values are appended to the built-in examples. Non-default labels must also be declared "
            "in an explicit entity_labels set; examples never activate labels implicitly. "
            'Also accepts the mapping as JSON text: \'{"first_name": ["Alice", "Bob"]}\'.'
        ),
    )
    excluded_entity_labels: list[str] | None = Field(
        default=None,
        description=(
            "Entity labels to never detect, even if present in entity_labels or the default set. "
            "Excluded labels are removed before GLiNER and LLM prompts run, and are also filtered "
            "from the final entity output as a safety net. If this entirely overlaps the effective "
            "allowlist (entity_labels if set, otherwise the default label set plus labels from enabled "
            "custom regex rules), leaving an empty effective detection set, Detect raises a ValueError "
            "at config time."
        ),
    )
    gliner_threshold: float = Field(
        default=0.3, ge=0.0, le=1.0, description="GLiNER detection confidence threshold (0.0-1.0)."
    )
    validator: Validator = Field(
        default_factory=LLMValidator,
        description=(
            "The validator that judges each detection candidate: LLMValidator, or an instance of a caller's "
            "EntityValidator subclass (Python only)."
        ),
    )
    detector_view_chars: int | None = Field(
        default=DEFAULT_DETECTOR_VIEW_CHARS,
        ge=MIN_DETECTOR_VIEW_CHARS,
        description=(
            "Longest text, in characters, the entity detector and the entity augmenter each read in one call (at "
            "least 1000). A longer record is read in views of at most this many characters, one detector call and "
            "one augmenter call each; neighbouring views overlap by a "
            "tenth of this size, rounded up, so a value shorter than a fifth of it is read whole by at least one "
            "view. A record at or under this size makes one call of each, as before. None never splits: every "
            "record goes to the detector whole, and the detector's own input limits apply."
        ),
    )
    builtin_regexes: bool = Field(
        default=True,
        description="Run built-in regex recognizers for labels in the effective detection scope.",
    )
    augmenter_values: AugmenterValues | None = Field(
        default=None,
        description=(
            "What a validator drop does to a value the augmenter proposed. Unset (the default) means 'protect' "
            "with the LLM validator and 'validate' with a caller's EntityValidator. 'protect' keeps an exact "
            "match with a configured label under the augmenter's label when the context in the reply matches "
            "one of its occurrences. 'validate' lets the validator decide every augmenter value. A correct value "
            "the validator drops is then released with no advisory. Under both settings, values found "
            "by word snapping or normalization, occurrences with a particle attached, values whose context matches "
            "none of their occurrences, and labels the augmenter made up, are decided by the validator."
        ),
    )
    regex_rules: Annotated[list[BuiltinRegex | RegexRule], cyclopts.Parameter(accepts_keys=False, n_tokens=-1)] = Field(
        default_factory=list,
        description=(
            "Per-label built-in settings and user-defined regex candidate rules. Items may also be given as JSON "
            'text, one rule or a list of rules each: \'{"label": "ticket_id", "pattern": "TKT-[0-9]+"}\'.'
        ),
    )
    regex_limits: RegexLimits = Field(
        default_factory=RegexLimits,
        description=(
            "Per-record, per-rule validated-match cap and character-scaled timeout, in CPU seconds, "
            "for all regex rules."
        ),
    )

    def _snapshot(self) -> Detect:
        """Copy mutable settings while retaining the identity of in-process validators."""
        validators: dict[int, object] = {
            id(rule.validator): rule.validator
            for rule in self.regex_rules
            if isinstance(rule, RegexRule) and callable(rule.validator)
        }
        if isinstance(self.validator, EntityValidator):
            validators[id(self.validator)] = self.validator
        return deepcopy(self, validators)

    def resolve(self) -> DetectionOptions:
        """Resolve this configuration into the values detection reads for one call.

        The fields are validated again first: they are lists, and a caller may have edited them in place since
        construction (for example, excluded every label).
        """
        detect = type(self).model_validate({name: getattr(self, name) for name in type(self).model_fields})
        ordered_labels = tuple(
            resolve_effective_detection_labels(
                detect.entity_labels,
                regex_rules=detect.regex_rules,
                excluded_entity_labels=detect.excluded_entity_labels,
            )
        )
        validator_examples, augmenter_examples = merge_entity_label_examples(
            ordered_labels, detect.entity_label_examples
        )
        return DetectionOptions(
            entity_labels=None if detect.entity_labels is None else tuple(detect.entity_labels),
            ordered_labels=ordered_labels,
            excluded_labels=tuple(detect.excluded_entity_labels or ()),
            validator_examples=MappingProxyType(validator_examples),
            augmenter_examples=MappingProxyType(augmenter_examples),
            gliner_threshold=detect.gliner_threshold,
            validator=detect.validator,
            detector_view_chars=detect.detector_view_chars,
            builtin_regexes=detect.builtin_regexes,
            augmenter_values=resolve_augmenter_values(detect),
            regex_rules=tuple(detect.regex_rules),
            regex_limits=detect.regex_limits,
        )

    @model_validator(mode="before")
    @classmethod
    def reject_removed_validation_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            removed = sorted(REMOVED_DETECT_FIELDS.intersection(data))
            if removed:
                raise ValueError(removed_detect_fields_message(removed))
        return data

    @field_validator("entity_labels")
    @classmethod
    def validate_entity_labels(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        cleaned = [normalize_entity_label(label) for label in value if normalize_entity_label(label)]
        if not cleaned:
            raise ValueError("entity_labels must not be empty. Use None to detect all default labels.")
        for label in cleaned:
            reject_reserved_entity_label(label)
        deduped = sorted(set(cleaned))
        if len(deduped) != len(cleaned):
            logger.warning("entity_labels contained duplicates, removed automatically.")
        return deduped

    @field_validator("excluded_entity_labels")
    @classmethod
    def validate_excluded_entity_labels(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        cleaned = [normalize_entity_label(label) for label in value if normalize_entity_label(label)]
        if not cleaned:
            raise ValueError("excluded_entity_labels must not be empty. Use None to disable exclusions.")
        deduped = sorted(set(cleaned))
        if len(deduped) != len(cleaned):
            logger.warning("excluded_entity_labels contained duplicates, removed automatically.")
        return deduped

    @field_validator("regex_rules", mode="before")
    @classmethod
    def decode_regex_rules(cls, value: Any) -> Any:
        """Decode rules given as JSON text (the CLI's form): a whole list, or one rule per item."""
        if isinstance(value, str):
            value = _decode_json(value, "regex_rules")
        if isinstance(value, list):
            rules: list[Any] = []
            for item in value:
                decoded = _decode_json(item, "regex_rules") if isinstance(item, str) else item
                # One item may hold a whole list of rules: JSON text, or the list cyclopts decoded from it.
                rules.extend(decoded if isinstance(decoded, list) else [decoded])
            return rules
        return value

    @field_validator("entity_label_examples", mode="before")
    @classmethod
    def validate_entity_label_examples(cls, value: Any) -> dict[str, list[str]]:
        if isinstance(value, str):
            value = _decode_json(value, "entity_label_examples")
        if not isinstance(value, dict):
            raise ValueError("entity_label_examples must be a dictionary of label names to lists of examples.")

        normalized, duplicate_keys, duplicate_value_labels = normalize_entity_label_examples(value)
        if duplicate_keys:
            logger.warning(
                "entity_label_examples contained label names that normalize to the same label; "
                "merged automatically (%d labels).",
                len(duplicate_keys),
            )
        if duplicate_value_labels:
            logger.warning(
                "entity_label_examples contained duplicate examples; removed automatically for %d labels.",
                len(duplicate_value_labels),
            )
        return normalized

    @model_validator(mode="after")
    def validate_entity_label_overlap(self) -> Detect:
        excluded_set = set(self.excluded_entity_labels or [])
        example_labels = set(self.entity_label_examples)
        excluded_examples = sorted(example_labels & excluded_set)
        if excluded_examples:
            logger.warning(
                "entity_label_examples configured excluded labels; their examples will be ignored (%d labels).",
                len(excluded_examples),
            )

        active_example_labels = example_labels - excluded_set
        effective_labels = set(
            resolve_effective_detection_labels(
                self.entity_labels,
                regex_rules=self.regex_rules,
                excluded_entity_labels=excluded_set,
            )
        )
        if self.entity_labels is not None:
            entity_labels_set = set(self.entity_labels)
            overlap = sorted(entity_labels_set & excluded_set)
            if overlap:
                logger.warning(
                    "entity_labels and excluded_entity_labels share %d labels that will never be detected.",
                    len(overlap),
                )
        else:
            entity_labels_set = set(DEFAULT_ENTITY_LABELS)

        unknown_examples = sorted(active_example_labels - entity_labels_set)
        if unknown_examples:
            raise ValueError(
                "entity_label_examples contains labels outside the active label set: "
                f"{unknown_examples}. Add every example label to entity_labels "
                "(non-default labels require an explicit entity_labels set) or remove their examples."
            )
        if not effective_labels:
            source = "entity_labels" if self.entity_labels is not None else "DEFAULT_ENTITY_LABELS"
            raise ValueError(
                f"excluded_entity_labels entirely overlaps {source} and all enabled custom regex labels, "
                "leaving an empty effective detection set."
            )
        return self

    @model_validator(mode="after")
    def validate_regex_rule_scope(self) -> Detect:
        enabled_custom_rules = [rule for rule in self.regex_rules if isinstance(rule, RegexRule) and rule.enabled]
        builtin_rules = [rule for rule in self.regex_rules if isinstance(rule, BuiltinRegex)]
        enabled_rules = [
            rule for rule in self.regex_rules if rule.enabled and (self.builtin_regexes or isinstance(rule, RegexRule))
        ]
        identities = [(rule.label, rule.pattern) for rule in enabled_custom_rules]
        if len(set(identities)) != len(identities):
            raise ValueError("regex_rules contains duplicate label and pattern pairs.")
        builtin_labels = [rule.label for rule in builtin_rules]
        if len(set(builtin_labels)) != len(builtin_labels):
            raise ValueError("regex_rules contains duplicate built-in labels.")
        additional_detection_by_label: dict[str, set[bool]] = {}
        for rule in enabled_rules:
            additional_detection_by_label.setdefault(rule.label, set()).add(rule.detect_additional_matches)
        conflicting_labels = sorted(label for label, values in additional_detection_by_label.items() if len(values) > 1)
        if conflicting_labels:
            raise ValueError(
                "Enabled regex rules sharing a label must use the same detect_additional_matches value. "
                f"Conflicting labels: {conflicting_labels!r}."
            )
        if self.entity_labels is not None:
            missing = sorted({rule.label for rule in enabled_custom_rules} - set(self.entity_labels))
            if missing:
                raise ValueError(f"Regex rule labels {missing!r} are missing from explicit entity_labels.")
        return self


class Rewrite(FrozenConfig):
    """Configuration for rewrite-mode execution."""

    privacy_goal: Annotated[PrivacyGoal, cyclopts.Parameter(name="*")] = Field(
        default_factory=PrivacyGoal,
        description="Structured privacy goal. None or omitted uses the default goal.",
    )
    instructions: str | None = Field(
        default=None,
        description=(
            "Additional instructions for the rewrite and repair LLM, passed as literal text. "
            "The evaluator and judges do not see them."
        ),
    )
    risk_tolerance: RiskTolerance = Field(
        default=RiskTolerance.low,
        description="Preset controlling repair thresholds and review flagging.",
    )
    max_repair_iterations: int = Field(
        default=3,
        ge=0,
        description="Maximum repair rounds. Set to 0 to disable repair.",
    )
    use_combined_graph: bool = Field(
        default=False,
        description="Run rewrite and conditional repair iterations in one Data Designer graph.",
    )
    targeted_repair: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda value: not value,
        description="Ask the model for exact edits to the current draft during repair. Each revision is evaluated again.",
    )
    strict_entity_protection: bool = Field(
        default=False,
        description="If True, requires every entity to receive a protective disposition during sensitivity analysis.",
    )

    preserve: Annotated[SkipJsonSchema[tuple[str, ...]], cyclopts.Parameter(parse=False)] = Field(
        default=(), repr=False, exclude_if=lambda v: not v
    )
    evaluator: Annotated[SkipJsonSchema[RewriteEvaluator | None], cyclopts.Parameter(parse=False)] = Field(
        default=None, repr=False, exclude_if=lambda v: v is None
    )
    repair: Annotated[SkipJsonSchema[RewriteRepair | None], cyclopts.Parameter(parse=False)] = Field(
        default=None, repr=False, exclude_if=lambda v: v is None
    )

    @field_serializer("evaluator", "repair", when_used="json")
    def local_callback(self, value: object) -> None:
        if value is not None:
            raise ValueError("Rewrite callbacks run in process and cannot be serialized to JSON")

    @field_validator("preserve")
    @classmethod
    def preservation_labels(cls, labels: tuple[str, ...]) -> tuple[str, ...]:
        keys = tuple(normalize_entity_label(label) for label in labels)
        if not all(keys) or len(set(keys)) != len(keys):
            raise ValueError("Preserved labels must be nonempty and distinct")
        return tuple(reject_reserved_entity_label(key) for key in keys)

    @model_validator(mode="after")
    def validate_review(self) -> Rewrite:
        if self.evaluator is None and (self.preserve or self.repair is not None):
            raise ValueError("Rewrite preservation or local repair requires an evaluator")
        if self.evaluator is check_source_names and self.preserve:
            raise ValueError("Source name review cannot be combined with preserved labels")
        if self.repair is mask_source_names and self.evaluator is not check_source_names:
            raise ValueError("mask_source_names requires check_source_names")
        check_callback(self.evaluator, 1)
        check_callback(self.repair, 3)
        return self

    @field_validator("privacy_goal", mode="before")
    @classmethod
    def default_goal_for_none(cls, value: Any) -> Any:
        return PrivacyGoal() if value is None else value

    @property
    def evaluation(self) -> EvaluationCriteria:
        """Construct `EvaluationCriteria` from this `Rewrite` config for the engine.

        `Rewrite` and `EvaluationCriteria` both carry `max_repair_iterations`.
        This property keeps them in sync: it passes through `self.risk_tolerance`
        and `self.max_repair_iterations`. Leakage thresholds and repair
        parameters are derived from `risk_tolerance` via `_RiskToleranceBundle`
        (see `rewrite.py`).

        Production code that starts from a user-facing `Rewrite` should pass
        `rewrite.evaluation` into the engine — never duplicate the mapping
        manually. Tests and engine-internal callers may construct
        `EvaluationCriteria` directly when they aren't routing through a
        user-facing `Rewrite`.
        """
        return EvaluationCriteria(
            risk_tolerance=self.risk_tolerance,
            max_repair_iterations=self.max_repair_iterations,
        )


class AnonymizerConfig(FrozenConfig):
    """Primary user-facing config for anonymization behavior."""

    detect: Detect = Field(default_factory=Detect, description="Entity detection configuration.")
    replace: ReplaceMethod | None = Field(
        default=None,
        description="Replacement method (Substitute(), Redact(), Annotate(), or Hash(key=...)).",
    )
    rewrite: Rewrite | None = Field(default=None, description="Optional rewrite-mode parameters. ")
    emit_telemetry: bool = Field(
        default=True,
        description=(
            "Whether to emit anonymous Anonymizer telemetry events. See the Telemetry section "
            "in the README for what is collected and how to opt out at the environment or CLI level."
        ),
    )

    # The two-mode and keyless-Hash checks are field-level: a model-level error carries the whole input, a Hash key
    # included, in ``errors()`` and ``json()``. ``replace`` is declared before ``rewrite``, so ``info.data`` has it.

    @field_validator("replace")
    @classmethod
    def validate_replace_has_key(cls, value: ReplaceMethod | None) -> ReplaceMethod | None:
        if isinstance(value, Hash) and value.key is None:
            raise ValueError(HASH_KEY_REQUIRED_MESSAGE)
        return value

    @field_validator("rewrite")
    @classmethod
    def validate_not_both_modes(cls, value: Rewrite | None, info: ValidationInfo) -> Rewrite | None:
        if value is not None and info.data.get("replace") is not None:
            raise ValueError(
                "Cannot use both replace and rewrite — choose one mode."
                " Use replace=Redact() for entity replacement, or rewrite=Rewrite() for LLM rewriting."
            )
        return value

    @model_validator(mode="after")
    def validate_exactly_one_mode(self) -> AnonymizerConfig:
        if self.replace is None and self.rewrite is None:
            raise ValueError(
                "Exactly one of replace or rewrite must be provided."
                " Use replace=Redact() for entity replacement, or rewrite=Rewrite() for LLM rewriting."
            )
        return self


class EvaluateConfig(HiddenInputModel):
    """Optional knobs for :meth:`Anonymizer.evaluate`.

    Reserved for genuinely evaluation-specific configuration — metric selection,
    per-judge model/prompt overrides, scoring thresholds, etc. The anonymization
    mode is **not** here: it travels on the ``AnonymizerResult`` /
    ``PreviewResult`` produced by ``run()`` / ``preview()`` and is read directly
    by ``evaluate()``, so users don't restate it and can't mis-state it.

    Today this is an empty placeholder; fields will be added as evaluation
    knobs are introduced.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    compute_detection_validity: bool = False
    """Run the tag-precision judge (detection_valid / detection_invalid_entities).

    Disabled by default — intended for internal use during model and threshold
    experiments. When True, adds
    ``detection_valid`` and ``detection_invalid_entities`` columns to the
    evaluate() output alongside ``entity_coverage``.
    """
