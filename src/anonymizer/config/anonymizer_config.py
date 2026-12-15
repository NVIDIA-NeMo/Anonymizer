# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any
from urllib.parse import urlparse

import cyclopts
from pydantic import ConfigDict, Field, ValidationInfo, field_validator, model_validator

from anonymizer.config.base import FrozenConfig, HiddenInputModel
from anonymizer.config.entity_labels import (
    in_label_scope,
    label_keys,
    merge_entity_label_examples,
    normalize_entity_label,
    normalize_entity_label_examples,
    reject_reserved_entity_label,
)
from anonymizer.config.options import DetectionOptions
from anonymizer.config.regex import BuiltinRegex, RegexLimits, RegexRule
from anonymizer.config.replace_strategies import HASH_KEY_REQUIRED_MESSAGE, Hash, ReplaceMethod
from anonymizer.config.rewrite import (
    EvaluationCriteria,
    PrivacyGoal,
    RiskTolerance,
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

    @classmethod
    def of(cls, options: DetectionOptions) -> DetectionScope:
        """The scope of a call that detected with `options`."""
        labels = tuple(sorted(options.ordered_labels))
        return cls(
            effective_labels=labels,
            allowed_labels=labels if options.strict_labels else None,
            excluded_labels=options.excluded_labels,
            gliner_threshold=options.gliner_threshold,
        )


def _decode_json(text: str, field: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field} given as text must be JSON: {exc}") from exc


OTHER_LABEL_GROUP = "other"
"""The group that receives effective labels no configured group names."""


class DetectionLabelGroup(FrozenConfig):
    """One group of entity labels that the detector looks for in its own call (split detection)."""

    name: str = Field(
        min_length=1,
        description=(
            "Group name: lowercase letters, digits and underscores. It names the group's detector column and model "
            f"alias. Effective labels that no group names go to a group named {OTHER_LABEL_GROUP!r}."
        ),
    )
    labels: list[str] = Field(min_length=1, description="Labels this group's detector call looks for.")

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not re.fullmatch(r"[a-z0-9_]+", value):
            raise ValueError("DetectionLabelGroup.name must use only lowercase letters, digits and underscores.")
        return value

    @field_validator("labels")
    @classmethod
    def validate_labels(cls, value: list[str]) -> list[str]:
        cleaned = [reject_reserved_entity_label(key) for label in value if (key := normalize_entity_label(label))]
        if not cleaned:
            raise ValueError("DetectionLabelGroup.labels must not be empty.")
        return list(dict.fromkeys(cleaned))


DEFAULT_LABEL_GROUPS: tuple[DetectionLabelGroup, ...] = (
    DetectionLabelGroup(name="person", labels=["first_name", "last_name", "user_name"]),
    DetectionLabelGroup(
        name="geo_address",
        labels=[
            "street_address",
            "city",
            "county",
            "state",
            "country",
            "postcode",
            "coordinate",
            "place_name",
            "landmark",
        ],
    ),
    DetectionLabelGroup(
        name="org_work_education",
        labels=[
            "company_name",
            "organization_name",
            "occupation",
            "employment_status",
            "education_level",
            "university",
            "degree",
            "field_of_study",
            "court_name",
            "prison_detention_facility",
        ],
    ),
    DetectionLabelGroup(
        name="sensitive_attributes",
        labels=[
            "age",
            "gender",
            "sexuality",
            "political_view",
            "race_ethnicity",
            "religious_belief",
            "language",
            "nationality",
            "blood_type",
        ],
    ),
    DetectionLabelGroup(
        name="dates_amounts",
        labels=["date_of_birth", "date", "date_time", "time", "monetary_amount"],
    ),
    DetectionLabelGroup(
        name="contact_digital",
        labels=[
            "email",
            "phone_number",
            "fax_number",
            "url",
            "ipv4",
            "ipv6",
            "mac_address",
            "device_identifier",
            "http_cookie",
            "api_key",
            "password",
            "pin",
        ],
    ),
    DetectionLabelGroup(
        name="identifiers_financial",
        labels=[
            "ssn",
            "national_id",
            "tax_id",
            "account_number",
            "credit_debit_card",
            "cvv",
            "bank_routing_number",
            "swift_bic",
            "medical_record_number",
            "health_plan_beneficiary_number",
            "certificate_license_number",
            "unique_id",
            "employee_id",
            "customer_id",
            "vehicle_identifier",
            "license_plate",
            "biometric_identifier",
        ],
    ),
)
"""The built-in split-detection grouping, used by ``Detect(label_groups="default")``. It covers every label in
``DEFAULT_ENTITY_LABELS`` once."""


def resolve_label_groups(
    groups: list[DetectionLabelGroup] | tuple[DetectionLabelGroup, ...],
    effective_labels: tuple[str, ...] | list[str],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Assign every effective label to exactly one group, in effective-label order.

    A group keeps only its labels in the effective scope, and a group left empty is dropped. Effective labels that
    no group names go to the group named ``OTHER_LABEL_GROUP``, which is added last when no group has that name.
    """
    group_of: dict[str, str] = {label: group.name for group in groups for label in group.labels}
    assigned: dict[str, list[str]] = {group.name: [] for group in groups}
    for label in effective_labels:
        assigned.setdefault(group_of.get(normalize_entity_label(label), OTHER_LABEL_GROUP), []).append(label)
    return tuple((name, tuple(labels)) for name, labels in assigned.items() if labels)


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
    validation_max_entities_per_call: int = Field(
        default=100,
        gt=0,
        description=(
            "Target maximum number of candidate entities per validator LLM call. "
            "Overlapping alternatives stay in one chunk; a group larger than this target "
            "is sent alone with a warning. Chunks are dispatched round-robin across the validator pool."
        ),
    )
    validation_excerpt_window_chars: int = Field(
        default=500,
        gt=0,
        description=(
            "Number of characters to include before and after a chunk's entity span when "
            "building the text excerpt sent to the validator. Bounds the prompt context the "
            "validator sees per chunk; it is NOT the LLM's context window limit."
        ),
    )
    builtin_regexes: bool = Field(
        default=True,
        description="Run built-in regex recognizers for labels in the effective detection scope.",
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

    label_groups: Annotated[list[DetectionLabelGroup] | None, cyclopts.Parameter(accepts_keys=False, n_tokens=-1)] = (
        Field(
            default=None,
            description=(
                "Split detection (experimental): run one detector call per label group instead of one call with every "
                "label, then validate the union of all groups' candidates once. None (the default) keeps one call. "
                '"default" uses the built-in grouping (`DEFAULT_LABEL_GROUPS`); a list of `DetectionLabelGroup` sets '
                f"custom groups. Effective labels no group names go to a group named {OTHER_LABEL_GROUP!r}. Also accepts "
                'JSON text: \'[{"name": "person", "labels": ["first_name", "last_name"]}]\'.'
            ),
        )
    )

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
            validation_max_entities_per_call=detect.validation_max_entities_per_call,
            validation_excerpt_window_chars=detect.validation_excerpt_window_chars,
            builtin_regexes=detect.builtin_regexes,
            regex_rules=tuple(detect.regex_rules),
            regex_limits=detect.regex_limits,
            label_groups=None
            if detect.label_groups is None
            else resolve_label_groups(detect.label_groups, ordered_labels),
        )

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

    @field_validator("label_groups", mode="before")
    @classmethod
    def decode_label_groups(cls, value: Any) -> Any:
        """Accept "default" for the built-in grouping, and groups given as JSON text (the CLI's form)."""
        if isinstance(value, str):
            value = "default" if value.strip() == "default" else _decode_json(value, "label_groups")
        if (
            isinstance(value, list)
            and value
            and all(isinstance(item, str) and item.strip() == "default" for item in value)
        ):
            value = "default"  # the CLI's --label-groups default
        if value == "default":
            return list(DEFAULT_LABEL_GROUPS)
        if isinstance(value, (list, tuple)):
            groups: list[Any] = []
            for item in value:
                decoded = _decode_json(item, "label_groups") if isinstance(item, str) else item
                # One item may hold a whole list of groups: JSON text, or the list cyclopts decoded from it.
                groups.extend(decoded if isinstance(decoded, list) else [decoded])
            return groups
        return value

    @field_validator("label_groups")
    @classmethod
    def validate_label_groups(cls, value: list[DetectionLabelGroup] | None) -> list[DetectionLabelGroup] | None:
        if value is None:
            return value
        if not value:
            raise ValueError('label_groups must not be empty. Use None for one detector call, or "default".')
        names = [group.name for group in value]
        duplicate_names = sorted({name for name in names if names.count(name) > 1})
        if duplicate_names:
            raise ValueError(f"label_groups names must be unique. Duplicates: {duplicate_names}")
        seen: dict[str, str] = {}
        duplicate_labels: set[str] = set()
        for group in value:
            for label in group.labels:
                if label in seen:
                    duplicate_labels.add(label)
                seen.setdefault(label, group.name)
        if duplicate_labels:
            raise ValueError(f"Each label may belong to one label group only. Repeated: {sorted(duplicate_labels)}")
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
    strict_entity_protection: bool = Field(
        default=False,
        description="If True, requires every entity to receive a protective disposition during sensitivity analysis.",
    )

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
