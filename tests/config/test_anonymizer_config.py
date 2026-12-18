# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from anonymizer.config.anonymizer_config import (
    AnonymizerConfig,
    AnonymizerInput,
    AugmenterValues,
    Detect,
    DetectionScope,
    EvaluateConfig,
    Rewrite,
    TextRecord,
    TextRecordsInput,
    infer_input_source_suffix,
    resolve_augmenter_values,
    resolve_effective_detection_labels,
)
from anonymizer.config.regex import BuiltinRegex, RegexCandidate, RegexLimits, RegexRule, RegexValidationResult
from anonymizer.config.replace_strategies import (
    Annotate,
    Hash,
    Redact,
    Substitute,
)
from anonymizer.config.rewrite import PrivacyGoal, RiskTolerance
from anonymizer.config.validator import LLMValidator
from anonymizer.engine.constants import DEFAULT_ENTITY_LABELS


def test_hash_is_deterministic() -> None:
    strategy = Hash(key="s3cr3t")
    value = strategy.replace(text="alice@example.com", label="email")
    assert value == strategy.replace(text="alice@example.com", label="email")


@pytest.mark.parametrize(
    "build",
    [
        lambda: Hash(),  # ty: ignore[missing-argument]
        lambda: Hash(key=None),
        lambda: AnonymizerConfig.model_validate({"replace": {"kind": "hash"}}),
        lambda: AnonymizerConfig.model_validate({"replace": {"kind": "hash", "key": None}}),
    ],
    ids=["no-key", "key-none", "dict-no-key", "dict-key-none"],
)
def test_hash_without_key_fails_and_names_the_fix(build: Any) -> None:
    with pytest.raises(ValidationError, match=r"Hash requires a secret key: pass Hash\(key=\.\.\.\)") as exc_info:
        build()
    assert "ANONYMIZER_HASH_KEY" in str(exc_info.value)


def test_hash_copy_without_key_cannot_hash() -> None:
    stripped = Hash(key="s3cr3t").without_key()
    assert stripped.key is None
    with pytest.raises(ValueError, match="Hash requires a secret key"):
        stripped.replace(text="Alice", label="first_name")


_KEY = "s3cr3t-key-material"


@pytest.mark.parametrize(
    "build",
    [
        lambda: Hash.model_validate({"key": _KEY, "algorithm": "md5"}),
        lambda: Hash(key=_KEY, digest_length=3),
        lambda: Hash(key=_KEY, format_template="<HASH>"),
        lambda: Hash.model_validate({"key": _KEY, "kind": "redact"}),
        lambda: AnonymizerConfig(replace=Hash(key=_KEY), rewrite=Rewrite()),
        lambda: AnonymizerConfig.model_validate({"replace": {"kind": "hash", "key": _KEY}, "rewrite": {}}),
        lambda: AnonymizerConfig.model_validate_json(
            f'{{"replace": {{"kind": "hash", "key": "{_KEY}"}}, "rewrite": {{}}}}'
        ),
        lambda: AnonymizerConfig.model_validate({"replace": {"kind": "hash", "key": _KEY, "algorithm": "sha1"}}),
        lambda: AnonymizerConfig.model_validate(
            {"replace": {"kind": "hash", "key": _KEY}, "detect": {"gliner_threshold": 5}}
        ),
        lambda: AnonymizerConfig.model_validate({"replace": {"kind": "hash", "key": _KEY}, "emit_telemetry": "maybe"}),
        lambda: AnonymizerConfig.model_validate({"replace": {"kind": "hsh", "key": _KEY}}),
        lambda: AnonymizerConfig.model_validate({"replace": {"key": _KEY}}),
        lambda: AnonymizerConfig.model_validate({"replace": {"kind": 5, "key": _KEY}}),
        lambda: AnonymizerConfig.model_validate_json(f'{{"replace": {{"kind": "hsh", "key": "{_KEY}"}}}}'),
        lambda: AnonymizerConfig.model_validate({"replace": [{"kind": "hash", "key": _KEY}]}),
        lambda: AnonymizerConfig.model_validate({"replace": ({"kind": "hash", "key": _KEY},)}),
        lambda: Hash.model_validate({"key": [_KEY]}),
        lambda: Hash.model_validate({"key": {"k": _KEY}}),
        lambda: Hash.model_validate({"key": _KEY.encode() + b"\xff"}),
        lambda: AnonymizerConfig.model_validate({"replace": {"kind": "hash", "key": 1234567}}),
        lambda: AnonymizerConfig.model_validate_json('{"replace": {"kind": "hash", "key": 1234567.5}}'),
    ],
    ids=[
        "algorithm",
        "digest-length",
        "template",
        "kind",
        "both-modes-instance",
        "both-modes-dict",
        "both-modes-json",
        "config-algorithm",
        "config-detect",
        "config-telemetry",
        "bad-kind",
        "no-kind",
        "int-kind",
        "bad-kind-json",
        "replace-list",
        "replace-tuple",
        "key-list",
        "key-dict",
        "key-bad-bytes",
        "key-int",
        "key-float-json",
    ],
)
def test_validation_errors_carry_no_key(build: Any) -> None:
    with pytest.raises(ValidationError) as exc_info:
        build()
    error = exc_info.value
    for secret in (_KEY, "1234567"):
        assert secret not in str(error)
        assert secret not in repr(error.errors())
        assert secret not in error.json()
        assert secret.encode() not in pickle.dumps(error)


def test_hash_rejects_a_key_that_is_not_utf8_without_echoing_it() -> None:
    key = "s3cr3t-key-material-\udcff"
    with pytest.raises(ValidationError, match="encodes as UTF-8") as exc_info:
        Hash(key=key)
    error = exc_info.value
    assert _KEY not in str(error) and _KEY not in repr(error.errors()) and _KEY not in error.json()


def test_config_refuses_a_hash_copied_from_a_result() -> None:
    with pytest.raises(ValidationError, match="Hash requires a secret key"):
        AnonymizerConfig(replace=Hash(key=_KEY).without_key())


def test_keyed_hash_folds_case_and_whitespace_and_depends_on_key() -> None:
    keyed = Hash(key="s3cr3t")
    token = keyed.replace(text="Acme  Corp", label="company_name")
    assert token == keyed.replace(text="ACME\u202fcorp", label="company_name")
    assert token != Hash(key="other").replace(text="Acme  Corp", label="company_name")
    assert "s3cr3t" not in repr(keyed)


def test_keyed_hash_output_is_hmac_sha256_of_folded_text() -> None:
    # From `printf 'acme corp' | openssl dgst -sha256 -hmac s3cr3t`, first 12 hex characters.
    expected = "<HASH_COMPANY_NAME_44cf69ecb37f>"
    tokens = {Hash(key="s3cr3t").replace(text="Acme  Corp", label="company_name") for _ in range(2)}
    assert tokens == {expected}


@pytest.mark.parametrize("key", ["", "   ", "\t\n"], ids=["empty", "spaces", "whitespace"])
def test_hash_rejects_blank_key(key: str) -> None:
    with pytest.raises(ValidationError, match="key must not be empty"):
        Hash(key=key)


def test_keyed_hash_config_does_not_reload_from_json_with_masked_key() -> None:
    dumped = AnonymizerConfig(replace=Hash(key="s3cr3t")).model_dump_json()
    assert "s3cr3t" not in dumped
    with pytest.raises(ValidationError, match="masked placeholder"):
        AnonymizerConfig.model_validate_json(dumped)


@pytest.mark.parametrize("algorithm", ["sha1", "md5"])
def test_keyed_hash_rejects_non_default_algorithm(algorithm: str) -> None:
    with pytest.raises(ValidationError, match="HMAC-SHA256") as exc_info:
        Hash.model_validate({"key": "s3cr3t", "algorithm": algorithm})
    assert "s3cr3t" not in str(exc_info.value)


def test_hash_algorithm_type_lists_only_sha256() -> None:
    """The schema and the CLI help offer only the algorithm Hash uses."""
    schema = Hash.model_json_schema()["properties"]["algorithm"]
    assert schema.get("const") == "sha256"
    assert "enum" not in schema


def test_rewrite_defaults_privacy_goal() -> None:
    config = AnonymizerConfig(rewrite=Rewrite())
    assert config.rewrite is not None
    assert config.rewrite.privacy_goal is not None


def test_data_summary_on_input(tmp_path: Path) -> None:
    source_path = tmp_path / "data.csv"
    source_path.write_text("text\nsample\n")
    inp = AnonymizerInput(
        source=str(source_path),
        data_summary="Medical clinic visit notes from outpatient encounters.",
    )
    assert inp.data_summary is not None


def test_input_source_accepts_http_url_without_local_path_check() -> None:
    inp = AnonymizerInput(source="https://example.com/data.csv")
    assert inp.source == "https://example.com/data.csv"


def test_input_source_accepts_http_url_with_fragment() -> None:
    inp = AnonymizerInput(source="https://example.com/data.csv#preview")
    assert inp.source == "https://example.com/data.csv#preview"


def test_infer_input_source_suffix_ignores_url_fragment() -> None:
    assert infer_input_source_suffix("https://example.com/data.csv#preview") == ".csv"


def test_input_source_rejects_unsupported_url_scheme() -> None:
    with pytest.raises(ValidationError, match="Unsupported input URL scheme"):
        AnonymizerInput(source="ftp://example.com/data.csv")


def test_input_accepts_typed_in_memory_records() -> None:
    records = [TextRecord(id="turn-2", text="Bob"), TextRecord(id="turn-1", text="Alice")]

    inp = TextRecordsInput(records=records)

    assert inp.records == records


def test_file_input_schema_still_requires_source() -> None:
    assert "source" in AnonymizerInput.model_json_schema()["required"]


def test_input_rejects_duplicate_in_memory_record_ids() -> None:
    with pytest.raises(ValidationError, match="record IDs must be unique"):
        TextRecordsInput(
            records=[
                TextRecord(id="turn-1", text="Alice"),
                TextRecord(id="turn-1", text="Bob"),
            ]
        )


def test_replace_and_rewrite_together_raises() -> None:
    with pytest.raises(ValueError, match="Cannot use both replace and rewrite"):
        AnonymizerConfig(replace=Redact(), rewrite=Rewrite())


def test_neither_replace_nor_rewrite_raises() -> None:
    with pytest.raises(ValueError, match="Exactly one of replace or rewrite"):
        AnonymizerConfig()


def test_annotate_accepts_custom_template() -> None:
    strategy = Annotate(format_template="[{label}]::{text}")
    assert strategy.replace(text="Alice", label="name") == "[name]::Alice"


def test_redact_defaults_to_label_aware_output() -> None:
    strategy = Redact()
    assert strategy.replace(text="Alice", label="first_name") == "[REDACTED_FIRST_NAME]"


def test_redact_allows_constant_template() -> None:
    strategy = Redact(format_template="****")
    assert strategy.replace(text="Alice", label="first_name") == "****"


@pytest.mark.parametrize("template", ["", "{label:.0}", "{label:.0s}{label:.0}"])
def test_redact_rejects_empty_static_render(template: str) -> None:
    with pytest.raises(ValueError, match="must produce a nonempty replacement"):
        Redact(format_template=template)


@pytest.mark.parametrize("template", ["{}", "{label:d}", "{label!z}"])
def test_redact_rejects_malformed_static_format_before_render(template: str) -> None:
    with pytest.raises(ValueError, match="Invalid redaction template"):
        Redact(format_template=template)


@pytest.mark.parametrize("template,expected", [(" ", " "), ("\t", "\t"), ("{label:1.0}", " "), ("{{}}", "{}")])
def test_redact_preserves_nonempty_constant_and_padded_render(template: str, expected: str) -> None:
    assert Redact(format_template=template).replace(text="Alice", label="first_name") == expected


def test_redact_checks_label_dependent_render_without_restricting_valid_labels() -> None:
    strategy = Redact(format_template="{label:.{label}}")
    assert strategy.replace(text="Alice", label="1") == "1"
    with pytest.raises(ValueError, match="must produce a nonempty replacement"):
        strategy.replace(text="Alice", label="0")
    assert Redact(format_template="{label:{label}}", normalize_label=False).replace(text="Alice", label="3") == "3  "
    with pytest.raises(ValueError, match="must produce a nonempty replacement"):
        Redact(format_template="{label}", normalize_label=False).replace(text="Alice", label="")


def test_entity_labels_defaults_to_none() -> None:
    config = AnonymizerConfig(replace=Redact())
    assert config.detect.entity_labels is None


def test_entity_labels_accepts_list() -> None:
    config = AnonymizerConfig(detect={"entity_labels": ["FIRST_NAME", "email"]}, replace=Redact())
    assert config.detect.entity_labels is not None
    assert set(config.detect.entity_labels) == {"first_name", "email"}


def test_entity_labels_strips_whitespace() -> None:
    config = AnonymizerConfig(detect={"entity_labels": ["  first_name ", "email"]}, replace=Redact())
    assert config.detect.entity_labels is not None
    assert "first_name" in config.detect.entity_labels
    assert "email" in config.detect.entity_labels


def test_entity_labels_deduplicates() -> None:
    config = AnonymizerConfig(detect={"entity_labels": ["email", "email"]}, replace=Redact())
    assert config.detect.entity_labels == ["email"]


def test_entity_labels_empty_list_raises() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        AnonymizerConfig(detect={"entity_labels": []}, replace=Redact())


def test_entity_labels_whitespace_only_raises() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        AnonymizerConfig(detect={"entity_labels": ["  ", ""]}, replace=Redact())


def test_entity_label_examples_default_is_isolated() -> None:
    first = Detect()
    second = Detect()

    first.entity_label_examples["custom_id"] = ["ABC-123"]

    assert second.entity_label_examples == {}


def test_entity_label_examples_normalizes_merges_and_stable_deduplicates(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        detect = Detect(
            entity_label_examples={
                " Email ": [" alice@example.test ", "CaseSensitive"],
                "email": ["alice@example.test", "casesensitive", "bob@example.test"],
            }
        )

    assert detect.entity_label_examples == {
        "email": ["alice@example.test", "CaseSensitive", "casesensitive", "bob@example.test"]
    }
    assert "normalize to the same label" in caplog.text
    assert "duplicate examples" in caplog.text
    assert "alice@example.test" not in caplog.text


@pytest.mark.parametrize(
    "examples",
    [
        None,
        ["email"],
        {"email": ("alice@example.test",)},
        {"email": []},
        {"email": [""]},
        {"email": [123]},
        {" ": ["alice@example.test"]},
        {1: ["alice@example.test"]},
    ],
)
def test_entity_label_examples_rejects_invalid_shapes(examples: object) -> None:
    with pytest.raises(ValidationError):
        Detect(entity_label_examples=examples)  # type: ignore[arg-type]


def test_entity_label_examples_explicit_label_set_is_strict() -> None:
    with pytest.raises(ValidationError, match="outside the active label set"):
        Detect(
            entity_labels=["email"],
            entity_label_examples={"vendor_api_key": ["acme_live_abc123"]},
        )


def test_entity_label_examples_default_label_must_belong_to_explicit_set() -> None:
    with pytest.raises(ValidationError, match="outside the active label set"):
        Detect(
            entity_labels=["email"],
            entity_label_examples={"api_key": ["sk-ant-api03-abc123"]},
        )


def test_entity_label_examples_non_default_label_requires_explicit_membership() -> None:
    with pytest.raises(ValidationError, match="non-default labels require an explicit entity_labels set"):
        Detect(entity_label_examples={"vendor_api_key": ["acme_live_abc123"]})


def test_entity_label_examples_exclusion_wins_over_explicit_mismatch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        detect = Detect(
            entity_labels=["email"],
            excluded_entity_labels=["vendor_api_key"],
            entity_label_examples={"vendor_api_key": ["acme_live_abc123"]},
        )

    assert detect.entity_labels == ["email"]
    assert detect.entity_label_examples == {"vendor_api_key": ["acme_live_abc123"]}
    assert "vendor_api_key" not in caplog.text
    assert "ignored (1 labels)" in caplog.text
    assert "acme_live_abc123" not in caplog.text


def test_entity_label_examples_for_non_default_label_survive_all_default_exclusions() -> None:
    detect = Detect(
        entity_labels=[*DEFAULT_ENTITY_LABELS, "vendor_api_key"],
        excluded_entity_labels=list(DEFAULT_ENTITY_LABELS),
        entity_label_examples={"vendor_api_key": ["acme_live_abc123"]},
    )

    assert detect.entity_labels is not None
    assert detect.entity_label_examples == {"vendor_api_key": ["acme_live_abc123"]}


def test_entity_label_examples_excluding_all_defaults_and_non_default_label_raises() -> None:
    with pytest.raises(ValidationError, match="empty effective detection set"):
        Detect(
            excluded_entity_labels=[*DEFAULT_ENTITY_LABELS, "vendor_api_key"],
            entity_label_examples={"vendor_api_key": ["acme_live_abc123"]},
        )


def test_entity_label_examples_copies_caller_owned_lists_and_round_trips() -> None:
    caller_examples = ["acme_live_abc123"]
    detect = Detect(
        entity_labels=["vendor_api_key"],
        entity_label_examples={"vendor_api_key": caller_examples},
    )
    caller_examples.append("mutated")

    restored = Detect.model_validate_json(detect.model_dump_json())

    assert detect.entity_label_examples == {"vendor_api_key": ["acme_live_abc123"]}
    assert restored.entity_label_examples == detect.entity_label_examples


def test_entity_label_examples_validation_error_hides_example_values() -> None:
    secret = "real-production-secret"
    with pytest.raises(ValidationError) as exc_info:
        AnonymizerConfig(
            detect={"entity_label_examples": {"api_key": [secret, ""]}},
            replace=Redact(),
        )

    assert secret not in str(exc_info.value)


def test_entity_label_examples_are_hidden_from_config_repr() -> None:
    secret = "real-production-secret"
    detect = Detect(
        entity_labels=["vendor_api_key"],
        entity_label_examples={"vendor_api_key": [secret]},
    )

    assert secret not in repr(detect)
    assert "entity_label_examples" not in repr(detect)


def test_both_modes_set_exits() -> None:
    """Setting both replace and rewrite on AnonymizerConfig violates the model_validator."""
    with pytest.raises(ValidationError):
        AnonymizerConfig(replace=Redact(), rewrite=Rewrite())


def test_detect_validator_defaults() -> None:
    config = AnonymizerConfig(replace=Redact())
    assert config.detect.validator == LLMValidator(max_entities_per_call=100, excerpt_window_chars=500)
    assert config.detect.resolve().validator == config.detect.validator


def test_detect_validator_accepts_overrides() -> None:
    config = AnonymizerConfig(
        detect={"validator": {"kind": "llm", "max_entities_per_call": 25, "excerpt_window_chars": 1000}},
        replace=Redact(),
    )
    assert config.detect.validator == LLMValidator(max_entities_per_call=25, excerpt_window_chars=1000)


@pytest.mark.parametrize("kind", ["LLM", None])
def test_detect_validator_kind_is_case_insensitive_and_optional(kind: str | None) -> None:
    validator = {"max_entities_per_call": 50} if kind is None else {"kind": kind, "max_entities_per_call": 50}
    assert Detect.model_validate({"validator": validator}).validator == LLMValidator(max_entities_per_call=50)


def test_detect_validator_rejects_an_unknown_kind() -> None:
    with pytest.raises(ValidationError, match="does not match any of the expected tags"):
        Detect.model_validate({"validator": {"kind": "regex"}})


@pytest.mark.parametrize("field", ["max_entities_per_call", "excerpt_window_chars"])
def test_detect_validator_fields_must_be_positive(field: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        AnonymizerConfig(detect={"validator": {field: 0}}, replace=Redact())
    assert exc_info.value.errors()[0]["loc"] == ("detect", "validator", "llm", field)


@pytest.mark.parametrize("field", ["validation_max_entities_per_call", "validation_excerpt_window_chars"])
def test_detect_removed_validation_fields_name_the_validator(field: str) -> None:
    with pytest.raises(ValidationError, match=r"validator=LLMValidator\(\.\.\.\)"):
        Detect.model_validate({field: 5})
    with pytest.raises(ValidationError, match=r"validator=LLMValidator\(\.\.\.\)"):
        AnonymizerConfig.model_validate({"detect": {field: 5}, "replace": {"kind": "redact"}})


# ── excluded_entity_labels ────────────────────────────────────────────────────


def test_excluded_entity_labels_defaults_to_none() -> None:
    config = AnonymizerConfig(replace=Redact())
    assert config.detect.excluded_entity_labels is None


def test_excluded_entity_labels_accepts_list() -> None:
    config = AnonymizerConfig(detect={"excluded_entity_labels": ["EMAIL", "city"]}, replace=Redact())
    assert config.detect.excluded_entity_labels is not None
    assert set(config.detect.excluded_entity_labels) == {"email", "city"}


def test_excluded_entity_labels_strips_whitespace_and_lowercases() -> None:
    config = AnonymizerConfig(detect={"excluded_entity_labels": ["  FIRST_NAME ", "Email"]}, replace=Redact())
    assert config.detect.excluded_entity_labels is not None
    assert "first_name" in config.detect.excluded_entity_labels
    assert "email" in config.detect.excluded_entity_labels


def test_excluded_entity_labels_deduplicates(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        config = AnonymizerConfig(detect={"excluded_entity_labels": ["email", "email"]}, replace=Redact())
    assert config.detect.excluded_entity_labels == ["email"]
    assert "duplicates" in caplog.text


def test_excluded_entity_labels_empty_list_raises() -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        AnonymizerConfig(detect={"excluded_entity_labels": []}, replace=Redact())


def test_excluded_entity_labels_whitespace_only_raises() -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        AnonymizerConfig(detect={"excluded_entity_labels": ["  ", ""]}, replace=Redact())


def test_excluded_entity_labels_overlap_with_entity_labels_warns(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        config = AnonymizerConfig(
            detect={"entity_labels": ["email", "city"], "excluded_entity_labels": ["email"]},
            replace=Redact(),
        )
    assert config.detect.entity_labels == ["city", "email"]
    assert config.detect.excluded_entity_labels == ["email"]
    assert "email" not in caplog.text
    assert "share 1 labels" in caplog.text
    assert "will never be detected" in caplog.text


def test_excluded_entity_labels_no_overlap_does_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        AnonymizerConfig(
            detect={"entity_labels": ["email", "city"], "excluded_entity_labels": ["first_name"]},
            replace=Redact(),
        )
    assert "will never be detected" not in caplog.text


def test_excluded_entity_labels_overlap_warning_only_fires_when_allowlist_explicit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No warning when entity_labels=None (defaults) even if exclusions are set."""
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        AnonymizerConfig(
            detect={"excluded_entity_labels": ["email"]},
            replace=Redact(),
        )
    assert "will never be detected" not in caplog.text


def test_excluded_entity_labels_covering_all_defaults_raises() -> None:
    """entity_labels=None falls back to DEFAULT_ENTITY_LABELS; excluding all of it must also raise."""
    with pytest.raises(ValidationError, match="entirely overlaps DEFAULT_ENTITY_LABELS"):
        AnonymizerConfig(
            detect={"excluded_entity_labels": list(DEFAULT_ENTITY_LABELS)},
            replace=Redact(),
        )


def test_enabled_custom_rule_keeps_default_scope_nonempty_when_all_defaults_are_excluded() -> None:
    config = AnonymizerConfig(
        detect={
            "excluded_entity_labels": list(DEFAULT_ENTITY_LABELS),
            "regex_rules": [{"label": "support_case", "pattern": r"CASE-[0-9]+"}],
        },
        replace=Redact(),
    )

    assert config.detect.entity_labels is None


def test_disabled_custom_rule_does_not_keep_default_scope_nonempty_when_all_defaults_are_excluded() -> None:
    with pytest.raises(ValidationError, match="empty effective detection set"):
        AnonymizerConfig(
            detect={
                "excluded_entity_labels": list(DEFAULT_ENTITY_LABELS),
                "regex_rules": [{"label": "support_case", "pattern": r"CASE-[0-9]+", "enabled": False}],
            },
            replace=Redact(),
        )


def test_disabled_custom_rule_does_not_require_an_explicit_entity_label() -> None:
    config = Detect(
        entity_labels=["email"],
        regex_rules=[RegexRule(label="support_case", pattern=r"CASE-[0-9]+", enabled=False)],
    )

    assert config.entity_labels == ["email"]


def test_excluded_entity_labels_partial_default_coverage_does_not_raise() -> None:
    """Excluding some — but not all — default labels is the documented common case."""
    config = AnonymizerConfig(
        detect={"excluded_entity_labels": ["occupation", "gender"]},
        replace=Redact(),
    )
    assert config.detect.excluded_entity_labels == ["gender", "occupation"]


def test_excluded_entity_labels_fully_overlapping_entity_labels_raises() -> None:
    with pytest.raises(ValidationError, match="entirely overlaps"):
        AnonymizerConfig(
            detect={"entity_labels": ["email", "city"], "excluded_entity_labels": ["email", "city"]},
            replace=Redact(),
        )


def test_excluded_entity_labels_superset_of_entity_labels_raises() -> None:
    """excluded_entity_labels covering entity_labels plus extra labels still empties the set."""
    with pytest.raises(ValidationError, match="entirely overlaps"):
        AnonymizerConfig(
            detect={
                "entity_labels": ["email", "city"],
                "excluded_entity_labels": ["email", "city", "bank_account"],
            },
            replace=Redact(),
        )


def test_entity_labels_superset_of_excluded_entity_labels_only_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """entity_labels covering excluded_entity_labels plus extra labels still detects something."""
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        config = AnonymizerConfig(
            detect={
                "entity_labels": ["email", "city", "bank_account"],
                "excluded_entity_labels": ["email", "city"],
            },
            replace=Redact(),
        )
    assert config.detect.entity_labels == ["bank_account", "city", "email"]
    assert "will never be detected" in caplog.text


def test_detect_enables_builtin_regexes_by_default() -> None:
    assert Detect().builtin_regexes is True


def test_regex_rule_defaults_to_llm_validation() -> None:
    rule = RegexRule(label="CASE_ID", pattern=r"CASE-[0-9]{8}")

    assert rule.label == "case_id"
    assert rule.validate_matches_with_llm is True
    assert rule.detect_additional_matches is True


def test_regex_rule_uses_canonical_unicode_label_identity() -> None:
    assert RegexRule(label=" Straße ", pattern=r"ABC").label == "strasse"


def test_regex_rule_accepts_direct_validator_callable() -> None:
    def validate(candidate: RegexCandidate) -> bool:
        return candidate.value != "CASE-00000000"

    rule = RegexRule(label="case_id", pattern=r"CASE-[0-9]{8}", validator=validate)

    assert rule.validator is validate


def test_regex_rule_rejects_async_validator_function() -> None:
    async def validate(candidate: RegexCandidate) -> bool:
        return bool(candidate.value)

    with pytest.raises(ValidationError, match="validators must be synchronous"):
        RegexRule(label="case_id", pattern=r"CASE-[0-9]{8}", validator=validate)


def test_regex_rule_rejects_async_callable_validator() -> None:
    class AsyncValidator:
        async def __call__(self, candidate: RegexCandidate) -> bool:
            return bool(candidate.value)

    with pytest.raises(ValidationError, match="validators must be synchronous"):
        RegexRule(label="case_id", pattern=r"CASE-[0-9]{8}", validator=AsyncValidator())


def test_regex_rule_rejects_invalid_and_zero_width_patterns() -> None:
    with pytest.raises(ValidationError, match="Invalid regex pattern"):
        RegexRule(label="case_id", pattern="[")
    for pattern in (
        ".*",
        "(?=CASE)",
        "(?<=A)",
        r"(?<=Z{20})",
        r"CASE-[0-9]+|(?=Z{20})",
        r"(?=Z{20})(?:CASE)?",
    ):
        with pytest.raises(ValidationError, match="must not produce zero-width matches"):
            RegexRule(label="case_id", pattern=pattern)


@pytest.mark.parametrize(
    ("pattern", "message"),
    [
        ("SECRET-4111-(1111", "Invalid regex pattern: missing ) at position 17."),
        (r"SECRET-4111\q", "Invalid regex pattern: bad escape at position 13."),
        ("(?:SECRET-4111)?", "Regex pattern must not produce zero-width matches."),
    ],
)
def test_regex_rule_errors_do_not_quote_the_pattern(pattern: str, message: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        RegexRule(label="case_id", pattern=pattern)
    assert [error["msg"] for error in exc_info.value.errors()] == [f"Value error, {message}"]


@pytest.mark.parametrize(
    "build",
    [
        lambda pattern: RegexRule(label="case_id", pattern=pattern),
        lambda pattern: Detect(regex_rules=[{"label": "case_id", "pattern": pattern}]),
    ],
    ids=["RegexRule", "Detect"],
)
@pytest.mark.parametrize("pattern", ["SECRET-MARKER-7731-(", r"SECRET-MARKER-7731\q", "(?:SECRET-MARKER-7731)?"])
def test_a_refused_pattern_never_appears_in_the_error(build: Callable[[str], object], pattern: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        build(pattern)
    assert "SECRET-MARKER-7731" not in str(exc_info.value)


def test_builtin_regex_error_does_not_quote_the_label() -> None:
    with pytest.raises(ValidationError) as exc_info:
        BuiltinRegex(label="patient_mrn")
    assert "patient_mrn" not in exc_info.value.errors(include_input=False)[0]["msg"]


@pytest.mark.parametrize(
    "pattern",
    [
        r"CASE\K",
        r"CASE(?:\K)",
        r"(?:CASE(?:\K))",
        r"(?=A\K)A",
        r"(?=AB\K)A",
        r"(?<=A\K)B",
        r"(?!A\K)B",
        r"(?<!A\K)B",
        r"(?(?=A\K)A|B)",
    ],
)
def test_regex_rule_rejects_match_reset_anywhere(pattern: str) -> None:
    with pytest.raises(ValidationError, match=r"unsupported match reset \\K"):
        RegexRule(label="case_id", pattern=pattern)


def test_regex_rule_allows_escaped_literal_backslash_k() -> None:
    rule = RegexRule(label="case_id", pattern=r"CASE\\K")

    assert rule.pattern == r"CASE\\K"


def test_regex_rule_allows_consuming_lookarounds() -> None:
    lookahead = RegexRule(label="case_id", pattern=r"(?=CASE-[0-9]+)CASE-[0-9]+")
    lookbehind = RegexRule(label="case_id", pattern=r"(?<=CASE-)[0-9]+")

    assert lookahead.pattern == r"(?=CASE-[0-9]+)CASE-[0-9]+"
    assert lookbehind.pattern == r"(?<=CASE-)[0-9]+"


@pytest.mark.parametrize(
    "pattern", [r"(?b)(?:abc){e<=1}", r"x|(?:abc){e<=1}", r"(?=(?:abc){e<=1})abc", r"(?:abc){d<=3}"]
)
def test_regex_rule_rejects_fuzzy_syntax_explicitly(pattern: str) -> None:
    with pytest.raises(ValidationError, match="unsupported fuzzy matching"):
        RegexRule(label="token", pattern=pattern)


def test_regex_rule_allows_best_match_flag_without_fuzzy_group() -> None:
    assert RegexRule(label="token", pattern=r"(?b)abc").pattern == r"(?b)abc"


@pytest.mark.parametrize(
    ("valid", "reason"), [("false", None), (0, None), (1, None), (None, None), (True, 123), (False, [])]
)
def test_regex_validation_result_rejects_nonconforming_fields(valid: Any, reason: Any) -> None:
    with pytest.raises(TypeError, match=r"RegexValidationResult\.(valid|reason)"):
        RegexValidationResult(valid=valid, reason=reason)


def test_regex_rule_width_analysis_supports_regex_dialect_and_inline_flags() -> None:
    unicode_rule = RegexRule(label="unicode_word", pattern=r"\p{L}+")
    insensitive_rule = RegexRule(label="case_id", pattern=r"(?i)case-[0-9]+")

    assert unicode_rule.pattern == r"\p{L}+"
    assert insensitive_rule.pattern == r"(?i)case-[0-9]+"


def test_direct_callable_validator_cannot_be_serialized_to_json() -> None:
    def validate(candidate: RegexCandidate) -> bool:
        return bool(candidate.value)

    rule = RegexRule(label="case_id", pattern=r"CASE-[0-9]+", validator=validate)

    assert rule.model_dump()["validator"] is validate
    with pytest.raises(ValueError, match="in-process only and cannot be serialized to JSON"):
        rule.model_dump_json()


def test_registered_validator_name_round_trips_through_json() -> None:
    rule = RegexRule(label="case_id", pattern=r"CASE-[0-9]+", validator="acme.case-id.v1")
    restored_rule = RegexRule.model_validate_json(rule.model_dump_json())
    detect = Detect(entity_labels=["case_id"], regex_rules=[rule])
    restored_detect = Detect.model_validate_json(detect.model_dump_json())

    assert restored_rule == rule
    assert restored_detect == detect


def test_detect_rejects_custom_rule_missing_from_explicit_labels() -> None:
    with pytest.raises(ValidationError, match="missing from explicit entity_labels"):
        Detect(
            entity_labels=["email"],
            regex_rules=[RegexRule(label="case_id", pattern=r"CASE-[0-9]{8}")],
        )


def test_detect_accepts_builtin_regex_llm_override() -> None:
    detect = Detect(regex_rules=[BuiltinRegex(label="credit_debit_card", validate_matches_with_llm=False)])

    rule = detect.regex_rules[0]
    assert isinstance(rule, BuiltinRegex)
    assert rule.enabled is True
    assert rule.validate_matches_with_llm is False
    assert rule.detect_additional_matches is True


def test_detect_accepts_builtin_regex_enabled_override() -> None:
    detect = Detect(regex_rules=[BuiltinRegex(label="email", enabled=False)])

    rule = detect.regex_rules[0]
    assert isinstance(rule, BuiltinRegex)
    assert rule.enabled is False
    assert rule.validate_matches_with_llm is True
    assert rule.detect_additional_matches is True


@pytest.mark.parametrize(
    "rule",
    [
        BuiltinRegex(label="email", validate_matches_with_llm=False, detect_additional_matches=False),
        RegexRule(
            label="support_case",
            pattern=r"CASE-[0-9]+",
            validate_matches_with_llm=False,
            detect_additional_matches=False,
        ),
    ],
)
def test_rule_can_disable_llm_validation_and_additional_detection(rule: BuiltinRegex | RegexRule) -> None:
    assert rule.validate_matches_with_llm is False
    assert rule.detect_additional_matches is False


@pytest.mark.parametrize(
    ("validate_matches_with_llm", "detect_additional_matches"),
    [(True, True), (False, True), (True, False), (False, False)],
)
def test_regex_rule_supports_all_validation_and_detection_combinations(
    validate_matches_with_llm: bool,
    detect_additional_matches: bool,
) -> None:
    rule = RegexRule(
        label="support_case",
        pattern=r"CASE-[0-9]+",
        validate_matches_with_llm=validate_matches_with_llm,
        detect_additional_matches=detect_additional_matches,
    )

    restored = RegexRule.model_validate_json(rule.model_dump_json())

    assert restored.validate_matches_with_llm is validate_matches_with_llm
    assert restored.detect_additional_matches is detect_additional_matches


def test_enabled_rules_sharing_a_label_must_agree_on_additional_detection() -> None:
    with pytest.raises(ValidationError, match="must use the same detect_additional_matches value"):
        Detect(
            entity_labels=["support_case"],
            regex_rules=[
                RegexRule(label="support_case", pattern=r"CASE-[0-9]+", detect_additional_matches=False),
                RegexRule(label="support_case", pattern=r"SUP-[0-9]+"),
            ],
        )


def test_equivalent_unicode_labels_must_agree_on_additional_detection() -> None:
    with pytest.raises(ValidationError, match="must use the same detect_additional_matches value"):
        Detect(
            entity_labels=["straße"],
            regex_rules=[
                RegexRule(label="straße", pattern=r"ABC", detect_additional_matches=False),
                RegexRule(label="STRASSE", pattern=r"DEF"),
            ],
        )


@pytest.mark.parametrize("entity_labels", [None, ["Straße"]], ids=["implicit", "explicit"])
def test_equivalent_unicode_custom_rule_labels_share_effective_scope(entity_labels: list[str] | None) -> None:
    config = Detect(
        entity_labels=entity_labels,
        regex_rules=[
            RegexRule(label="straße", pattern=r"ABC"),
            RegexRule(label="STRASSE", pattern=r"DEF"),
        ],
    )

    effective = resolve_effective_detection_labels(
        config.entity_labels,
        regex_rules=config.regex_rules,
        excluded_entity_labels=config.excluded_entity_labels,
    )

    assert effective.count("strasse") == 1
    assert [rule.label for rule in config.regex_rules] == ["strasse", "strasse"]

    restored = Detect.model_validate_json(config.model_dump_json())
    assert restored.entity_labels == config.entity_labels
    assert [rule.label for rule in restored.regex_rules] == ["strasse", "strasse"]


def test_equivalent_unicode_exclusion_removes_custom_rule_scope() -> None:
    config = Detect(
        excluded_entity_labels=["STRASSE"],
        regex_rules=[RegexRule(label="straße", pattern=r"ABC")],
    )

    effective = resolve_effective_detection_labels(
        config.entity_labels,
        regex_rules=config.regex_rules,
        excluded_entity_labels=config.excluded_entity_labels,
    )

    assert "strasse" not in effective


def test_llm_validation_settings_can_differ_for_one_label() -> None:
    config = Detect(
        entity_labels=["support_case"],
        regex_rules=[
            RegexRule(label="support_case", pattern=r"CASE-[0-9]+", validate_matches_with_llm=False),
            RegexRule(label="support_case", pattern=r"SUP-[0-9]+", validate_matches_with_llm=True),
        ],
    )

    assert [rule.validate_matches_with_llm for rule in config.regex_rules] == [False, True]


def test_disabled_rule_does_not_create_additional_detection_conflict() -> None:
    config = Detect(
        entity_labels=["support_case"],
        regex_rules=[
            RegexRule(label="support_case", pattern=r"CASE-[0-9]+", detect_additional_matches=False),
            RegexRule(label="support_case", pattern=r"SUP-[0-9]+", enabled=False),
        ],
    )

    assert config.regex_rules[0].detect_additional_matches is False


def test_globally_disabled_builtin_does_not_create_additional_detection_conflict() -> None:
    config = Detect(
        builtin_regexes=False,
        entity_labels=["email"],
        regex_rules=[
            BuiltinRegex(label="email", detect_additional_matches=False),
            RegexRule(label="email", pattern=r"internal:[a-z]+"),
        ],
    )

    assert config.builtin_regexes is False


def test_detect_rejects_duplicate_builtin_regex_entries() -> None:
    with pytest.raises(ValidationError, match="duplicate built-in labels"):
        Detect(
            regex_rules=[
                BuiltinRegex(label="email", enabled=False),
                BuiltinRegex(label="email", validate_matches_with_llm=False),
            ]
        )


def test_detect_parses_builtin_and_custom_rules_from_serialized_config() -> None:
    original = Detect(
        regex_rules=[
            BuiltinRegex(label="email", enabled=False),
            RegexRule(label="support_case", pattern=r"CASE-\d+"),
        ]
    )

    restored = Detect.model_validate_json(original.model_dump_json())

    assert isinstance(restored.regex_rules[0], BuiltinRegex)
    assert isinstance(restored.regex_rules[1], RegexRule)
    assert restored == original


@pytest.mark.parametrize(
    "rule",
    [
        {"label": "email", "pattern": "("},
        {"label": "email", "pattern": r"internal-[0-9]+", "validator": 123},
    ],
)
def test_detect_rejects_malformed_custom_rule_dict_instead_of_falling_back_to_builtin(
    rule: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        Detect.model_validate({"regex_rules": [rule]})


@pytest.mark.parametrize(
    "payload",
    [
        '{"regex_rules":[{"label":"email","pattern":"("}]}',
        '{"regex_rules":[{"label":"email","pattern":"internal-[0-9]+","validator":123}]}',
    ],
)
def test_detect_rejects_malformed_custom_rule_json_instead_of_falling_back_to_builtin(payload: str) -> None:
    with pytest.raises(ValidationError):
        Detect.model_validate_json(payload)


def test_builtin_regex_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        BuiltinRegex.model_validate({"label": "email", "pattern": r"custom-pattern"})


def test_regex_rule_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RegexRule.model_validate({"label": "email", "pattern": r"custom-pattern", "unexpected": True})


def test_builtin_regex_rejects_unknown_label() -> None:
    with pytest.raises(ValidationError, match="Unsupported built-in regex label"):
        BuiltinRegex(label="support_case")


@pytest.mark.parametrize(
    ("kind", "expected_type"),
    [("annotate", Annotate), ("redact", Redact), ("hash", Hash), ("substitute", Substitute)],
)
def test_replace_dict_resolves_by_kind(kind: str, expected_type: type) -> None:
    extra = {"key": "s3cr3t"} if kind == "hash" else {}
    config = AnonymizerConfig.model_validate({"replace": {"kind": kind, **extra}})
    assert type(config.replace) is expected_type


def test_replace_dict_kind_is_case_insensitive() -> None:
    config = AnonymizerConfig.model_validate({"replace": {"kind": "Redact", "format_template": "[X]"}})
    assert config.replace == Redact(format_template="[X]")


def test_replace_instance_needs_no_explicit_kind() -> None:
    config = AnonymizerConfig(replace=Hash(key="s3cr3t", digest_length=8))
    assert isinstance(config.replace, Hash)
    assert config.replace.kind == "hash"


@pytest.mark.parametrize("replace", [{"format_template": "[X]"}, {"kind": "scramble"}, {"kind": 1}])
def test_replace_dict_without_valid_kind_raises_validation_error(replace: dict) -> None:
    with pytest.raises(ValidationError):
        AnonymizerConfig.model_validate({"replace": replace})


def test_replace_instance_kind_cannot_be_overridden() -> None:
    with pytest.raises(ValidationError):
        Redact.model_validate({"kind": "hash"})


# A keyed Hash does not round-trip: its key is masked (see the masked-placeholder test).
@pytest.mark.parametrize("replace", [Annotate(), Redact(), Substitute(instructions="Keep it short.")])
def test_replace_config_round_trips_through_json(replace: Annotate | Redact | Substitute) -> None:
    config = AnonymizerConfig(replace=replace)
    assert AnonymizerConfig.model_validate_json(config.model_dump_json()) == config


def test_replace_json_schema_declares_kind_discriminator() -> None:
    replace_schema = AnonymizerConfig.model_json_schema()["properties"]["replace"]["anyOf"][0]
    assert replace_schema["discriminator"]["propertyName"] == "kind"
    assert set(replace_schema["discriminator"]["mapping"]) == {"annotate", "redact", "hash", "substitute"}


# ── frozen models and derived values ──────────────────────────────────────────


_FROZEN_FIELDS: list[tuple[Any, str, Any]] = [
    (AnonymizerConfig(replace=Redact()), "emit_telemetry", False),
    (AnonymizerConfig(replace=Redact()), "detect", Detect()),
    (Detect(), "gliner_threshold", 0.5),
    (Detect(), "entity_labels", ["first_name"]),
    (Rewrite(), "privacy_goal", None),
    (Rewrite(), "max_repair_iterations", 1),
    (PrivacyGoal(), "protect", "Something else entirely"),
    (Substitute(), "instructions", "x"),
    (Redact(), "format_template", "[{label}]"),
    (Annotate(), "format_template", "<{text}|{label}>"),
    (Hash(key="s3cr3t"), "digest_length", 8),
    (RegexLimits(), "max_matches_per_rule", 7),
    (BuiltinRegex(label="email"), "enabled", False),
    (RegexRule(label="case_id", pattern=r"CASE-\d+"), "label", "other"),
    (
        DetectionScope(effective_labels=(), allowed_labels=None, excluded_labels=(), gliner_threshold=0.3),
        "gliner_threshold",
        0.5,
    ),
]


@pytest.mark.parametrize(("model", "field", "value"), _FROZEN_FIELDS)
def test_config_models_reject_field_assignment(model: Any, field: str, value: Any) -> None:
    with pytest.raises(ValidationError, match="frozen"):
        setattr(model, field, value)


@pytest.mark.parametrize(("model", "field", "_value"), _FROZEN_FIELDS)
def test_frozen_assignment_error_does_not_echo_the_value(model: Any, field: str, _value: Any) -> None:
    with pytest.raises(ValidationError) as excinfo:
        setattr(model, field, "SECRET-VALUE John Smith 555-1234")
    assert "SECRET-VALUE" not in str(excinfo.value)


def test_frozen_assignment_is_a_type_error() -> None:
    config = AnonymizerConfig(replace=Redact())
    with pytest.raises(ValidationError):
        config.detect.gliner_threshold = 0.5  # ty: ignore[invalid-assignment]


_PICKLED: list[Any] = [
    AnonymizerConfig(
        detect=Detect(
            entity_labels=["first_name", "email", "vendor_key"],
            entity_label_examples={"vendor_key": ["acme_live_1"]},
            excluded_entity_labels=["email"],
            gliner_threshold=0.4,
        ),
        replace=Redact(),
    ),
    AnonymizerConfig(
        rewrite=Rewrite(
            privacy_goal=PrivacyGoal(protect="Names and street addresses", preserve="Clinical meaning of the note"),
            risk_tolerance=RiskTolerance.minimal,
        )
    ),
    Substitute(instructions="Keep it short"),
    Redact(),
    Annotate(),
    Hash(key="s3cr3t", digest_length=8),
    PrivacyGoal(),
]


@pytest.mark.parametrize("original", _PICKLED, ids=lambda m: type(m).__name__)
def test_frozen_config_models_pickle_round_trip(original: Any) -> None:
    restored = pickle.loads(pickle.dumps(original))
    assert type(restored) is type(original)
    assert restored == original
    field = next(iter(type(original).model_fields))
    with pytest.raises(ValidationError, match="frozen"):
        setattr(restored, field, getattr(restored, field))
    if isinstance(original, AnonymizerConfig):
        assert restored.detect.resolve() == original.detect.resolve()


def test_rewrite_none_goal_yields_the_default() -> None:
    assert Rewrite(privacy_goal=None).privacy_goal == PrivacyGoal()
    assert Rewrite.model_validate({"privacy_goal": None}).privacy_goal == PrivacyGoal()

    def _protect(rewrite: Rewrite) -> str:
        return rewrite.privacy_goal.protect

    assert _protect(Rewrite()) == PrivacyGoal().protect


# ── unknown keys ──────────────────────────────────────────────────────────────

_REMOTE_SOURCE = "https://example.invalid/data.csv"
_GOAL = {"protect": "Names and street addresses", "preserve": "Clinical meaning of the note"}

_UNKNOWN_KEY_CASES: list[tuple[Any, dict[str, Any], str]] = [
    (AnonymizerConfig, {"replace": {"kind": "redact"}}, "AnonymizerConfig"),
    (Detect, {}, "Detect"),
    (Rewrite, {}, "Rewrite"),
    (PrivacyGoal, dict(_GOAL), "PrivacyGoal"),
    (Substitute, {}, "Substitute"),
    (Redact, {}, "Redact"),
    (Annotate, {}, "Annotate"),
    (Hash, {"key": "s3cr3t"}, "Hash"),
    (EvaluateConfig, {}, "EvaluateConfig"),
    (AnonymizerInput, {"source": _REMOTE_SOURCE}, "AnonymizerInput"),
    (TextRecordsInput, {"records": [{"id": "r1", "text": "Alice"}]}, "TextRecordsInput"),
]


@pytest.mark.parametrize(("model", "data", "title"), _UNKNOWN_KEY_CASES, ids=lambda v: v if isinstance(v, str) else "")
def test_config_models_reject_unknown_keys_naming_key_and_model(model: Any, data: dict[str, Any], title: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        model.model_validate({**data, "unknown_knob": "SECRET-VALUE"})
    message = str(excinfo.value)
    assert f"validation error for {title}" in message
    assert "unknown_knob" in message
    assert "extra_forbidden" in message
    assert "SECRET-VALUE" not in message


def test_text_record_drops_extra_keys() -> None:
    record = TextRecord.model_validate({"id": "r1", "text": "Alice", "source": "crm"})
    assert record.model_dump() == {"id": "r1", "text": "Alice"}


@pytest.mark.parametrize(
    "data",
    [
        {"rewrite": {"unknown_knob": "SECRET-VALUE"}},
        {"replace": {"kind": "hash", "key": "s3cr3t", "unknown_knob": "SECRET-VALUE"}},
        {"replace": {"kind": "redact"}, "detect": {"unknown_knob": "SECRET-VALUE"}},
        {"rewrite": {"privacy_goal": {**_GOAL, "unknown_knob": "SECRET-VALUE"}}},
    ],
)
def test_nested_unknown_keys_are_rejected_with_their_path(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match=r"unknown_knob") as excinfo:
        AnonymizerConfig.model_validate(data)
    assert "SECRET-VALUE" not in str(excinfo.value)


@pytest.mark.parametrize("name", ["detector", "detector_offset_unit", "detector_labels", "detector_labels_fixed"])
def test_detector_declaration_keys_are_unknown_keys(name: str) -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        AnonymizerConfig.model_validate({"replace": {"kind": "redact"}, "detect": {name: None}})


_CASE_ID_RULE = RegexRule(label="case_id", pattern=r"CASE-\d+")


@pytest.mark.parametrize(
    "detect",
    [
        Detect(),
        Detect(entity_labels=["last_name", "first_name", "email"]),
        Detect(excluded_entity_labels=["ssn", "email"]),
        Detect(regex_rules=[_CASE_ID_RULE]),
        Detect(regex_rules=[_CASE_ID_RULE], excluded_entity_labels=["ssn"]),
        Detect(entity_labels=["case_id", "first_name"], regex_rules=[_CASE_ID_RULE]),
    ],
)
def test_ordered_labels_are_the_effective_detection_labels(detect: Detect) -> None:
    effective = resolve_effective_detection_labels(
        detect.entity_labels,
        regex_rules=detect.regex_rules,
        excluded_entity_labels=detect.excluded_entity_labels,
    )
    options = detect.resolve()
    assert options.ordered_labels == tuple(effective)
    assert DetectionScope.of(options).effective_labels == tuple(sorted(effective))
    assert set(options.validator_examples) == set(effective)


def test_custom_rule_label_reaches_the_detection_scope() -> None:
    options = Detect(regex_rules=[_CASE_ID_RULE]).resolve()
    assert options.ordered_labels[-1] == "case_id"
    assert "case_id" in DetectionScope.of(options).effective_labels
    assert DetectionScope.of(options).allowed_labels is None
    assert not options.strict_labels


@pytest.mark.parametrize("spelling", ["Key", "KEY", "key "])
def test_a_mis_cased_hash_key_field_is_kept_out_of_the_error(spelling: str) -> None:
    import pickle

    from pydantic import ValidationError

    from anonymizer.config.replace_strategies import Hash as HashStrategy

    secret = "made-up-hash-key-9134"
    for validate in (
        lambda: HashStrategy.model_validate({spelling: secret}),
        lambda: AnonymizerConfig.model_validate_json('{"replace": {"kind": "hash", "%s": "%s"}}' % (spelling, secret)),
    ):
        with pytest.raises(ValidationError) as raised:
            validate()
        error = raised.value
        for shown in (str(error), repr(error), repr(error.errors()), error.json(), repr(pickle.dumps(error))):
            assert secret not in shown
        assert "spelled `key`" in str(error)


def test_augmenter_values_is_unset_by_default_and_resolves_to_protect() -> None:
    detect = Detect()
    assert detect.augmenter_values is None
    assert resolve_augmenter_values(detect) is AugmenterValues.PROTECT
    options = detect.resolve()
    assert options.augmenter_values is AugmenterValues.PROTECT
    assert DetectionScope.of(options).augmenter_values is AugmenterValues.PROTECT


def test_an_explicit_augmenter_values_is_kept_through_the_options_and_the_reported_scope() -> None:
    detect = Detect(augmenter_values="validate")
    assert detect.augmenter_values is AugmenterValues.VALIDATE
    assert resolve_augmenter_values(detect) is AugmenterValues.VALIDATE
    options = detect.resolve()
    assert options.augmenter_values is AugmenterValues.VALIDATE
    assert DetectionScope.of(options).augmenter_values is AugmenterValues.VALIDATE


def test_an_unknown_augmenter_values_setting_is_rejected_at_config_time() -> None:
    with pytest.raises(ValidationError):
        Detect(augmenter_values="keep")
