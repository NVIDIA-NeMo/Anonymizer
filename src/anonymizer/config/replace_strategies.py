# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from string import Formatter
from typing import Annotated, Any, Literal

import cyclopts
from pydantic import (
    BeforeValidator,
    ConfigDict,
    Field,
    SecretStr,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from anonymizer.config.base import FrozenConfig
from anonymizer.folds import label_key, value_key


def _normalize_replace_kind(value: Any) -> Any:
    """Lowercase the ``kind`` key of dict input so ``{"kind": "Redact"}`` is accepted.

    Input that will not reach ``Hash`` has any ``key`` masked, and a list or other collection is replaced by its type
    name: a union or discriminator error carries its whole input, so either would otherwise echo a Hash key.
    """
    if isinstance(value, dict):
        kind = value.get("kind")
        if isinstance(kind, str):
            value = {**value, "kind": kind.lower()}
        if value.get("kind") != "hash" and "key" in value:
            value = {**value, "key": "**********"}
        return value
    if isinstance(value, (list, tuple, set, frozenset)):
        return f"<{type(value).__name__}>"
    return value


_NESTED_SPEC_MESSAGE = (
    "format_template must not put a placeholder inside a format spec (such as {label:>{digest}}); use a fixed width"
    " or precision, such as {label:>12}"
)

# A strategy's kind is the CLI subcommand that picks it (``anonymizer run redact``), not a flag.
_KIND_IS_THE_SUBCOMMAND = cyclopts.Parameter(parse=False)


class ReplaceMethodBase(FrozenConfig):
    """Shared configuration for all replacement methods."""

    def _render_template(self, template: str, *, text: str, label: str, **extra: str) -> str:
        return template.format(text=text, label=label, **extra)

    @staticmethod
    def _refuse_nested_specs(value: str) -> None:
        """Refuse a replacement field inside a format spec (``{label:>{digest}}``, ``{label:{text}}``).

        A value placed inside a format spec is read as format instructions: an invalid spec fails at replacement, and
        an excessive width can exhaust memory. Fixed widths and precisions (``{label:>12}``) stay valid.
        """
        if any(spec and "{" in spec for _, _, spec, _ in Formatter().parse(value)):
            raise ValueError(_NESTED_SPEC_MESSAGE)

    @staticmethod
    def _validate_template(
        value: str,
        required_fields: set[str],
        allowed_fields: set[str] | None = None,
    ) -> None:
        fields = {field_name for _, field_name, _, _ in Formatter().parse(value) if field_name}
        allowed = allowed_fields or {"text", "label"}
        unexpected = fields - allowed
        if unexpected:
            invalid = ", ".join(sorted(unexpected))
            raise ValueError(f"template contains unsupported placeholders: {invalid}")
        if not required_fields.issubset(fields):
            missing = ", ".join(sorted(required_fields - fields))
            raise ValueError(f"template is missing required placeholders: {missing}")


@dataclass(frozen=True, repr=False, eq=False)
class _Pool(Mapping[str, tuple[str, ...]]):
    """Keep the frozen strategy hashable and safe to copy, including its candidate order."""

    pairs: tuple[tuple[str, tuple[str, ...]], ...]

    def __iter__(self) -> Iterator[str]:
        return (label for label, _ in self.pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, label: str) -> tuple[str, ...]:
        for name, options in self.pairs:
            if name == label:
                return options
        raise KeyError(label)

    def __hash__(self) -> int:
        return hash(self.pairs)


class Substitute(ReplaceMethodBase):
    """Replace entities with LLM-generated synthetic values."""

    kind: Annotated[Literal["substitute"], _KIND_IS_THE_SUBCOMMAND] = "substitute"
    instructions: str | None = Field(
        default=None,
        description="Additional instructions for the LLM replacement generator, sent as literal text (template syntax is not interpreted).",
    )
    consistency: Literal["record", "session"] = Field(
        default="record",
        description=(
            "'record' gives each value (with its case and whitespace variants, under every label it was detected"
            " with) one substitute within its record; two different values of a record can get the same substitute."
            " 'session' shares by normalized value across the call. A bound mention shares by subject, label and"
            " normalized value. Each call starts a fresh Session. In Python, pass the same stable Session to run"
            " or preview to share it across calls. A substitute equal to a real value of the record, or one the"
            " record's text holds outside every detected entity (folded, as whole words), is replaced by"
            " [SUBSTITUTE_<LABEL>_<n>], in 'record' named for the label of the value's first mention, and so is one"
            " that holds, as a whole word, a value detected in another record of the call that is a name of two or"
            " more words, an email, phone number, ID, address or other direct identifier, a value under a name label"
            " or a label outside the built-in list that has a space-separated part of four or more characters"
            " holding a digit, or a value of two or more words under a label outside the built-in list whose name"
            " ends in 'name'; in 'session', so is a substitute another value already uses. In 'session', a mention"
            " can still get a different substitute where the shared one would clash with another value, or another"
            " value's substitute, in the same record; this can happen to case or whitespace variants."
        ),
    )
    fallback_pool: Annotated[Mapping[str, tuple[str, ...]], cyclopts.Parameter(parse=False)] = Field(
        default=_Pool(()),
        repr=False,
        exclude_if=lambda value: not value,
        description=(
            "Session only. Ordered synthetic alternatives by exact label, tried locally after a refused proposal "
            "before masking. Provide vetted values suitable for the data and the label."
        ),
    )

    @field_validator("fallback_pool", mode="before")
    @classmethod
    def _ordered_pool(cls, value: object) -> object:
        if not isinstance(value, Mapping) or any(
            not isinstance(label, str)
            or not label.strip()
            or label.strip() != label
            or not isinstance(options, (list, tuple))
            or any(not isinstance(option, str) for option in options)
            for label, options in value.items()
        ):
            raise ValueError("Expected labels mapped to ordered lists or tuples of synthetic strings.")
        return value

    @field_validator("fallback_pool")
    @classmethod
    def _validated_pool(cls, value: Mapping[str, tuple[str, ...]], info: ValidationInfo) -> _Pool:
        if value and info.data.get("consistency") != "session":
            raise ValueError("A fallback pool requires session consistency.")
        for options in value.values():
            seen: set[str] = set()
            for option in options:
                key = value_key(option)
                if not key or key in seen or key.startswith("[substitute_") or not option.isprintable():
                    raise ValueError("Expected distinct, printable, nonblank alternatives without substitute markers.")
                seen.add(key)
        return _Pool(tuple(sorted(value.items())))

    @field_serializer("fallback_pool")
    def _dump_pool(self, value: Mapping[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
        return dict(value)


class Redact(ReplaceMethodBase):
    """Replace each entity with a configurable redaction template."""

    kind: Annotated[Literal["redact"], _KIND_IS_THE_SUBCOMMAND] = "redact"
    format_template: str = Field(
        default="[REDACTED_{label}]", description="Nonempty redaction template with optional {label} placeholder."
    )
    normalize_label: bool = Field(default=True, description="Uppercase and clean label before substitution.")

    @field_validator("format_template")
    @classmethod
    def validate_format_template(cls, value: str) -> str:
        cls._refuse_nested_specs(value)
        cls._validate_template(
            value=value,
            required_fields=set(),
            allowed_fields={"label"},
        )
        try:
            rendered = value.format(label="label")
        except (ValueError, IndexError, KeyError) as exc:
            # Python's own text quotes the format spec, which is part of the template.
            raise ValueError(
                f"Invalid redaction template: it does not render for a label ({type(exc).__name__})"
            ) from None
        cls._require_nonempty(rendered, value)
        return value

    @staticmethod
    def _require_nonempty(rendered: str, template: str) -> str:
        if rendered == "":
            raise ValueError("Redaction template must produce a nonempty replacement")
        return rendered

    def replace(self, text: str, label: str) -> str:
        """Apply the redaction template to a single entity occurrence.

        Args:
            text: Original entity text (e.g. ``"Alice"``).
            label: Entity label (e.g. ``"first_name"``).
        """
        normalized_label = _format_label_for_redaction(label) if self.normalize_label else label
        rendered = self._render_template(
            template=self.format_template,
            text=text,
            label=normalized_label,
        )
        return self._require_nonempty(rendered, self.format_template)


class Annotate(ReplaceMethodBase):
    """Tag each entity with a readable label token."""

    kind: Annotated[Literal["annotate"], _KIND_IS_THE_SUBCOMMAND] = "annotate"
    format_template: str = Field(
        default="<{text}, {label}>", description="Template with {text} and {label} placeholders."
    )

    @field_validator("format_template")
    @classmethod
    def validate_format_template(cls, value: str) -> str:
        cls._refuse_nested_specs(value)
        cls._validate_template(
            value=value,
            required_fields={"text", "label"},
            allowed_fields={"text", "label"},
        )
        return value

    def replace(self, text: str, label: str) -> str:
        """Apply the annotation template to a single entity occurrence.

        Args:
            text: Original entity text (e.g. ``"Alice"``).
            label: Entity label (e.g. ``"first_name"``).
        """
        return self._render_template(
            template=self.format_template,
            text=text,
            label=label,
        )


# The environment variable the CLI reads the hash key from. The key has no CLI flag, so it stays out of argv and
# shell history.
HASH_KEY_ENV = "ANONYMIZER_HASH_KEY"

HASH_KEY_REQUIRED_MESSAGE = (
    'Hash requires a secret key: pass Hash(key=...), for example Hash(key=os.environ["ANONYMIZER_HASH_KEY"]) '
    "(the CLI reads ANONYMIZER_HASH_KEY). Unkeyed hashes of low-entropy values are reversible, so there is no "
    "unkeyed mode; use the same key across runs to get the same tokens."
)


class _RejectedKey:
    """Stands in for a rejected key, so the error raised for it carries no key material."""

    def __init__(self, message: str) -> None:
        self.message = message

    def __repr__(self) -> str:
        return "<rejected key>"


_UNENCODABLE_KEY = _RejectedKey("key must be text that encodes as UTF-8")
_NOT_A_STRING_KEY = _RejectedKey("key must be a string")


def names_the_key(name: object) -> bool:
    """Whether a field name is a spelling of Hash's ``key``: any case, with or without surrounding whitespace."""
    return isinstance(name, str) and label_key(name) == "key"


class Hash(ReplaceMethodBase):
    """Replace each entity with a keyed hash token (HMAC-SHA256 of the case- and whitespace-folded text)."""

    # Validation errors would otherwise echo the plaintext key.
    model_config = ConfigDict(hide_input_in_errors=True)

    kind: Annotated[Literal["hash"], _KIND_IS_THE_SUBCOMMAND] = "hash"
    algorithm: Literal["sha256"] = Field(
        default="sha256", description="Hash algorithm. Only 'sha256' is accepted: the digest is always HMAC-SHA256."
    )
    digest_length: int = Field(
        default=12, ge=6, le=64, description="Number of hex characters to keep from the hash digest."
    )
    format_template: str = Field(
        default="<HASH_{label}_{digest}>", description="Template with {digest} required and optional {label}."
    )
    # Required (no default). ``None`` only on a copy made by ``without_key``, which cannot hash.
    key: Annotated[SecretStr | None, cyclopts.Parameter(env_var=HASH_KEY_ENV, parse=False)] = Field(
        description="Required secret key. The digest is HMAC-SHA256 of the case- and whitespace-folded text; "
        "unkeyed digests of low-entropy values are reversible, so there is no unkeyed mode.",
    )

    # Every check below is field-level, or sees input without the key. HiddenInputModel drops the input from every
    # error, but a validator's own message is still text: none of these may quote the key.

    @model_validator(mode="before")
    @classmethod
    def require_key(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        key = data.get("key")
        if key is None:
            # Never raised here: a model-level error carries the whole input, and a mis-cased field holds the key.
            miscased = [name for name in data if names_the_key(name)]
            hint = " The field is spelled `key`." if [n for n in miscased if n != "key"] else ""
            kept = {name: value for name, value in data.items() if name not in miscased}
            return {**kept, "key": _RejectedKey(HASH_KEY_REQUIRED_MESSAGE + hint)}
        secret = key.get_secret_value() if isinstance(key, SecretStr) else key
        # Swap a rejected key for a marker so the error raised for it carries no key material.
        if isinstance(secret, bytes):
            try:
                secret.decode("utf-8")
            except UnicodeDecodeError:
                return {**data, "key": _UNENCODABLE_KEY}
            return data
        if not isinstance(secret, str):
            return {**data, "key": _NOT_A_STRING_KEY}
        try:
            secret.encode("utf-8")
        except UnicodeEncodeError:
            return {**data, "key": _UNENCODABLE_KEY}
        return data

    @field_validator("key", mode="before")
    @classmethod
    def reject_unencodable_key(cls, value: Any) -> Any:
        if isinstance(value, _RejectedKey):
            raise ValueError(value.message)
        return value

    @field_validator("key")
    @classmethod
    def validate_key(cls, value: SecretStr | None) -> SecretStr:
        if value is None:
            raise ValueError(HASH_KEY_REQUIRED_MESSAGE)
        secret = value.get_secret_value()
        if not secret.strip():
            raise ValueError("key must not be empty or whitespace")
        if set(secret) == {"*"}:
            raise ValueError(
                "key is a masked placeholder; a keyed Hash does not survive serialization, so pass the real key"
            )
        return value

    @field_validator("algorithm", mode="before")
    @classmethod
    def validate_algorithm(cls, value: Any) -> Any:
        if value != "sha256":
            raise ValueError("a keyed Hash always uses HMAC-SHA256; leave algorithm at its default 'sha256'")
        return value

    @field_validator("format_template")
    @classmethod
    def validate_format_template(cls, value: str) -> str:
        cls._refuse_nested_specs(value)
        cls._validate_template(
            value=value,
            required_fields={"digest"},
            allowed_fields={"label", "digest"},
        )
        return value

    def replace(self, text: str, label: str) -> str:
        """Apply the hash template to a single entity occurrence.

        Args:
            text: Original entity text (e.g. ``"Alice"``).
            label: Entity label (e.g. ``"first_name"``).
        """
        if self.key is None:
            # Only a result's stored copy has no key (see ``without_key``); it never hashes.
            raise ValueError(HASH_KEY_REQUIRED_MESSAGE)
        # The Session's value fold, so a Substitute slot and a Hash token agree on what one value is.
        folded = value_key(text).encode("utf-8")
        key = self.key.get_secret_value().encode("utf-8")
        digest = hmac.new(key, folded, hashlib.sha256).hexdigest()[: self.digest_length]
        return self._render_template(
            template=self.format_template,
            text=text,
            label=label.upper(),
            digest=digest,
        )

    def without_key(self) -> Hash:
        """A copy with the key removed, for results that keep the strategy. It cannot hash."""
        return self.model_copy(update={"key": None})


ReplaceMethod = Annotated[
    Annotate | Redact | Hash | Substitute,
    Field(discriminator="kind"),
    BeforeValidator(_normalize_replace_kind),
]

LocalReplaceMethod = Annotated[
    Annotate | Redact | Hash,
    Field(discriminator="kind"),
    BeforeValidator(_normalize_replace_kind),
]


def _format_label_for_redaction(label: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", label.strip()).strip("_")
    if cleaned == "":
        return "UNKNOWN"
    return cleaned.upper()
