# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The provenance recorded by adoption and the identity shared with the installed kit."""

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass

PROVENANCE = ".house.toml"
_SCHEMA_1_FIELDS = frozenset({"schema_version", "source_commit", "profile"})
_SCHEMA_FIELDS = {1: _SCHEMA_1_FIELDS, 2: _SCHEMA_1_FIELDS | {"exclusions"}}


def _matching_text(value: object, pattern: str, error: str) -> str:
    if isinstance(value, str) and re.fullmatch(pattern, value):
        return value
    raise ValueError(error)


def _exclusions(value: object) -> tuple[str, ...]:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return tuple(value)
    raise ValueError("exclusions must be a list of strings in schema 2")


@dataclass(frozen=True)
class BaselineIdentity:
    source_commit: str
    profile: str = "public"

    @classmethod
    def from_provenance(cls, record: Mapping[str, object]) -> "BaselineIdentity":
        # New adoptions record a full Git object ID. Older records permit intermediate widths.
        return cls(
            _matching_text(
                record.get("source_commit"),
                r"[0-9a-f]{40,64}",
                "source_commit must contain 40 to 64 lowercase hexadecimal digits",
            ),
            _matching_text(
                record.get("profile", "public"), r"[a-z][a-z0-9-]*", "profile must be a lowercase profile name"
            ),
        )


@dataclass(frozen=True)
class Provenance:
    identity: BaselineIdentity
    exclusions: tuple[str, ...] | None

    @property
    def schema_version(self) -> int:
        return 1 if self.exclusions is None else 2

    @classmethod
    def read(cls, content: bytes) -> "Provenance":
        return cls.decode(tomllib.loads(content.decode()))

    @classmethod
    def decode(cls, record: Mapping[str, object]) -> "Provenance":
        schema = record.get("schema_version")
        if type(schema) is not int or schema not in _SCHEMA_FIELDS:
            raise ValueError("schema_version must be 1 or 2")
        if unknown := record.keys() - _SCHEMA_FIELDS[schema]:
            raise ValueError(f"unknown fields: {', '.join(sorted(unknown))}")
        return cls(
            BaselineIdentity.from_provenance(record),
            _exclusions(record.get("exclusions")) if schema == 2 else None,
        )
