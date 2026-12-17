# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The schema-1 payload copied with the kit and the file scopes shared with its baseline hook."""

import json
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from . import InputError
from .provenance import BaselineIdentity
from .snapshot import repository_path

RUMDL_DESTINATION = ".rumdl.toml"


@dataclass(frozen=True)
class SpdxScope:
    extensions: tuple[str, ...]
    copyright: str
    license: str

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> "SpdxScope":
        maintenance = _mapping(data, "maintenance")
        return cls(
            _strings(maintenance, "extensions"),
            _text(maintenance, "copyright"),
            _text(maintenance, "license"),
        )


@dataclass(frozen=True)
class WhitespaceScope:
    extensions: tuple[str, ...]
    names: tuple[str, ...]
    exclude: tuple[str, ...]

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> "WhitespaceScope":
        scope = _mapping(data, "whitespace")
        return cls(_strings(scope, "extensions"), _strings(scope, "names"), _strings(scope, "exclude"))


def maintenance_exclusions(data: Mapping[str, Any]) -> tuple[str, ...]:
    """The exclusions every file command observes."""
    return _strings(_mapping(data, "maintenance"), "exclude")


@dataclass(frozen=True)
class FileScopes:
    exclusions: tuple[str, ...]
    spdx: SpdxScope
    whitespace: WhitespaceScope

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> "FileScopes":
        return cls(maintenance_exclusions(data), SpdxScope.decode(data), WhitespaceScope.decode(data))

    def encode(self) -> dict[str, Any]:
        return {
            "maintenance": {
                "extensions": self.spdx.extensions,
                "exclude": self.exclusions,
                "copyright": self.spdx.copyright,
                "license": self.spdx.license,
            },
            "whitespace": asdict(self.whitespace),
        }


@dataclass(frozen=True)
class RumdlInput:
    destination: str
    template: str


@dataclass(frozen=True)
class FormatterInputs:
    derived_exclusions: tuple[str, ...]
    ruff: Mapping[str, Any]
    ty: Mapping[str, Any]
    rumdl: RumdlInput | None
    dprint: Mapping[str, Any]


@dataclass(frozen=True)
class BaselineData:
    identity: BaselineIdentity
    scopes: FileScopes
    formatters: FormatterInputs
    mise: Mapping[str, Any]
    project: Mapping[str, Any]
    ignore: str
    resolver: str

    def encode(self, generated_by: str) -> bytes:
        formatters = self.formatters
        data = {
            "schema_version": 1,
            "generated_by": generated_by,
            "source_commit": f"git:{self.identity.source_commit}",
            "profile": self.identity.profile,
            **self.scopes.encode(),
            "derived_exclusions": formatters.derived_exclusions,
            "ruff": formatters.ruff,
            "ty": formatters.ty,
            "mise": self.mise,
            "project": self.project,
            "ignore": self.ignore,
            "rumdl": formatters.rumdl.template if formatters.rumdl else None,
            "dprint": formatters.dprint,
            "resolver": self.resolver,
        }
        destination = formatters.rumdl.destination if formatters.rumdl else None
        if destination != RUMDL_DESTINATION:
            data["rumdl_destination"] = destination
        return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode()

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> "BaselineData":
        destination = data.get("rumdl_destination", RUMDL_DESTINATION)
        if destination is not None and (not isinstance(destination, str) or not repository_path(destination)):
            raise InputError("baseline-invalid", "baseline.json: rumdl_destination must be a repository-relative path")
        rumdl = RumdlInput(destination, _text(data, "rumdl")) if destination is not None else None
        return cls(
            BaselineIdentity(_text(data, "source_commit").removeprefix("git:"), _text(data, "profile")),
            FileScopes.decode(data),
            FormatterInputs(
                _strings(data, "derived_exclusions"),
                _mapping(data, "ruff"),
                _mapping(data, "ty"),
                rumdl,
                _mapping(data, "dprint"),
            ),
            _mapping(data, "mise"),
            _mapping(data, "project"),
            _text(data, "ignore"),
            _text(data, "resolver"),
        )


def _mapping(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = data[key]
    if not isinstance(value, dict):
        raise InputError("baseline-invalid", f"{key} must be a table")
    return value


def _strings(data: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = data[key]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise InputError("baseline-invalid", f"{key} must be a list of strings")
    return tuple(value)


def _text(data: Mapping[str, Any], key: str) -> str:
    value = data[key]
    if not isinstance(value, str):
        raise InputError("baseline-invalid", f"{key} must be a string")
    return value


def check_schema(data: object) -> None:
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise InputError("baseline-version", "unsupported baseline.json schema_version")


def read_payload(content: bytes) -> dict[str, Any]:
    data = json.loads(content)
    check_schema(data)
    return data


def read_policy(content: bytes) -> dict[str, Any]:
    """Read the baseline hook's policy without requiring fields for the installed kit."""
    data = tomllib.loads(content.decode())
    check_schema({"schema_version": 1, **data})
    return data
