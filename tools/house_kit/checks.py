# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare configuration against the installed baseline and render its managed outputs."""

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from . import InputError, toml_table
from .data import FormatterInputs
from .managed import render_dprint, render_rumdl


def key_findings(
    path: str,
    actual: Any,
    expected: Mapping[str, Any],
    prefix: str = "",
    *,
    exact_lists: tuple[str, ...] = (),
) -> Iterator[str]:
    for key, value in expected.items():
        found = actual.get(key) if isinstance(actual, dict) else None
        label = prefix + key
        if isinstance(value, dict):
            yield from key_findings(path, found, value, label + ".", exact_lists=exact_lists)
        elif isinstance(value, list) and label in exact_lists:
            yield from exact_list_findings(path, label, found, value)
        elif isinstance(value, list):
            missing = [
                item
                for item in value
                if not isinstance(found, list)
                or (item not in found and (not isinstance(item, str) or item.removesuffix("/") not in found))
            ]
            if missing:
                yield f"{path}: {label} must include {missing!r}"
        elif found != value or type(found) is not type(value):
            yield f"{path}: expected {label} = {value!r}"


def exact_list_findings(path: str, label: str, actual: Any, expected: list[str]) -> Iterator[str]:
    if not isinstance(actual, list) or not all(isinstance(item, str) for item in actual):
        yield f"{path}: expected {label} = {expected!r}"
        return
    if missing := sorted(set(expected) - set(actual)):
        yield f"{path}: {label} must include {missing!r}"
    if extra := sorted(set(actual) - set(expected)):
        yield f"{path}: {label} includes unexpected platforms {extra!r}"


def mise_findings(path: str, actual: Any, expected: Mapping[str, Any]) -> Iterator[str]:
    yield from key_findings(path, actual, expected, exact_lists=("settings.lockfile_platforms",))


def ruff_findings(path: str, actual: Mapping[str, Any], required: FormatterInputs) -> Iterator[str]:
    policy = dict(required.ruff)
    lint = dict(policy.get("lint", {}))
    actual_lint = toml_table(path, actual, "lint") or {}
    if "select" in lint and "select" not in actual_lint:
        lint["extend-select"] = lint.pop("select")
        policy["lint"] = lint
    yield from key_findings(path, actual, policy | {"extend-exclude": list(required.derived_exclusions)})


def project_findings(
    path: str, project: Mapping[str, object], expected: Mapping[str, Any], versions: Mapping[str, str]
) -> Iterator[str]:
    house = toml_table(path, project, "tool", "house") or {}
    exempt = house.get("exempt")
    if exempt is not None:
        if path != "pyproject.toml" and isinstance(exempt, str) and exempt.strip():
            return
        yield f"{path}: only secondary projects may declare a nonempty exemption"
    if path == "pyproject.toml":
        yield from root_project_findings(path, project, expected)
    else:
        yield from secondary_project_findings(path, project, expected, versions)
    groups = toml_table(path, project, "dependency-groups") or {}
    yield from dependency_findings(path, groups, versions)


def root_project_findings(path: str, project: Mapping[str, object], expected: Mapping[str, Any]) -> Iterator[str]:
    yield from key_findings(path, project, expected)
    if "ty" in (toml_table(path, project, "tool") or {}):
        yield f"{path}: move tool.ty settings into ty.toml"


def secondary_project_findings(
    path: str, project: Mapping[str, object], expected: Mapping[str, Any], versions: Mapping[str, str]
) -> Iterator[str]:
    if "project" in project and "project" in expected:
        yield from key_findings(path, project, {"project": expected["project"]})
    uv = toml_table(path, project, "tool", "uv") or {}
    if "required-version" in uv and "uv" in versions:
        yield from key_findings(path, project, {"tool": {"uv": {"required-version": versions["uv"]}}})


_MANAGED_REQUIREMENT = re.compile(
    r"\s*(?P<name>ruff|rumdl|ty)(?![A-Za-z0-9_.-])(?:\[[^\]]*\])?\s*(?P<clause>[^;]*)(?:;.*)?", re.IGNORECASE
)


@dataclass(frozen=True)
class ToolRequirement:
    name: str
    clause: str

    @classmethod
    def parse(cls, entry: object) -> "ToolRequirement | None":
        match = _MANAGED_REQUIREMENT.fullmatch(entry) if isinstance(entry, str) else None
        return cls(match["name"], match["clause"]) if match else None

    def is_pinned_to(self, version: str) -> bool:
        clause = self.clause.strip()
        if clause.startswith("(") and clause.endswith(")"):
            clause = clause[1:-1].strip()
        return clause.startswith("==") and clause[2:].lstrip() == version


def dependency_findings(path: str, groups: Mapping[str, object], versions: Mapping[str, str]) -> Iterator[str]:
    for group, dependencies in groups.items():
        if not isinstance(dependencies, list):
            raise InputError("invalid-toml", f"{path}: dependency-groups.{group} must be a list")
        for entry in dependencies:
            requirement = ToolRequirement.parse(entry)
            if requirement is None:
                continue
            version = versions.get(requirement.name.lower())
            if version and not requirement.is_pinned_to(version):
                yield f"{path}: expected {requirement.name}=={version} in dependency-groups.{group}"


def formatter_outputs(inputs: FormatterInputs, exclusions: list[str]) -> Iterator[tuple[str, bytes]]:
    yield "dprint.json", render_dprint(inputs.dprint, exclusions)
    if rumdl := inputs.rumdl:
        yield rumdl.destination, render_rumdl(rumdl.template, exclusions)
