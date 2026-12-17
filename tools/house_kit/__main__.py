# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run checkout-local checks with python -B -m tools.house_kit.

baseline.json schema 1 carries the adoption's source_commit and profile, its derived_exclusions,
and the policy's maintenance and whitespace scopes. The ignore, rumdl and resolver fields contain
shipped text. rumdl_destination can redirect the rumdl template or disable it with null.
dprint, ruff and ty are the shipped settings as JSON objects. mise and project
contain the required nested keys of the root Mise config and pyproject.toml, respectively.
"""

import argparse
import sys
import tomllib
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from . import InputError, spdx, toml_table, whitespace
from .apply import Change, apply
from .checks import formatter_outputs, key_findings, mise_findings, project_findings, ruff_findings
from .data import BaselineData, SpdxScope, WhitespaceScope, maintenance_exclusions, read_payload, read_policy
from .managed import RESOLVER, effective_exclusions, managed_block, owns_resolver
from .markdown import MARKDOWN, template_lines
from .provenance import PROVENANCE, BaselineIdentity, Provenance
from .snapshot import RUFF_CONFIGS, Snapshot, linked_target


class Scope(StrEnum):
    ALL = "all"
    SPDX = "spdx"
    WHITESPACE = "whitespace"


@dataclass(frozen=True)
class Invocation:
    baseline: Path
    scope: Scope
    targets: tuple[str, ...]
    fix: bool

    @classmethod
    def parse(cls) -> "Invocation":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--baseline", type=Path, default=Path(__file__).with_name("baseline.json"))
        parser.add_argument("command", choices=["check", "fix", "whitespace"])
        parser.add_argument("targets", nargs="*")
        args = parser.parse_args()
        if args.command == "whitespace":
            paths = tuple(
                name
                for name in args.targets
                if Path(name).is_file() and not any(p.is_symlink() for p in (Path(name), *Path(name).parents))
            )
            return cls(args.baseline, Scope.WHITESPACE, paths, True)
        if args.targets not in ([], ["spdx"]):
            parser.error("check and fix accept only the optional spdx check name")
        return cls(args.baseline, Scope.SPDX if args.targets else Scope.ALL, (), args.command == "fix")


@dataclass
class Plan:
    snapshot: Snapshot
    updates: dict[str, bytes] = field(default_factory=dict)
    manual: list[str] = field(default_factory=list)

    def read(self, name: str) -> bytes | None:
        return self.updates[name] if name in self.updates else self.snapshot.read(name)

    def write(self, name: str, expected: bytes) -> None:
        if self.read(name) != expected:
            self.updates[name] = expected

    def toml(self, name: str) -> dict:
        try:
            return tomllib.loads((self.read(name) or b"").decode())
        except (UnicodeError, ValueError) as exc:
            raise InputError("invalid-toml", f"{name}: {exc}") from exc

    def configurations(self, data: BaselineData) -> None:
        formatters = data.formatters
        path = next((name for name in RUFF_CONFIGS if self.read(name) is not None), "pyproject.toml")
        actual = self.toml(path)
        if path == "pyproject.toml":
            actual = dict(toml_table(path, actual, "tool", "ruff") or {})
        self.manual.extend(ruff_findings(path, actual, formatters))
        ty = self.toml("ty.toml")
        self.manual.extend(key_findings("ty.toml", ty, formatters.ty))
        if "python-version" in ty.get("environment", {}):
            self.manual.append("ty.toml: remove environment.python-version to derive it from requires-python")
        self.project_pins(data)
        mise = [name for name in ("mise.toml", ".mise.toml") if self.read(name) is not None]
        if len(mise) > 1:
            self.manual.append("mise.toml: expected one Mise configuration")
        path = next(iter(mise), "mise.toml")
        self.manual.extend(mise_findings(path, self.toml(path), data.mise))
        excluded_paths = effective_exclusions(formatters.derived_exclusions, self.snapshot.ruff_excludes)
        markdown = self.snapshot.select([], lambda p: Path(p).suffix in MARKDOWN, excluded_paths)
        for name, content in markdown.files.items():
            if template_lines(content):
                self.manual.append(f"{name}: add {name!r} to Ruff extend-exclude")
        if (rumdl := formatters.rumdl) and linked_target(self.snapshot.base, rumdl.destination):
            raise InputError("symlink", f"symlink is not an owned target: {rumdl.destination}", rumdl.destination)
        for path, content in formatter_outputs(formatters, excluded_paths):
            self.write(path, content)
        self.write(".gitignore", managed_block(self.read(".gitignore"), data.ignore.encode()))
        self.resolver(data.resolver.encode())

    def resolver(self, expected: bytes) -> None:
        current = self.read(RESOLVER)
        if current is not None and not owns_resolver(current, expected):
            self.manual.append(f"{RESOLVER}: move the existing resolver aside before installing the baseline resolver")
        elif expected:
            self.write(RESOLVER, expected)

    def project_pins(self, data: BaselineData) -> None:
        expected = data.project
        versions = data.mise.get("tools", {})
        manifests = self.snapshot.select(
            [], lambda p: Path(p).name.endswith("pyproject.toml"), data.scopes.exclusions
        ).files
        for path in sorted({"pyproject.toml", *manifests}):
            self.manual.extend(project_findings(path, self.toml(path), expected, versions))

    def files(
        self,
        targets: tuple[str, ...],
        exclusions: tuple[str, ...],
        *,
        attribution: SpdxScope | None = None,
        spacing: WhitespaceScope | None = None,
    ) -> None:
        patterns = spdx.ignore_patterns(self.snapshot.read(".copyrightignore")) if attribution is not None else ()

        def in_spdx(path: str) -> bool:
            return (
                attribution is not None
                and Path(path).suffix in attribution.extensions
                and not spdx.ignored(path, patterns)
            )

        def in_whitespace(path: str) -> bool:
            return spacing is not None and whitespace.listed(path, spacing.extensions, spacing.names, spacing.exclude)

        chosen = self.snapshot.select(targets, lambda path: in_spdx(path) or in_whitespace(path), exclusions)
        for name, original in chosen.files.items():
            data = self.updates.get(name, original)
            if attribution is not None and in_spdx(name):
                data, findings = spdx.attribute(name, data, attribution.copyright, attribution.license)
                self.manual.extend(f"{name}: {item.message}" for item in findings)
            if in_whitespace(name):
                data = whitespace.normalize(name, data)
            self.write(name, data)

    def finish(self, fix: bool) -> int:
        held = self.snapshot.signatures(self.updates)
        for name, signature in held.items():
            self.updates.pop(name)
            self.manual.append(f"{name}: held by {signature}")
        changes = [Change(name, self.snapshot.read(name), data, ()) for name, data in self.updates.items()]
        if fix:
            for change in changes:
                if (self.snapshot.base / change.path).is_dir():
                    raise InputError("directory", f"{change.path}: expected an ordinary file")
            self.snapshot.guard(self.updates.keys())
            apply(self.snapshot.base, changes)
        for change in changes:
            print(f"{change.path}: {'fixed' if fix else 'requires update'}")
        for message in self.manual:
            print(message)
        return int(bool(self.manual or (changes and not fix)))


def validate_record(record: dict, identity: BaselineIdentity) -> None:
    try:
        provenance = Provenance.decode(record)
    except ValueError as exc:
        raise InputError("invalid-record", ".house.toml: expected valid adoption provenance") from exc
    if provenance.identity != identity:
        raise InputError("stale-baseline", ".house.toml and baseline.json must record the same commit and profile")


def execute(invocation: Invocation) -> int:
    content = invocation.baseline.read_bytes()
    scope = invocation.scope
    use_policy = scope == Scope.WHITESPACE and invocation.baseline.suffix == ".toml"
    payload = read_policy(content) if use_policy else read_payload(content)
    plan = Plan(Snapshot.open(Path.cwd()))
    match scope:
        case Scope.ALL:
            baseline = BaselineData.decode(payload)
            validate_record(plan.toml(PROVENANCE), baseline.identity)
            plan.configurations(baseline)
            scopes = baseline.scopes
            plan.files((), scopes.exclusions, attribution=scopes.spdx, spacing=scopes.whitespace)
        case Scope.SPDX:
            plan.files((), maintenance_exclusions(payload), attribution=SpdxScope.decode(payload))
        case Scope.WHITESPACE:
            if invocation.targets:
                plan.files(invocation.targets, maintenance_exclusions(payload), spacing=WhitespaceScope.decode(payload))
    return plan.finish(invocation.fix)


def main() -> int:
    try:
        return execute(Invocation.parse())
    except (InputError, OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        print(exc, *getattr(exc, "paths", []), file=sys.stderr)
        return 125


if __name__ == "__main__":
    sys.exit(main())
