# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one read of a checkout: its files, its Git facts, and the file selection built on them.

All Git calls go through ``git``: pathspecs after ``--`` are literal, standard input is always
given (empty when there are no names), and ``fields`` parses every ``-z`` listing.
"""

import os
import re
import subprocess
import tempfile
import tomllib
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import Self

from . import InputError, toml_table

SIGNATURE = "skill.oms.sig"
# The signing workflow regenerates these beside a signature on every re-sign, so nothing selects them there.
SIGNED_GENERATED = frozenset({SIGNATURE, "skill-card.md", "BENCHMARK.md"})
RUFF_CONFIGS = (".ruff.toml", "ruff.toml", "pyproject.toml")


def git(cwd: Path, *args: str, stdin: Iterable[str] = (), ok: Collection[int] = (0,)) -> bytes:
    """Run Git in ``cwd``; ``stdin`` names are NUL-terminated. A failure is an input error."""
    names = b"".join(os.fsencode(name) + b"\0" for name in stdin)
    try:
        literal = ["--literal-pathspecs"] if "--" in args else []
        result = subprocess.run(["git", *literal, *args], cwd=cwd, input=names, capture_output=True)
    except OSError as exc:
        raise InputError("git", f"git {' '.join(args[:2])} cannot run in {cwd}: {exc}") from exc
    if result.returncode not in ok:
        raise InputError("git", f"git {' '.join(args[:2])} failed: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def fields(output: bytes, width: int = 1) -> list[tuple[str, ...]]:
    """Group ``-z`` output into records of ``width`` fields; the final terminator ends the last field."""
    items = os.fsdecode(output).split("\0")
    if items[-1] == "":
        items.pop()
    if len(items) % width:
        raise InputError("git", f"git printed {len(items)} fields, not records of {width}")
    return [tuple(items[start : start + width]) for start in range(0, len(items), width)]


def names(output: bytes) -> list[str]:
    return [name for (name,) in fields(output)]


def repository_path(name: str) -> bool:
    """Accept normalized relative paths outside Git metadata."""
    path = PurePosixPath(name)
    return (
        bool(path.parts)
        and not path.is_absolute()
        and path.as_posix() == name
        and not any(part.lower() in {".git", ".."} for part in path.parts)
        and not {"\0", "\\", ":"}.intersection(name)
    )


def linked_target(root: Path, name: str) -> bool:
    """Whether the target or a parent inside the repository is a symlink."""
    path = root / name
    return any(part.is_symlink() for part in (path, *path.parents) if part.is_relative_to(root))


def excluded(path: str, patterns: Sequence[str]) -> bool:
    """Match exclusions as Ruff does, against the path and each of its ancestor directories.

    A pattern without ``/`` matches the name of the file or of any ancestor; any other matches a
    repository-relative path, where ``*`` crosses ``/`` and ``**/`` also matches no directory.
    """
    candidates = [PurePosixPath(path), *PurePosixPath(path).parents[:-1]]
    for pattern in patterns:
        if "/" not in pattern:
            if any(fnmatchcase(candidate.name, pattern) for candidate in candidates):
                return True
            continue
        forms = _globstar(pattern.rstrip("/"))
        for candidate in candidates:
            if any(fnmatchcase(candidate.as_posix(), form) for form in forms):
                return True
    return False


def exclusion_alternatives(patterns: Sequence[str]) -> list[str]:
    """One regular expression per glob, which a repository-relative path matches, as with ``re.search``,
    exactly when ``excluded`` matches it under that glob: the alternatives of a pre-commit ``exclude``. Each
    escapes whitespace and ``#``, so it reads the same in a verbose ``(?x)`` pattern."""
    return [
        f"^{_glob(pattern.rstrip('/'), crosses=True)}(/|$)"
        if "/" in pattern
        else f"(^|/){_glob(pattern, crosses=False)}(/|$)"
        for pattern in patterns
    ]


def _glob(pattern: str, *, crosses: bool) -> str:
    """One glob as a regular expression: ``*`` crosses ``/`` in a path pattern, as ``fnmatchcase`` does, and
    ``**/`` also matches no directory."""
    out, index = [], 0
    while index < len(pattern):
        if crosses and pattern.startswith("**/", index):
            out.append("(.*/)?")
            index += 3
        elif pattern[index] == "*":
            while index < len(pattern) and pattern[index] == "*":
                index += 1
            out.append(".*" if crosses else "[^/]*")
        elif pattern[index] == "?":
            out.append("." if crosses else "[^/]")
            index += 1
        elif pattern[index] == "[" and (end := _bracket(pattern, index)) is not None:
            body = pattern[index + 1 : end].replace("\\", "\\\\")
            out.append("[" + ("^" + body[1:] if body.startswith("!") else body) + "]")
            index = end + 1
        else:
            out.append(pattern[index] if pattern[index] == "-" else re.escape(pattern[index]))
            index += 1
    return "".join(out)


def _bracket(pattern: str, start: int) -> int | None:
    """The index of the ``]`` that closes the class opening at ``start``, as fnmatch reads it, or None."""
    index = start + 1
    index += pattern.startswith("!", index)
    index += pattern.startswith("]", index)
    end = pattern.find("]", index)
    return end if end != -1 else None


def _globstar(pattern: str) -> set[str]:
    head, separator, tail = pattern.partition("**/")
    if not separator:
        return {pattern}
    forms = set()
    for rest in _globstar(tail):
        forms.add(head + "**/" + rest)
        forms.add(head + rest)
    return forms


@dataclass(frozen=True)
class _RuffConfig:
    """The exclusion settings of one Ruff configuration file."""

    path: Path
    exclude: tuple[str, ...] | None
    extend_exclude: tuple[str, ...]
    extend: str | None

    @classmethod
    def read(cls, path: Path, base: Path) -> Self | None:
        """Read Ruff settings, if present."""
        if not path.is_file():
            return None
        label = path.relative_to(base).as_posix() if path.is_relative_to(base) else str(path)
        try:
            config = tomllib.loads(path.read_text(encoding="utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            raise InputError("ruff-config", f"invalid Ruff configuration {label}: {exc}", label) from exc
        settings = toml_table(label, config, "tool", "ruff") if path.name == "pyproject.toml" else config
        return cls.from_settings(path, label, settings) if settings is not None else None

    @classmethod
    def from_settings(cls, path: Path, label: str, settings: Mapping[str, object]) -> Self:
        def patterns(key: str) -> tuple[str, ...] | None:
            value = settings.get(key)
            if value is None:
                return None
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise InputError("ruff-config", f"{label}: Ruff {key} must be a list of strings", label)
            return tuple(value)

        exclude = patterns("exclude")
        extend_exclude = patterns("extend-exclude") or ()
        extend = settings.get("extend")
        if extend is not None and not isinstance(extend, str):
            raise InputError("ruff-config", f"{label}: Ruff extend must be a string", label)
        return cls(path, exclude, extend_exclude, extend)


@dataclass(frozen=True)
class Selection:
    """Selected text files and their bytes; ``held`` maps signed ones to the signature covering them."""

    files: dict[str, bytes]
    held: dict[str, str]


@dataclass
class Snapshot:
    """A checkout as one run sees it. ``root`` resolves named paths; ``base`` is the Git work tree."""

    root: Path
    base: Path
    in_git: bool
    _read: dict[str, bytes | None] = field(default_factory=dict, repr=False)

    @classmethod
    def open(cls, root: Path) -> "Snapshot":
        if not root.is_dir():
            raise InputError("usage", f"--root is not a directory: {root}")
        root = root.resolve()
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=root, capture_output=True, text=True)
        return cls(root, Path(top.stdout.strip()).resolve() if top.returncode == 0 else root, top.returncode == 0)

    def git(self, *args: str, stdin: Iterable[str] = (), ok: Collection[int] = (0,)) -> bytes:
        return git(self.base, *args, stdin=stdin, ok=ok)

    def read(self, path: str) -> bytes | None:
        """A file's bytes, or None when absent or a symbolic link, which is never an owned file; a
        directory link on the way is refused. ``apply`` refuses to write through either."""
        if path not in self._read:
            target = self.base / path
            if any(part.is_symlink() for part in target.parents if part.is_relative_to(self.base)):
                raise InputError("symlink", f"symlink is not an owned target: {path}", path)
            self._read[path] = target.read_bytes() if target.is_file() and not target.is_symlink() else None
        return self._read[path]

    def relative(self, path: Path) -> str | None:
        resolved = path.resolve()
        return resolved.relative_to(self.base).as_posix() if resolved.is_relative_to(self.base) else None

    @cached_property
    def listing(self) -> list[str]:
        """Tracked and unignored files below the work tree; outside Git every file and link on disk, as Git lists
        a link, but no directory."""
        if not self.in_git:
            return sorted(
                path.relative_to(self.base).as_posix()
                for path in self.base.rglob("*")
                if path.is_symlink() or not path.is_dir()
            )
        return sorted(set(names(self.git("ls-files", "-z", "--cached", "--others", "--exclude-standard"))))

    @cached_property
    def tracked_ignored(self) -> frozenset[str]:
        """Tracked files that the ignore rules match: a hook runs on them, but no tool's own walk does."""
        if not self.in_git:
            return frozenset()
        return frozenset(names(self.git("ls-files", "-z", "--cached", "--ignored", "--exclude-standard")))

    @cached_property
    def ruff_excludes(self) -> list[str]:
        """Exclusions along the root Ruff config's ``extend`` chain: the nearest ``exclude``, every ``extend-exclude``."""
        candidates = (_RuffConfig.read(self.base / name, self.base) for name in RUFF_CONFIGS)
        config = next((candidate for candidate in candidates if candidate is not None), None)
        exclude: tuple[str, ...] | None = None
        extend_exclude: list[str] = []
        seen: set[Path] = set()
        while config is not None:
            seen.add(config.path)
            if exclude is None:
                exclude = config.exclude
            extend_exclude.extend(config.extend_exclude)
            if config.extend is None:
                break
            path = (config.path.parent / config.extend).resolve()
            if path in seen:
                break
            config = _RuffConfig.read(path, self.base)
        return [*(exclude or ()), *extend_exclude]

    def signatures(self, selected: Iterable[str]) -> dict[str, str]:
        """Each selected name below a signed skill directory, with the nearest signature."""
        if self.in_git:
            signed = {PurePosixPath(name).parent for name in self.listing if PurePosixPath(name).name == SIGNATURE}
        else:
            parents: set[PurePosixPath] = set()
            for name in selected:
                parents.update(PurePosixPath(name).parents)
            signed = {parent for parent in parents if (self.base / parent / SIGNATURE).is_file()}
        nearest = {name: next((p for p in PurePosixPath(name).parents if p in signed), None) for name in selected}
        return {name: (parent / SIGNATURE).as_posix() for name, parent in nearest.items() if parent is not None}

    def select(
        self,
        targets: Sequence[str],
        include: Callable[[str], bool],
        exclude: Sequence[str],
        ruff_excludes: Sequence[str] | None = None,
    ) -> Selection:
        """Readable UTF-8 files below ``targets`` that ``include`` accepts and no exclusion, Git rule, or signer owns.

        ``ruff_excludes`` stands for the Ruff config's exclusions when a plan changes them."""
        candidates = set()
        for target in targets or ["."]:
            path, relative = self.root / target, self.relative(self.root / target)
            if relative is None:
                continue
            if path.is_dir():
                prefix = "" if relative == "." else relative + "/"
                candidates.update(name for name in self.listing if name.startswith(prefix))
            else:
                candidates.add(relative)
        exclude = [*exclude, *(self.ruff_excludes if ruff_excludes is None else ruff_excludes)]
        chosen = sorted(
            name
            for name in candidates
            if (self.base / name).is_file() and not (self.base / name).is_symlink()
            if include(name) and not excluded(name, exclude)
        )
        if chosen and self.in_git:
            ignored = names(self.git("check-ignore", "--no-index", "--stdin", "-z", stdin=chosen, ok=(0, 1)))
            attributes = fields(self.git("check-attr", "--stdin", "-z", "diff", stdin=chosen), width=3)
            skipped = {*ignored, *(name for name, _, value in attributes if value == "unset")}
            chosen = [name for name in chosen if name not in skipped]
        signed = self.signatures(chosen)
        files = {}
        for name in chosen:
            data = (self.base / name).read_bytes()
            beside = name in signed and PurePosixPath(name).parent == PurePosixPath(signed[name]).parent
            if beside and PurePosixPath(name).name in SIGNED_GENERATED:
                continue
            if b"\0" not in data and _utf8(data):
                files[name] = self._read[name] = data
        return Selection(files, {name: signed[name] for name in files if name in signed})

    def guard(self, selected: Collection[str]) -> None:
        """Refuse to write a run's files when any is unmerged, or staged with further working-tree edits."""
        if not self.in_git or not selected:
            return

        def differ(*args: str) -> set[str]:
            return set(selected) & set(names(self.git("diff", "--name-only", "-z", *args)))

        if unmerged := differ("--diff-filter=U"):
            raise InputError("unmerged", "refusing unmerged files; resolve the conflicts first", *sorted(unmerged))
        if partial := differ("--cached") & differ():
            raise InputError(
                "partially-staged", "refusing partially staged files; stage or stash them", *sorted(partial)
            )

    @cached_property
    def tracked(self) -> frozenset[str]:
        """The files Git tracks; none outside Git."""
        return frozenset(names(self.git("ls-files", "-z", "--cached"))) if self.in_git else frozenset()

    def matched(self, paths: Collection[str], planned: Mapping[str, bytes] | None = None) -> frozenset[str]:
        """The paths an ignore rule matches, tracked or not, as ``git check-ignore --no-index`` judges them.

        ``planned`` holds ``.gitignore`` contents a plan would write: Git then judges the paths under those
        and the work tree's other ``.gitignore`` files, laid out in a scratch work tree, with this
        repository's own excludes and settings.
        """
        if not self.in_git or not paths:
            return frozenset()
        check = ("check-ignore", "--no-index", "--stdin", "-z")
        if not planned:
            return frozenset(names(self.git(*check, stdin=sorted(paths), ok=(0, 1))))
        with tempfile.TemporaryDirectory(prefix="ignore-check-") as scratch:
            rules = {name: self.read(name) for name in self.listing if PurePosixPath(name).name == ".gitignore"}
            for name, content in (rules | dict(planned)).items():
                if content is not None:
                    (Path(scratch) / name).parent.mkdir(parents=True, exist_ok=True)
                    (Path(scratch) / name).write_bytes(content)
            git_dir = os.fsdecode(self.git("rev-parse", "--absolute-git-dir")).strip()
            tree = ("--git-dir", git_dir, "--work-tree", scratch)
            return frozenset(names(git(Path(scratch), *tree, *check, stdin=sorted(paths), ok=(0, 1))))

    def ignored(self, paths: Collection[str], planned: Mapping[str, bytes] | None = None) -> list[str]:
        """Untracked paths an ignore rule matches, which Git would never commit, so a fresh clone lacks them."""
        return sorted(self.matched(paths, planned) - self.tracked)

    def dirty(self, paths: Collection[str]) -> list[str]:
        """Paths with uncommitted or ignored content, which adoption never overwrites."""
        if not paths:
            return []
        status = self.git(
            "status", "-z", "--porcelain", "--ignored", "--untracked-files=all", "--no-renames", "--", *paths
        )
        return sorted({entry[3:] for entry in names(status)})


def _utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True
