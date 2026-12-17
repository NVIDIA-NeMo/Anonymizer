# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write a plan: every file must still hold the bytes it was planned on, and a failed write undoes the run."""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from stat import S_IMODE, S_IRUSR, S_IWUSR

from . import InputError
from .snapshot import linked_target


@dataclass(frozen=True)
class ModeChange:
    """Manage permissions on a file. A new file has no previous mode."""

    before: int | None
    after: int

    @property
    def changed(self) -> bool:
        return self.before != self.after

    @classmethod
    def plan(cls, path: Path, before_exists: bool, desired: int) -> "ModeChange":
        return cls(S_IMODE(path.stat().st_mode) if before_exists else None, desired)


@dataclass(frozen=True)
class Change:
    """Replace ``before`` with ``after``; None is an absent file. ``before`` is kept for rollback."""

    path: str
    before: bytes | None
    after: bytes | None
    origins: tuple[str, ...]

    mode: ModeChange | None = None

    def matches(self, saved: "SavedFile | None") -> bool:
        if saved is None:
            return self.before is None and (self.mode is None or self.mode.before is None)
        return saved.content == self.before and (self.mode is None or saved.mode == self.mode.before)

    @property
    def operation(self) -> str:
        return "create" if self.before is None else "delete" if self.after is None else "update"


@dataclass(frozen=True)
class SavedFile:
    content: bytes
    mode: int


def capture(root: Path, name: str) -> SavedFile | None:
    path = root / name
    if linked_target(root, name):
        raise InputError("symlink", f"symlink is not an owned target: {name}", name)
    if not path.exists():
        return None
    if not path.is_file():
        raise InputError("foreign-target", f"expected a regular file: {name}", name)
    return SavedFile(path.read_bytes(), S_IMODE(path.stat().st_mode))


def restore(path: Path, saved: SavedFile | None) -> None:
    if saved is None:
        if path.is_file():
            path.unlink()
        return
    if not path.exists():
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(saved.content)
        path.chmod(saved.mode)
        return
    # A planned chmod can remove owner access. Reopen the file privately while restoring its bytes.
    mode = S_IMODE(path.stat().st_mode)
    if mode != saved.mode:
        path.chmod(S_IRUSR | S_IWUSR)
    try:
        if path.read_bytes() != saved.content:
            path.write_bytes(saved.content)
    finally:
        if S_IMODE(path.stat().st_mode) != saved.mode:
            path.chmod(saved.mode)


def _write(root: Path, name: str, content: bytes | None) -> None:
    path = root / name
    if content is None:
        path.unlink(missing_ok=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def apply(root: Path, changes: Sequence[Change]) -> dict[str, SavedFile | None]:
    """Preflight every change, then write each; a failed write restores every file this run wrote."""
    previous = {c.path: capture(root, c.path) for c in changes}
    if stale := [change.path for change in changes if not change.matches(previous[change.path])]:
        raise InputError("changed-since-plan", "files changed while planning; nothing written", *stale)
    done: list[Change] = []
    try:
        for change in changes:
            done.append(change)
            _write(root, change.path, change.after)
            if change.mode is not None:
                (root / change.path).chmod(change.mode.after)
    except BaseException as exc:
        failures = []
        for change in reversed(done):
            try:
                restore(root / change.path, previous[change.path])
            except OSError as error:
                failures.append(f"{change.path}: {error}")
        if failures:
            raise InputError("rollback-failed", f"{exc}; could not restore " + ", ".join(failures)) from exc
        if isinstance(exc, OSError):
            raise InputError("write-failed", f"{exc}; every file was restored", done[-1].path) from exc
        raise
    return previous
