# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session history validation and plain-string identity across direct and byte restores."""

from __future__ import annotations

import copy
import json
import pickle
from dataclasses import replace

import pytest

from anonymizer import graph as g
from tests.graph.test_session import SLOT, _record


class _Name(str):
    def __hash__(self) -> int:
        return id(self)

    def casefold(self) -> str:
        return "unrelated"


class _Owner(g.SubjectKey):
    __slots__ = ()


def test_slot_membership_and_reservations_use_the_same_strings_before_and_after_restore() -> None:
    owner = _Owner(_Name(SLOT[0].value))
    assert copy.deepcopy(owner) == pickle.loads(pickle.dumps(owner)) == owner
    equivalent = (owner, _Name(SLOT[1]), _Name(SLOT[2]))
    history = g.Session(stable_replacements=True)
    raw = g.SessionView(history.mode, 0, {equivalent: _Name("Maya")})
    assert raw.lookup(SLOT) == raw.lookup(equivalent) == "Maya"
    with pytest.raises(g.GraphRejection, match="invalid_slot"):
        g.SessionView(history.mode, 0, {SLOT: "Maya", equivalent: "Other"})
    _record(history, g.Decision(equivalent, _Name("Maya")))
    assert _record(history, g.Decision(SLOT, "Other")).ignored == 1
    wire = history.snapshot().to_bytes()
    for current in (
        history,
        g.Session.restore(history.snapshot()),
        g.Session.restore(g.SessionSnapshot.from_bytes(wire)),
    ):
        assert current.size == 1 and current.snapshot().to_bytes() == wire
        view = current._view()
        assert view.lookup(SLOT) == view.lookup(equivalent) == "Maya"
        assert not view.assigned_elsewhere(" MAYA ", equivalent)
        assert view.assigned_to_other_value(_Name("Maya"), (g.SubjectKey("other"), *SLOT[1:]))
        assert view.is_original(_Name("Alice"))
    with pytest.raises(g.GraphRejection, match="reserved_subject_key"):
        g.SubjectKey(_Name("by-value"))


def test_public_mode_and_subject_cannot_modify_a_committed_history_by_reference() -> None:
    history = g.Session(stable_replacements=True)
    owner = g.SubjectKey("owner")
    slot = (owner, *SLOT[1:])
    _record(history, g.Decision(slot, "Maya"))
    snapshot = history.snapshot()
    restored = g.Session.restore(snapshot)
    wire = snapshot.to_bytes()
    for value in (owner, snapshot.mode, history.mode, history._view().mode, restored.mode):
        with pytest.raises(TypeError):
            vars(value).clear()
    assert restored.snapshot().to_bytes() == history.snapshot().to_bytes() == wire
    assert pickle.loads(pickle.dumps(snapshot)).to_bytes() == wire
    with pytest.raises(g.GraphRejection, match="snapshot_incompatible"):
        g.Session.restore(replace(snapshot, mode=object.__new__(g.SessionMode)))


@pytest.mark.parametrize("damage", ["empty", "high_water", "unchanged_assignment"])
def test_restore_rejects_impossible_revisions(damage: str) -> None:
    history = g.Session(stable_replacements=True)
    _record(history, g.Decision(SLOT, "Maya"), g.Decision(SLOT, "Taylor", supersedes=True))
    snapshot = history.snapshot()
    ((slot, entry),) = snapshot._slots
    if damage == "empty":
        broken = replace(snapshot, _slots=())
    elif damage == "high_water":
        broken = replace(snapshot, revision=snapshot.revision + 1)
    else:
        broken = replace(snapshot, _slots=((slot, replace(entry, assignment="Maya")),))
    with pytest.raises(g.GraphRejection, match="snapshot_incompatible"):
        g.Session.restore(broken)
    with pytest.raises(g.GraphRejection, match="snapshot_incompatible"):
        g.SessionSnapshot.from_bytes(broken.to_bytes())
    # Returning to an older spelling after a genuine change is allowed.
    _record(history, g.Decision(SLOT, "Maya", supersedes=True))
    data = history.snapshot().to_bytes()
    assert json.loads(data)["revision"] == 3
    assert g.Session.restore(g.SessionSnapshot.from_bytes(data)).snapshot().to_bytes() == data
