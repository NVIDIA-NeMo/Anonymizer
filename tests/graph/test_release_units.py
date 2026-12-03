# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``ProtectionGraph.release_units`` and the kernel's ``components``: output groups merged with the multi-member
Records they share a target with."""

from __future__ import annotations

import pytest

from anonymizer.engine.graph_core.authoring import GraphScope, OutputGroup, ProtectionGraph
from anonymizer.engine.graph_core.kernel import components


def _units(
    n: int,
    groups: tuple[tuple[int, ...], ...] = (),
    records: tuple[tuple[int, ...], ...] = (),
    *,
    partial: bool = False,
) -> tuple[tuple[int, ...], ...]:
    """The release units of a graph over ``n`` targets, as target indices."""
    scope = GraphScope()
    ts = tuple(scope.datum(f"t{i}") for i in range(n))
    g = ProtectionGraph(
        scope,
        ts,
        groups=tuple(OutputGroup(tuple(ts[i] for i in grp)) for grp in groups),
        records=tuple(scope.record(tuple(ts[i] for i in r)) for r in records),
    )
    index = {t: i for i, t in enumerate(ts)}
    return tuple(tuple(index[m] for m in unit) for unit in g.release_units(partial))


def test_groups_alone_are_the_units_in_declared_order() -> None:
    assert _units(5, groups=((3, 1), (0, 4))) == ((3, 1), (0, 4))


def test_no_groups_and_no_records_give_no_units() -> None:
    assert _units(3) == ()


def test_single_member_records_change_nothing() -> None:
    assert _units(4, groups=((2, 0),), records=((1,), (3,))) == ((2, 0),)


def test_a_record_spanning_two_groups_merges_them_in_target_order() -> None:
    assert _units(6, groups=((4, 0), (5, 1), (3, 2)), records=((0, 1),)) == ((0, 1, 4, 5), (3, 2))


def test_chained_records_merge_every_group_they_reach() -> None:
    # group (0, 1) - record (1, 2) - group (2, 3) - record (3, 4) - group (5, 4); group (7, 6) is untouched.
    units = _units(8, groups=((7, 6), (1, 0), (3, 2), (5, 4)), records=((1, 2), (3, 4)))
    assert units == ((7, 6), (0, 1, 2, 3, 4, 5))


def test_a_record_inside_one_group_puts_that_group_in_target_order() -> None:
    assert _units(3, groups=((2, 1, 0),), records=((0, 1),)) == ((0, 1, 2),)


def test_a_record_touching_no_group_is_its_own_unit_after_the_groups() -> None:
    assert _units(5, groups=((1, 0),), records=((4, 2),)) == ((1, 0), (2, 4))


def test_records_merge_with_each_other_only_through_a_group() -> None:
    assert _units(4, records=((0, 1), (2, 3))) == ((0, 1), (2, 3))
    assert _units(4, groups=((1, 2),), records=((0, 1), (2, 3))) == ((0, 1, 2, 3),)


def test_a_merged_unit_takes_the_position_of_its_first_group() -> None:
    units = _units(6, groups=((0,), (5, 4), (2,), (3,)), records=((4, 3),))
    assert units == ((0,), (3, 4, 5), (2,))


@pytest.mark.parametrize("partial", [False, True])
def test_partial_release_returns_the_groups_unchanged(partial: bool) -> None:
    units = _units(6, groups=((4, 0), (5, 1)), records=((0, 1), (2, 3)), partial=partial)
    assert units == (((4, 0), (5, 1)) if partial else ((0, 1, 4, 5), (2, 3)))


def test_the_graph_declarations_are_not_changed() -> None:
    scope = GraphScope()
    ts = tuple(scope.datum(f"t{i}") for i in range(3))
    groups = (OutputGroup((ts[2], ts[0])),)
    records = (scope.record((ts[0], ts[1])),)
    g = ProtectionGraph(scope, ts, groups=groups, records=records)
    g.release_units(False)
    assert g.groups == groups and g.records == records and g.groups[0].members == (ts[2], ts[0])


# --- components


def test_components_of_disjoint_sets_are_singletons() -> None:
    assert components([{1}, {2, 3}, set()]) == [[0], [1], [2]]


def test_components_join_sets_through_shared_members_transitively() -> None:
    assert components([{1, 2}, {9}, {2, 3}, {4}, {3, 4}]) == [[0, 2, 3, 4], [1]]


def test_components_are_ordered_by_lowest_index() -> None:
    assert components([{5}, {1}, {6}, {1, 5}]) == [[0, 1, 3], [2]]


def test_components_of_nothing() -> None:
    assert components([]) == []
