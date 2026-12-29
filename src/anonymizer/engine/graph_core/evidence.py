# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Candidate versions and evidence coverage before and after execution."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

from anonymizer.engine.graph_core.kernel import KChoice, KPlan, KRow, KSource, KStatus, resolve
from anonymizer.engine.graph_core.lowering import _Flattened
from anonymizer.engine.graph_core.public_kernel import GraphRejection
from anonymizer.engine.graph_core.steps import _SEED_TABLE

if TYPE_CHECKING:
    from anonymizer.engine.graph_core.admission import PreparedProtection


@dataclass(frozen=True)
class NodeText:
    """The ``text`` output of plan node ``node``: a candidate version."""

    node: int


@dataclass(frozen=True)
class SourceText:
    """The target's source text: the candidate version before any text operation, and seed evidence's subject."""


SOURCE_TEXT = SourceText()
Candidate: TypeAlias = NodeText | SourceText
"""A candidate version, the value evidence is about and a path's final text; None where no arm is selected."""


_NO_CANDIDATE_SEEDS = frozenset(s.io.name for s in _SEED_TABLE if not s.about_source)


def _versions(
    source: KSource | KChoice,
    memo: dict[int, frozenset[Candidate]] | None = None,
    selected: Mapping[int, str] | None = None,
) -> frozenset[Candidate]:
    """The candidates a bound input can read on some path (a seed reads the source text).

    Memoized by ``id`` of each ``KChoice``: arms that all leave an output alone share one alternative, so sequential
    branches form a DAG whose paths double per branch. Not by value: a ``KChoice``'s own hash walks the same DAG.
    A walk can fix some arm selections; its memo is specific to those selections.
    """
    if not isinstance(source, KChoice):
        return frozenset({SOURCE_TEXT if source.node is None else NodeText(source.node)})
    memo = {} if memo is None else memo
    if id(source) not in memo:
        memo[id(source)] = frozenset().union(
            *(
                _versions(alt, memo, selected)
                for selector, arm, alt in source.alternatives
                if selected is None or selected.get(selector, arm) == arm
            )
        )
    return memo[id(source)]


def _covering(ops: _Flattened, plan: KPlan, finals: frozenset[Candidate]) -> dict[Candidate, frozenset[int]]:
    """Per final candidate, the verifiers whose every declared subject derives from it on some path, by
    :func:`_derives` in its admission mode; rejects a verifier subject that is invalid or about no candidate."""
    covering: dict[Candidate, set[int]] = {f: set() for f in finals}
    memo: dict[Hashable, frozenset[Candidate]] = {}

    for i, (name, op) in enumerate(ops):
        read = {input_name: _derives(plan, source, memo) for input_name, source in plan.sources[i].items()}
        if op.subject and not op.is_verifier:
            raise GraphRejection("verifier_subject_invalid", f"{name}: not a verifier")
        if op.is_verifier and op.checks and not op.subject:
            raise GraphRejection("verifier_subject_invalid", f"{name}: undeclared")
        for port in op.subject:
            input_name = port.name
            if port not in op.inputs:
                raise GraphRejection("verifier_subject_invalid", f"{name}.{input_name}: not an input")
            if not read.get(input_name):
                raise GraphRejection("verifier_subject_invalid", f"{name}.{input_name}: about no candidate")
        for f in finals:
            if op.subject and all(f in read[port.name] for port in op.subject):
                covering[f].add(i)
    return {f: frozenset(v) for f, v in covering.items()}


_NOT_ENTERED = frozenset({KStatus.PENDING, KStatus.SKIPPED, KStatus.BLOCKED})


def _reached(row: KRow, rounds: tuple[int, ...]) -> int:
    return max((i + 1 for i, b in enumerate(rounds) if row.status[b] not in _NOT_ENTERED), default=0)


def _final_candidate(p: PreparedProtection, row: KRow) -> Candidate | None:
    """``row``'s final candidate: the source text or a node's ``text``; None on an unselected path."""
    source = resolve(row, p.plan.exits["text"])
    return None if source is None else SOURCE_TEXT if source.node is None else NodeText(source.node)


def _derives(
    plan: KPlan, source: KSource | KChoice, memo: dict[Hashable, frozenset[Candidate]], row: KRow | None = None
) -> frozenset[Candidate]:
    """The candidate versions ``source`` derives from. The one evidence rule, in two modes.

    Admission (``row`` None) reads every arm of a branch: an output after it derives from what any arm passes on.
    Per path (``row`` given) reads only the arms ``row`` took, and a source off that path derives from nothing. So
    admission's coverage is a superset of any path's: a verifier about a version that is final only on another
    path is counted at admission and on no path.

    A seed derives from the source text when ``_SEED_TABLE`` says it is about it, else from none. Interim rule:
    every output of a text-producing operation derives from the version it emits, so evidence it returns beside
    its text counts as about that text; any other operation's outputs derive from all its inputs.

    ``memo`` holds per node (and, at admission, per ``KChoice`` by ``id``, as in ``_versions``) what it derives
    from, so each is walked once; one memo serves one mode and one row.
    """
    if row is not None:
        found = resolve(row, source)
        if found is None:
            return frozenset()
    elif isinstance(source, KChoice):
        key = ("choice", id(source))
        if key not in memo:
            memo[key] = frozenset().union(*(_derives(plan, alt, memo) for _, _, alt in source.alternatives))
        return memo[key]
    else:
        found = source
    if found.node is None:
        return frozenset() if found.output in _NO_CANDIDATE_SEEDS else frozenset({SOURCE_TEXT})
    node = found.node
    if node not in memo:
        if "text" in plan.nodes[node].outputs:
            memo[node] = frozenset({NodeText(node)})
        else:
            memo[node] = frozenset().union(*(_derives(plan, s, memo, row) for s in plan.sources[node].values()))
    return memo[node]


def _covers(
    p: PreparedProtection,
    row: KRow,
    verifier: int,
    final: Candidate,
    subject: tuple[str, ...],
    memo: dict[Hashable, frozenset[Candidate]],
) -> bool:
    """Whether every subject input of ``verifier``, resolved on the arms ``row`` took, derives from ``final``.

    Admission's coverage is a union over every path; this is the check for the path the target actually took.
    """
    sources = p.plan.sources[verifier]
    return bool(subject) and all(final in _derives(p.plan, sources[input_name], memo, row) for input_name in subject)
