# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification and release of dependent targets."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import cast

from anonymizer.engine.graph_core.admission import PreparedProtection
from anonymizer.engine.graph_core.evidence import Candidate, SourceText, _covers, _final_candidate
from anonymizer.engine.graph_core.kernel import KEntry, KState, KStatus, unit_terminal
from anonymizer.engine.graph_core.result import (
    Advisory,
    ProtectionResult,
    Qualification,
    Reason,
    Retrieval,
    TargetOutcome,
    Terminal,
)
from anonymizer.engine.graph_core.values import Datum
from anonymizer.engine.graph_core.verdicts import Assessment, _fresh

_Verdict = tuple[Terminal, Qualification, list[Reason]]


def _reconcile(
    p: PreparedProtection,
    state: KState,
    retrievals: tuple[Retrieval, ...],
    run: str,
) -> ProtectionResult:
    """Derive outcomes from the final state: ``qualify`` each target, then ``release`` to a fixed point."""
    failures: dict[int, KEntry] = {}
    for e in state.entries:
        if e.status == KStatus.FAILED:
            failures.setdefault(e.unit, e)
    verdicts, advice, consistent = qualify(p, state, run, failures)
    outcomes = release(p, state, verdicts, advice, failures)
    return ProtectionResult(p, state, retrievals, outcomes, consistent)


def qualify(
    p: PreparedProtection, state: KState, run: str, failures: Mapping[int, KEntry]
) -> tuple[list[_Verdict], list[tuple[Advisory, ...]], bool]:
    """Per target: terminal, qualification and reasons from the verdicts on its path, plus advisories.

    A covering verdict attributed to its target but not made by the ``assess`` its call received (see
    ``_assessing``) is stale: it counts as ``stale_assessment`` for a required check and as ``could_not_assess`` for
    an advisory one. An inconsistent invocation qualifies nothing; its reason comes last.
    """
    g = p.graph
    requires = p.workflow.requires
    checks_of = [[c for c in n.op.checks if c in requires] for n in p._nodes]
    advisory_of = [[c for c in n.op.checks if c not in requires] for n in p._nodes]
    subject_of = [tuple(h.name for h in n.op.subject) for n in p._nodes]
    advice: list[tuple[Advisory, ...]] = []
    consistent = True
    verdicts: list[_Verdict] = []
    for u, d in enumerate(g.targets):
        row = state.rows[u]
        status = unit_terminal(row, state.cancelled)
        terminal: Terminal = "success" if status == KStatus.SUCCEEDED else cast(Terminal, status.value)
        reasons: list[Reason] = []
        if terminal != "success":
            failed = failures.get(u)
            reasons.append(Reason(row.closed or (failed.reason if failed else terminal)))
        # Unattributed, foreign or swapped evidence from any verifier destroys attribution.
        assessments = [v for out in row.outputs.values() for v in out.values() if isinstance(v, Assessment)]
        consistent = consistent and all(a.target == d for a in assessments)
        final = _final_candidate(p, row)
        memo: dict[Hashable, frozenset[Candidate]] = {}
        verifiers = [
            i
            for i in sorted(p.covering_verifiers)
            if final is not None and _covers(p, row, i, final, subject_of[i], memo)
        ]
        found: list[Advisory] = []
        for i in verifiers:
            a = row.outputs.get(i, {}).get("assessment")
            if a is None or not advisory_of[i]:
                continue
            status = "passed" if a.satisfied is True else "could_not_assess" if a.satisfied is None else "failed"
            cause = "" if status == "passed" else a.reason
            if a.target == d and not _fresh(a, d, run, i, p._nodes[i].iteration):
                status, cause = "could_not_assess", "stale_assessment"
            found += [Advisory(c, p.names[i], status, cause) for c in advisory_of[i]]
        advice.append(tuple(found))
        qual: Qualification
        if terminal != "success":
            qual = "not_met"
        elif not requires:
            qual = "not_assessed"
        else:
            covered: set[str] = set()
            for i in verifiers:
                a: Assessment | None = row.outputs.get(i, {}).get("assessment")
                if a is None:
                    continue
                name, checks = p.names[i], checks_of[i]
                covered.update(checks)
                if a.target == d and not _fresh(a, d, run, i, p._nodes[i].iteration):
                    reasons += [Reason("stale_assessment", c, name) for c in checks]
                elif a.satisfied is None:
                    reasons += [Reason("could_not_assess", c, name, a.reason) for c in checks]
                elif a.satisfied is not True:
                    reasons += [Reason("failed", c, name, a.reason) for c in checks]
            reasons += [Reason("missing", c) for c in requires if c not in covered]
            qual = "not_met" if reasons else "met"
        verdicts.append((terminal, qual, reasons))
    if not consistent:  # the invocation is the whole call: nothing qualifies
        verdicts = [(t, "not_met", [*rs, Reason("inconsistent_invocation")]) for t, _, rs in verdicts]
    return verdicts, advice, consistent


def release(
    p: PreparedProtection,
    state: KState,
    verdicts: list[_Verdict],
    advice: list[tuple[Advisory, ...]],
    failures: Mapping[int, KEntry],
) -> tuple[TargetOutcome, ...]:
    """Release met targets, then withhold to a fixed point by dependency and release unit, naming ``withheld_by``.

    A met target that ends unreleased gets ``withheld`` (or ``annotation``) as its only reason, appended in place to
    that target's reason list in ``verdicts``.
    """
    g = p.graph
    released = {d for d, (_, q, _) in zip(g.targets, verdicts) if q == "met"}
    if p.workflow.release != "protected":
        released = set()
    # Worklist withholding: each target and each group is withheld at most once.
    dependents: dict[Datum, list[Datum]] = {}
    for dep in g.dependencies:
        dependents.setdefault(dep.on, []).append(dep.dependent)
    units = g.release_units(p.partial_release)
    group_of = {m: i for i, members in enumerate(units) for m in members}
    withheld = [d for d in g.targets if d not in released]
    releasable = set(released)
    withheld_by: dict[Datum, list[Datum]] = {}
    spent: set[int] = set()
    for d in withheld:  # grows while iterating
        i = group_of.get(d, -1)
        members = () if i < 0 or i in spent else units[i]
        spent.add(i)
        for nxt in dependents.get(d, ()):
            if nxt in releasable:
                withheld_by.setdefault(nxt, []).append(d)
        for nxt in (*dependents.get(d, ()), *members):
            if nxt in released:
                released.discard(nxt)
                withheld.append(nxt)
    # A group member withheld only by its group names every member withheld for another cause. Those members
    # share one tuple; each has no entry yet, since a member with an entry is itself a cause.
    shared: dict[Datum, tuple[Datum, ...]] = {}
    for i in spent - {-1}:
        members = units[i]
        causes = tuple(m for m in members if m not in releasable or m in withheld_by)
        cause_set = set(causes)
        shared.update((m, causes) for m in members if m not in cause_set)
    outcomes = []
    for u, (d, (terminal, qual, reasons)) in enumerate(zip(g.targets, verdicts)):
        final = _final_candidate(p, state.rows[u])
        # A source-text final is available only once released: compose and the other reads do not check
        # protection, so a target that failed its checks must not hand back its source text.
        available = (
            d in released
            if isinstance(final, SourceText)
            else final is not None and "text" in state.rows[u].outputs.get(final.node, {})
        )
        if qual == "met" and d not in released and not reasons:
            reasons.append(Reason("withheld" if p.workflow.release == "protected" else "annotation"))
        failed = failures.get(u)
        error = failed.error if failed is not None and terminal != "success" else None
        by = shared.get(d) or tuple(withheld_by.get(d, ()))
        outcomes.append(TargetOutcome(terminal, qual, available, d in released, tuple(reasons), error, by, advice[u]))
    return tuple(outcomes)
