# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one recipe on a configured Anonymizer. Pick either the task or the composed form.

With a configured client named sdk, first preview your fields as shown in the bound workflows guide.
Then run a single recipe on your data.

    tickets = [{"id": "t", "subject": "Alice", "body": "Alice called Alice at a@example.test."}]
    result = substitute(sdk, tickets, composed=True)
    approved = result.released.get("t")

These examples have narrow detection policies for synthetic data. The name policy leaves email addresses intact.
Keep source fields, inspection data and snapshots private. See docs/concepts/bound-workflows.md for input shapes.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence

import anonymizer as a
from anonymizer import graph as g

FIELDS = ("subject", "body")
Rows = Sequence[Mapping[str, object]]


def names() -> a.Detect:
    return a.Detect(entity_labels=["first_name"], builtin_regexes=False)


def redact(sdk: a.Anonymizer, rows: Rows, *, composed: bool) -> a.BoundResult:
    """Redact first names in biographies."""
    data = a.bind(rows, fields=["bio"])
    if composed:
        return sdk.execute(data.detect(names()).replace(a.Redact()))
    return sdk.run(config=a.AnonymizerConfig(detect=names(), replace=a.Redact()), data=data)


def hash_email(sdk: a.Anonymizer, rows: Rows, key: str, *, composed: bool) -> a.BoundResult:
    """Hash addresses in contact text using a caller-supplied secret."""
    data = a.bind(rows, fields=["contact"])
    emails = a.Detect(entity_labels=["email"], builtin_regexes=False)
    if composed:
        return sdk.execute(data.detect(emails).replace(a.Hash(key=key)))
    return sdk.run(config=a.AnonymizerConfig(detect=emails, replace=a.Hash(key=key)), data=data)


def substitute(
    sdk: a.Anonymizer,
    rows: Rows,
    *,
    composed: bool,
    fields: tuple[str, ...] = FIELDS,
    session: g.Session | None = None,
    detector: Callable[[a.DetectorInput], tuple[a.DetectedSpan, ...]] | None = None,
    proposer: Callable[[a.Proposal], dict[str, str]] | None = None,
) -> a.BoundResult:
    """Share assignments across selected fields. Supply a stable Session to reuse them across calls."""
    data = a.bind(rows, fields=fields)
    strategy = a.Substitute(consistency="session" if session is not None else "record")
    if composed:
        observations = data.detect(names(), detector=detector)
        return sdk.execute(observations.replace(strategy, proposer=proposer), session=session)
    config = a.AnonymizerConfig(detect=names(), replace=strategy)
    return sdk.run(config=config, data=data, session=session, detector=detector, proposer=proposer)


def declared(
    sdk: a.Anonymizer,
    tickets: Rows,
    subjects: Sequence[tuple[str, str, int, int, str | int]],
    session: g.Session,
    *,
    composed: bool,
    external: bool = False,
) -> a.BoundResult:
    """Use known associations, one (row ID, field, start, end, subject ID) tuple per occurrence."""
    data = a.bind(tickets, fields=FIELDS)
    identities = tuple(
        g.Identity(data.datum(key, field), g.Span(i, j), g.SubjectKey(str(person)))
        for key, field, i, j, person in subjects
    )
    declared_links, accepted_links = ((), identities) if external else (identities, ())
    detect = a.Detect(entity_labels=["first_name", "email"], builtin_regexes=False)
    strategy = a.Substitute(consistency="session")
    if composed:
        analysis = data.detect(detect).resolve(declarations=declared_links, accepted=accepted_links)
        return sdk.execute(analysis.replace(strategy), session=session)
    config = a.AnonymizerConfig(detect=detect, replace=strategy)
    return sdk.run(
        config=config, data=data.resolve(declarations=declared_links, accepted=accepted_links), session=session
    )


def directory(
    sdk: a.Anonymizer,
    rows: Rows,
    customers: Mapping[int | str, Mapping[str, str]],
    session: g.Session,
    *,
    composed: bool,
    infer: bool = False,
) -> a.BoundResult:
    """Match against a customer directory. Requesting unsupported cross-record inference raises an error."""
    data = a.bind(rows, fields=FIELDS, about="customer")
    detect = a.Detect(entity_labels=["first_name", "email"], builtin_regexes=False)
    strategy = a.Substitute(consistency="session")
    if composed:
        analysis = data.detect(detect).resolve(directory=customers, infer_cross_record_identity=infer)
        return sdk.execute(analysis.replace(strategy), session=session)
    config = a.AnonymizerConfig(detect=detect, replace=strategy)
    resolved = data.resolve(directory=customers, infer_cross_record_identity=infer)
    return sdk.run(config=config, data=resolved, session=session)


def book(sdk: a.Anonymizer, rows: Rows, *, composed: bool, budget: int = 1000) -> a.BoundResult:
    """Use overlapping detector views of a single source while retaining whole-book offsets."""
    data = a.bind(rows, fields=["text"])
    detect = a.Detect(entity_labels=["first_name"], builtin_regexes=False, detector_view_chars=budget)
    if composed:
        return sdk.execute(data.detect(detect).replace(a.Substitute()))
    return sdk.run(config=a.AnonymizerConfig(detect=detect, replace=a.Substitute()), data=data)


def chunks(sdk: a.Anonymizer, rows: Rows, *, composed: bool) -> a.BoundResult:
    """Group existing parts by book and order them by seq. Each row keeps its own text and ID."""
    data = a.bind(rows, fields=["text"], group_by="book", order_by="seq")
    if composed:
        return sdk.execute(data.detect(names()).replace(a.Substitute()))
    return sdk.run(config=a.AnonymizerConfig(detect=names(), replace=a.Substitute()), data=data)


def traces(sdk: a.Anonymizer, rows: Rows, *, composed: bool) -> a.TraceResult:
    """Read result.traces for reconstructed events. Audit all unselected paths for sensitive passthrough."""
    data = a.bind_traces(rows, select=[("tool", "inputs"), ("tool", "result")], drop=[("reasoning",)])
    if composed:
        return sdk.execute(data.detect(names()).replace(a.Redact()))
    return sdk.run(config=a.AnonymizerConfig(detect=names(), replace=a.Redact()), data=data)


def assess(
    sdk: a.Anonymizer, tickets: Rows, check: Callable[[a.AssessmentInput], object], *, composed: bool
) -> a.BoundResult:
    """Read result.field(row_id, field_name).assessment and .coverage. This performs no transformation."""
    data = a.bind(tickets, fields=FIELDS)
    if composed:
        return sdk.execute(data.detect(names()).assess(check))
    return sdk.assess(data=data, detect=names(), check=check)


def company_detector(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    """Toy detector for a fixture containing only Alice."""
    return tuple(
        a.DetectedSpan(m.start(), m.end(), "first_name", m.group()) for m in re.finditer(r"\bAlice\b", field.text)
    )


def company_names(request: a.Proposal) -> dict[str, str]:
    """Propose a value for the one unresolved name in each synthetic ticket."""
    return {entry.alias: "Maya" if request.source.row_id == "t" else "Carla" for entry in request.entries}


def report_names(field: a.AssessmentInput) -> str:
    return "found" if field.mentions else "empty"


def export_ticket(result: a.BoundResult, key: str) -> dict[str, str]:
    """Index only released tickets. A withheld or unknown key raises KeyError."""
    return result.released[key]


def explain_field(result: a.BoundResult, key: str, name: str) -> tuple[object, ...]:
    field = result.field(key, name)
    return field.mentions, field.coverage, field.outcome, field.checks


def rewrite(
    sdk: a.Anonymizer,
    tickets: Rows,
    *,
    composed: bool,
    combined: bool,
    evaluator: Callable[[a.RewriteReview], a.RewriteFinding] | None = None,
    repair: Callable[[str, a.RewriteFinding, int], str] | None = None,
) -> a.BoundResult:
    """Pass evaluator=check_email and repair=restore_email only if retaining the address is authorized."""
    data = a.bind(tickets, fields=FIELDS)
    strategy = a.Rewrite(
        use_combined_graph=combined,
        max_repair_iterations=1,
        preserve=("email",) if evaluator is not None else (),
        evaluator=evaluator,
        repair=repair,
    )
    if composed:
        return sdk.execute(data.detect(names()).rewrite(strategy))
    return sdk.run(config=a.AnonymizerConfig(detect=names(), rewrite=strategy), data=data)


def check_email(view: a.RewriteReview) -> a.RewriteFinding:
    if len(view.preserved) != 1:
        return view.finding(None, reason="ambiguous_source")
    expected = view.preserved[0]
    address = view.source[expected.start : expected.end]
    matches = list(re.finditer(r"[A-Za-z]+@example\.test", view.candidate))
    if len(matches) != 1:
        return view.finding(None, reason="missing_or_ambiguous_address", source_span=expected)
    match = matches[0]
    ok = match.group() == address
    return view.finding(
        ok,
        reason="" if ok else "changed_email",
        repair=not ok,
        source_span=expected,
        candidate_span=g.Span(match.start(), match.end()),
    )


def restore_email(candidate: str, finding: a.RewriteFinding, remaining: int) -> str:
    span = finding.candidate_span
    original = finding.original
    if span is None or original is None:
        raise ValueError("No authorized edit")
    return candidate[: span.start] + original + candidate[span.end :]


def exclude_declared_values(data: a.BoundInput, forbidden: Mapping[int | str, tuple[str, ...]]) -> g.Operation:
    """Require a policy for every ticket. Check all its fields, including ones with no detections."""
    terms = {key: tuple(value.casefold() for value in values) for key, values in forbidden.items()}

    def check(text: str, target: g.Datum, assess: g.Assessor) -> g.Assessment:
        policy = terms.get(data.sources[target].row_id)
        if policy is None:
            return assess(None, "missing_policy")
        folded = text.casefold()
        return assess(all(value not in folded for value in policy))

    return g.Operation.verifier(
        "ticket-policy", check, inputs=(g.TEXT, g.TARGET), checks=("declared_values_absent",), subject=(g.TEXT,)
    )
