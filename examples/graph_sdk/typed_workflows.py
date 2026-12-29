# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use the installed Python API from an application.

Run this file for a local example with two invented fields. The three stock functions
take a configured client and can send selected text to model providers. These fixtures
assume a ticket reference is safe to retain. Real tickets need their own policy.
Set NEMO_TELEMETRY_ENABLED=false before starting Python to opt out of run telemetry.
Keep observations, diagnostic fields and Session state private. Export only released rows.
"""

from __future__ import annotations

import re

import anonymizer as a
from anonymizer import graph as g


def names() -> a.Detect:
    return a.Detect(entity_labels=["first_name"], builtin_regexes=False)


def stock_redact(sdk: a.Anonymizer, data: a.BoundInput) -> a.BoundResult:
    return sdk.execute(sdk.stock(data.detect(names()).replace(a.Redact())))


def stock_substitute(sdk: a.Anonymizer, data: a.BoundInput) -> a.BoundResult:
    return sdk.execute(sdk.stock(data.detect(names()).replace(a.Substitute())))


def stock_rewrite(sdk: a.Anonymizer, data: a.BoundInput) -> a.BoundResult:
    return sdk.execute(sdk.stock(data.detect(names()).rewrite(a.Rewrite())))


def custom_detector(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    """Find the one name used in these synthetic tickets."""
    return tuple(
        a.DetectedSpan(match.start(), match.end(), "first_name", match.group())
        for match in re.finditer(r"\bAlice Smith\b", field.text)
    )


def custom_proposer(request: a.Proposal) -> dict[str, str]:
    """Answer fresh requests by alias. One answer can cover multiple occurrences."""
    vocabulary = {"Alice Smith": "Maya Reed"}
    return {entry.alias: vocabulary[entry.value] for entry in request.entries}


def check_reference(review: a.RewriteReview) -> a.RewriteFinding:
    """Withhold a rewrite that changed the authorized reference list."""

    def references(text: str) -> list[str]:
        return re.findall(r"\bT-\d+\b", text)

    same = references(review.source) == references(review.candidate)
    return review.finding(same, reason="" if same else "ticket references changed")


def reviewed_rewrite(
    sdk: a.Anonymizer, data: a.BoundInput, *, evaluator: a.RewriteEvaluator = check_reference
) -> a.BoundResult:
    """Rewrite needs fresh detection and runs its stock judges alongside the callback."""
    analysis = data.detect(names(), detector=custom_detector)
    return sdk.execute(sdk.stock(analysis.rewrite(a.Rewrite(evaluator=evaluator))))


def count_mentions(field: a.AssessmentInput) -> int | None:
    if field.observation.coverage != "complete":
        return None
    return len(field.mentions)


def check_names(text: str, assess: g.Assessor) -> g.Assessment:
    return assess("alice smith" not in text.casefold())


def checked_substitute(
    sdk: a.Anonymizer, analysis: a.DetectionPlan[a.BoundInput], proposer: a.Proposer
) -> g.StockWorkflow:
    """Add a required check before the SDK decides whether the entire ticket can release."""
    plan = analysis.replace(a.Substitute(consistency="session"), proposer=proposer)
    verify = g.Operation.verifier("review", check_names, inputs=(g.TEXT,), subject=(g.TEXT,), checks=("name_absent",))
    return sdk.stock(plan).verify(verify)


def branch(
    sdk: a.Anonymizer,
    data: a.BoundInput,
    session: g.Session,
    *,
    detector: a.Detector = custom_detector,
    proposer: a.Proposer = custom_proposer,
) -> tuple[a.BoundResult, a.BoundResult]:
    """Assess and then substitute with a single detector pass over the selected fields."""
    analysis = data.detect(names(), detector=detector)
    observation = sdk.execute(analysis)
    report = sdk.execute(analysis.assess(count_mentions), observation=observation)
    recipe = checked_substitute(sdk, analysis, proposer)
    result = sdk.execute(recipe, session=session, observation=observation)
    return report, result


def local_graph(text: str) -> str | None:
    """Build a separate workflow that hides ticket references, with its own verifier."""
    scope = g.GraphScope()
    target = scope.datum(text)
    graph = g.ProtectionGraph(scope, (target,))
    references = re.compile(r"\bT-\d+\b")

    def hide(text: str) -> str:
        return references.sub("[ticket]", text)

    def check(text: str, assess: g.Assessor) -> g.Assessment:
        return assess(references.search(text) is None)

    remove = g.Operation("remove", hide)
    verify = g.Operation.verifier("review", check, (g.TEXT,), subject=(g.TEXT,), checks=("no_reference",))
    workflow = g.Workflow("tickets", (remove, verify), requires=("no_reference",))
    result = g.protect(g.prepare(graph, workflow))
    return result.protected.get(target)


def main() -> None:
    rows = [{"id": 1, "subject": "Alice Smith", "body": "Alice Smith met a colleague. Reference T-17."}]
    data = a.bind(rows, fields=["subject", "body"])
    sdk = a.Anonymizer(data_designer_run_config=a.RunConfig(otel_metrics_port=None))
    report, result = branch(sdk, data, g.Session(stable_replacements=True))
    print("Names found in the body", report.field(1, "body").assessment)
    for occurrence in result.field(1, "body").occurrences:
        if occurrence.substitution:
            print("Assignment source", occurrence.substitution.basis)
    if 1 in result.released:
        print("Released ticket", result.released[1])
    print("Separate reference example", local_graph("See T-17."))


if __name__ == "__main__":
    main()
