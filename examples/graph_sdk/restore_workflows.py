# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Continue a checked Substitute workflow on a new batch, using only the public SDK.

Run this file locally. Only two invented names and a single order prefix are recognized.
Set NEMO_TELEMETRY_ENABLED=false before starting Python to opt out of run telemetry.
Keep observation data, diagnostic candidates and snapshot bytes private.
"""

from __future__ import annotations

import re

import anonymizer as a
from anonymizer import graph as g


def find_names(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    return tuple(
        a.DetectedSpan(match.start(), match.end(), "first_name", match.group())
        for match in re.finditer(r"\b(?:Ava|Leo)\b", field.text)
    )


def offer_names(request: a.Proposal) -> dict[str, str]:
    choices = {"Ava": "Nora", "Leo": "Iris"}
    return {entry.alias: choices[entry.value] for entry in request.entries}


def no_order(text: str, assess: g.Assessor) -> g.Assessment:
    return assess("OR-" not in text, "order_present")


def protect_batch(
    sdk: a.Anonymizer,
    data: a.BoundInput,
    session: g.Session,
    *,
    proposer: a.Proposer = offer_names,
) -> a.BoundResult:
    """Run detection once for assessment and protection, with a required final check."""
    policy = a.Detect(entity_labels=["first_name"], builtin_regexes=False)
    detection = data.detect(policy, detector=find_names)
    observed = sdk.execute(detection)
    report = sdk.execute(detection.assess(lambda field: field.observation.coverage), observation=observed)
    if any(field.assessment != "complete" for field in report.fields):
        raise ValueError("Review the incomplete detection before processing this batch.")

    plan = detection.replace(a.Substitute(consistency="session"), proposer=proposer)
    check = g.Operation.verifier("review", no_order, (g.TEXT,), subject=(g.TEXT,), checks=("order_absent",))
    workflow = sdk.stock(plan).verify(check)
    return sdk.execute(workflow, session=session, observation=observed)


def main() -> None:
    sdk = a.Anonymizer(data_designer_run_config=a.RunConfig(otel_metrics_port=None))
    history = g.Session(stable_replacements=True)
    notes = a.bind([{"id": 1, "note": "Ava called."}, {"id": 2, "note": "Leo asked about OR-19."}], fields=["note"])
    first = protect_batch(sdk, notes, history)
    print("Released in batch one", len(first.released))
    print("Assignments saved", history.size)

    saved = history.snapshot().to_bytes()
    restored = g.Session.restore(g.SessionSnapshot.from_bytes(saved))
    more = a.bind([{"id": 3, "note": "Ava called Leo."}], fields=["note"])
    second = protect_batch(sdk, more, restored)
    print("Released in batch two", len(second.released))
    if second.session_changes is not None:
        print("Assignments reused", second.session_changes.reused)
        print("Assignments added", second.session_changes.added)


if __name__ == "__main__":
    main()
