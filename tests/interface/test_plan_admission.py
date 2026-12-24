# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Directly authored declarations must not silently discard conflicting instructions."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

import anonymizer as a
from anonymizer import graph as g


@pytest.mark.parametrize("stock", [False, True])
@pytest.mark.parametrize(
    "case", ["conflicting", "mismatch", "proposer", "strategy", "assessment", "missing", "invalid"]
)
def test_malformed_plan_precedes_callbacks_and_session(case: str, stock: bool) -> None:
    calls: list[str] = []

    def detect(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        calls.append("detector")
        return (a.DetectedSpan(0, len(field.text), "first_name", field.text),)

    def propose(request: a.Proposal) -> dict[str, str]:
        calls.append("proposer")
        return {entry.alias: "Maya" for entry in request.entries}

    def check(field: a.AssessmentInput) -> bool:
        calls.append("assessment")
        return bool(field.mentions)

    sdk = a.Anonymizer()
    data = a.bind([{"id": 1, "text": "Anne"}], fields=["text"])
    stage: a.DetectionPlan[a.BoundInput] = data.detect(a.Detect(entity_labels=["first_name"]), detector=detect)
    plan: a.Plan[a.BoundInput] = stage.replace(a.Substitute(), proposer=propose)
    assert plan.config is not None
    invalid: Any = {
        "conflicting": replace(plan, check=check),
        "mismatch": replace(plan, detect=a.Detect(entity_labels=["email"])),
        "proposer": replace(stage.replace(a.Redact()), proposer=propose),
        "strategy": replace(plan, config=plan.config.model_copy(update={"rewrite": a.Rewrite()})),
        "assessment": replace(stage.assess(check), proposer=propose),
        "missing": replace(stage.assess(check), check=None),
        "invalid": object(),
    }[case]
    session = g.Session(stable_replacements=True)
    before = session.snapshot().to_bytes()
    with pytest.raises(a.InvalidConfigError):
        sdk.execute(
            sdk.stock(invalid) if stock else invalid, session=None if case in {"assessment", "missing"} else session
        )
    assert calls == [] and session.snapshot().to_bytes() == before


def test_stock_rechecks_runner_before_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = a.Anonymizer()
    plan = a.bind([{"id": 1, "note": "Hello"}], fields=["note"]).detect(a.Detect()).replace(a.Redact())
    stock = sdk.stock(plan)
    monkeypatch.setattr(sdk._replace_runner, "run", lambda: pytest.fail("unexpected override"))
    with pytest.raises(a.InvalidConfigError):
        sdk.stock(plan)
    with pytest.raises(a.InvalidConfigError):
        sdk.execute(stock)


def test_replay_one_declaration_with_independent_release_dependencies() -> None:
    reads: list[a.FieldSource] = []

    def detect(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        reads.append(field.source)
        return ()

    def verify(text: str, assess: g.Assessor) -> g.Assessment:
        return assess(text != "blocked")

    source = a.bind([{"id": i, "note": text} for i, text in enumerate(("blocked", "ok", "ok"))], fields=["note"])
    stage = source.detect(a.Detect(entity_labels=["email"], builtin_regexes=False), detector=detect)
    sdk = a.Anonymizer()
    stock = sdk.stock(stage.replace(a.Redact()))
    gate = g.Operation.verifier("filter", verify, checks=("allowed",), subject=(g.TEXT,))
    verified = stock.verify(gate)
    linked = verified.depend(g.Dependency(source.datum(1, "note"), source.datum(0, "note")))
    assert "allowed" in linked.inspect().requires and "allowed" not in stock.inspect().requires
    assert not reads
    evidence = sdk.execute(stage)
    assert linked.inspect(observation=evidence) == replace(linked.inspect(), reuses_observation=True)
    with pytest.raises(a.InvalidConfigError):
        sdk.stock(stage.rewrite(a.Rewrite())).inspect(observation=evidence)
    with pytest.raises(a.InvalidConfigError):
        sdk.stock(source.detect(a.Detect()).replace(a.Redact())).inspect(observation=evidence)
    assert len(reads) == 3
    assert set(sdk.execute(linked, observation=evidence).released) == {2}
    assert set(sdk.execute(verified, observation=evidence).released) == {1, 2}
    assert set(sdk.execute(stock, observation=evidence).released) == {0, 1, 2}
    assert set(sdk.execute(linked, observation=evidence).released) == {2}
    assert len(reads) == 3


def test_preview_checks_original_binding_before_subsetting() -> None:
    calls: list[a.FieldSource] = []

    def detect(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        calls.append(field.source)
        return ()

    data = a.bind([{"id": i, "note": "same"} for i in range(2)], fields=["note"])
    left, right = data.graph.targets
    config = a.AnonymizerConfig(detect=a.Detect(entity_labels=["email"]), replace=a.Redact())
    with pytest.raises((a.InvalidInputError, a.InvalidConfigError)):
        swapped = replace(data, sources={left: data.sources[right], right: data.sources[left]})
        a.Anonymizer().preview(config=config, data=swapped, num_records=1, detector=detect)
    assert not calls
