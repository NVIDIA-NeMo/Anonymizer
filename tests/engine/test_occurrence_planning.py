# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical ownership, dependency checks and receipt verification for Substitute."""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock, patch

import pytest

import anonymizer as a
from anonymizer import graph as g
from anonymizer.engine.constants import COL_FINAL_ENTITIES, COL_REPLACED_TEXT, COL_TEXT, RECORD_ID_COLUMN
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.ndd.model_loader import load_default_model_selection
from anonymizer.engine.replace import occurrence_plan as planning
from anonymizer.engine.replace import route
from anonymizer.engine.replace.replace_runner import ReplacementWorkflow
from anonymizer.engine.replace.session_use import SessionPlan
from tests.engine.slot_answers import SlotAnswers
from tests.engine.test_substitute_record_route import CONFIGS, _frame


@pytest.mark.parametrize("stable", [False, True])
def test_one_inventory_retains_partial_owner_answers_and_attempts(stable: bool) -> None:
    scope = g.GraphScope()
    first, sibling, other = (scope.datum(t) for t in ("Lee and Kai", "Lee", "Lee"))
    targets = (first, sibling, other)
    graph = g.ProtectionGraph(scope, targets, records=(scope.record((first, sibling)), scope.record((other,))))
    by_target = {
        first: (g.Mention(first, g.Span(8, 11), "name"), g.Mention(first, g.Span(0, 3), "name")),
        sibling: (g.Mention(sibling, g.Span(0, 3), "name"),),
        other: (g.Mention(other, g.Span(0, 3), "name"),),
    }
    bindings = planning.bind(
        (m for ms in by_target.values() for m in ms), (), "session" if stable else "record", record_of=graph.record_of
    )
    with patch.object(planning, "slot_of", wraps=planning.slot_of) as resolved:
        plan = planning.OccurrencePlan.prepare(targets, by_target, bindings)
        requests = plan.requests(stable=stable)
        assert [q.target for q in requests] == ([first] if stable else [first, other])
        assert [shown for _, _, shown in requests[0].entries.values()] == ["Lee", "Kai"]
        plan.receive(requests[0], {"c1": "Maya"}, {("0", "c1")})
        assert not plan.complete(first) and plan.complete(sibling)
        assert plan.complete(other) == stable
        local, values = plan.served(sibling)
        assert values == {"c1": "Maya"}
        assert local.origins["c1"] == planning.WinningAnswer(first, "0", 1, "c1", "Lee", "Maya")
        if not stable:
            plan.receive(requests[1], {"c1": "Nina"})
            assert plan.served(other)[1] == {"c1": "Nina"}
        assert resolved.call_count == 4


def _detect(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    return (a.DetectedSpan(0, 3, "first_name", view.text[:3]),)


@pytest.mark.parametrize("pooled", [False, True])
def test_restored_mixed_scope_only_requests_the_conflicting_use(pooled: bool) -> None:
    sdk = a.Anonymizer()
    session = g.Session(stable_replacements=True)
    strategy = a.Substitute(consistency="session", fallback_pool={"first_name": ("Nina",)} if pooled else {})
    names = a.Detect(entity_labels=["first_name"])
    seed = a.bind([{"id": "seed", "x": "Lee"}], fields=["x"])
    sdk.execute(
        seed.detect(names, detector=_detect).replace(strategy, proposer=lambda _: {"c1": "Maya"}), session=session
    )
    restored = g.Session.restore(g.SessionSnapshot.from_bytes(session.snapshot().to_bytes()))
    inputs = a.bind([{"id": "t", "clear": "Lee", "conflict": "Lee near Maya"}], fields=["clear", "conflict"])
    proposer = Mock(return_value={"c1": "Lee"})
    result = sdk.execute(inputs.detect(names, detector=_detect).replace(strategy, proposer=proposer), session=restored)
    assert result.released["t"]["clear"] == "Maya"
    replacement = "Nina" if pooled else "[SUBSTITUTE_FIRST_NAME_1]"
    assert result.released["t"]["conflict"] == f"{replacement} near Maya"
    proposer.assert_called_once()
    assert proposer.call_args.args[0].source.name == "conflict"
    assert proposer.call_args.args[0].attempt == 0
    check = Mock(side_effect=AssertionError("A local fallback must not replace a durable answer"))
    assert sdk.execute(
        seed.detect(names, detector=_detect).replace(strategy, proposer=check), session=restored
    ).released == {"seed": {"x": "Maya"}}


@pytest.mark.parametrize("fault", ["pool", "provenance"])
def test_failed_receipt_verification_cannot_publish_a_pool_decision(fault: str) -> None:
    sdk = a.Anonymizer()
    session = g.Session(stable_replacements=True)
    source = a.bind([{"id": "t", "x": "Lee"}], fields=["x"])
    strategy = a.Substitute(consistency="session", fallback_pool={"first_name": ("Nina",)})
    plan = source.detect(a.Detect(entity_labels=["first_name"]), detector=_detect).replace(
        strategy, proposer=lambda _: {"c1": "Lee"}
    )
    before = session.snapshot().to_bytes()
    fail = (
        patch.object(SessionPlan, "valid_pool", return_value=False)
        if fault == "pool"
        else patch.object(route, "_receipt_starts", side_effect=[{"local_starts": (0,)}, {}, {}])
    )
    with fail as forged:
        result = sdk.execute(plan, session=session)
        assert forged.called
    assert not result.released and session.snapshot().to_bytes() == before


@pytest.mark.parametrize("predetected", [True, False])
def test_direct_engine_pool_uses_session_guards_even_for_a_prefiltered_drop(predetected: bool) -> None:
    frame = _frame(("Maya was here", []), ("Lee", [("Lee", "first_name")]))
    frame.at[0, COL_FINAL_ENTITIES] = {"entities": "malformed"}
    strategy = a.Substitute(consistency="session", fallback_pool={"first_name": ("Maya", "Nina")})
    sender = SlotAnswers({"Lee": "Lee"})
    runner = ReplacementWorkflow(llm_workflow=sender)
    selected = load_default_model_selection().replace
    detect = Mock(return_value=DetectionFrame(frame, [], (0, 1)))

    def apply(session: g.Session | None) -> str:
        if predetected:
            result = runner.run(
                frame, replace_method=strategy, model_configs=CONFIGS, selected_models=selected, session=session
            )
        else:
            result = runner.run_with_detection(
                frame[[COL_TEXT, RECORD_ID_COLUMN]],
                detect=detect,
                replace_method=strategy,
                model_configs=CONFIGS,
                selected_models=selected,
                session=session,
            )
        assert len(result.failed_records) == 1
        assert not result.placeholder_counts
        return result.dataframe[COL_REPLACED_TEXT].item()

    with pytest.raises(a.InvalidConfigError):
        apply(g.Session(stable_replacements=False))
    assert not sender.calls and not detect.called
    assert apply(None) == "Nina"
    assert apply(g.Session(stable_replacements=True)) == "Nina"
    assert len(sender.calls) == 2


@pytest.mark.parametrize("fault", ["duplicate", "extra", "bool", "float", "foreign", "basis", "value", "empty"])
def test_malformed_use_receipts_do_not_commit_a_session(fault: str) -> None:
    frame = _frame(("Lee met Kai", [("Lee", "first_name"), ("Kai", "first_name")]))
    if fault == "empty":
        frame = _frame(("No names", []))
    session = g.Session(stable_replacements=True)
    runner = ReplacementWorkflow(llm_workflow=SlotAnswers({"Lee": "Maya", "Kai": "Nina"}))
    project = route._use_output

    def corrupt(*args: Any, **kwargs: Any) -> dict[str, Any]:
        output = project(*args, **kwargs)
        rows = output["uses"]["uses"]
        if fault == "duplicate":
            rows[1] = rows[0].copy()
        elif fault == "extra":
            rows.insert(0, dict(rows[0], basis="held"))
        elif fault == "empty":
            rows.append(dict(start=0, end=2, label="first_name", slot="no", basis="proposal", value="Jo"))
        else:
            rows[0].update(
                {
                    "bool": {"start": False},
                    "float": {"end": 3.0},
                    "foreign": {"start": 20, "end": 23},
                    "basis": {"basis": "unknown"},
                    "value": {"value": None},
                }[fault]
            )
        return output

    with patch.object(route, "_use_output", side_effect=corrupt):
        result = runner.run_with_detection(
            frame[[COL_TEXT, RECORD_ID_COLUMN]],
            detect=lambda _: DetectionFrame(frame, [], (0,)),
            replace_method=a.Substitute(consistency="session"),
            model_configs=CONFIGS,
            selected_models=load_default_model_selection().replace,
            session=session,
        )
    assert result.outcomes and not result.outcomes[0].protected
    assert session.size == 0
