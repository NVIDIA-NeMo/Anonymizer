# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admission and projection of detection-only plans and explicit observation reuse."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pandas as pd
import pytest

import anonymizer as a
from anonymizer import graph as g
from anonymizer.engine.constants import RECORD_ID_COLUMN
from anonymizer.interface import anonymizer as facade
from anonymizer.interface.observation import Observation

_POLICY = a.Detect(entity_labels=["first_name"], builtin_regexes=False)


class _Detector:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def run(self, dataframe: pd.DataFrame, **_: object) -> a.DetectorResult:
        inputs = dataframe[RECORD_ID_COLUMN].tolist()
        self.calls.append(inputs)
        return a.DetectorResult(tuple(a.DetectorRow(key, ()) for key in inputs))


def test_observe_and_execute_detect_only_have_no_release_or_hidden_reuse() -> None:
    source = a.bind([{"id": 3, "a": "one", "b": "two"}], fields=["a", "b"])
    detector = _Detector()
    client = a.Anonymizer(detection_workflow=detector)
    plan = source.detect(_POLICY)
    with patch.object(client, "_run_internal") as protect, patch.object(client, "_maybe_emit_telemetry") as emit:
        one = client.observe(data=source, detect=_POLICY)
        two = client.execute(plan)
        assert isinstance(one, Observation) and isinstance(two, Observation)
        assert one is not two
        execute: Any = client.execute
        with pytest.raises(a.InvalidConfigError):
            execute(plan, session=g.Session())
        with pytest.raises(a.InvalidConfigError):
            execute(plan, observation=one)
        assert detector.calls == [["0", "1"], ["0", "1"]]
        protect.assert_not_called()
        emit.assert_not_called()
    assert client.execute(plan.replace(a.Redact()), observation=one).released[3]["a"] == "one"
    assert len(detector.calls) == 2
    client.execute(plan.replace(a.Redact()))
    assert len(detector.calls) == 3


@pytest.mark.parametrize("blank", [True, False])
def test_trace_detect_plan_keeps_blank_positions_and_requires_the_original_selection(blank: bool) -> None:
    detector = _Detector()
    client = a.Anonymizer(detection_workflow=detector)
    source = a.bind_traces([[" ", "" if blank else "two"]], select=[()])
    plan = source.detect(_POLICY)
    observed = client.execute(plan)
    assert isinstance(observed, Observation)
    result = client.execute(plan.replace(a.Redact()), observation=observed)
    assert result.traces == source.traces
    assert not result.withheld
    other = a.bind_traces(source.traces, select=[(1,)])
    with pytest.raises(a.InvalidConfigError):
        client.run(config=a.AnonymizerConfig(detect=_POLICY, replace=a.Redact()), data=other, observation=observed)
    with pytest.raises(a.InvalidConfigError, match="bound fields"):
        client.observe(data=source, detect=_POLICY, detector=Mock())
    assert detector.calls == ([] if blank else [["1"]])


def test_observe_registered_identities_without_implicitly_assessing_them() -> None:
    source = a.bind([{"id": "t", "name": "Alice"}], fields=["name"])
    name = g.Identity(source.datum("t", "name"), g.Span(0, 5), g.SubjectKey("owner"))
    detector = Mock(return_value=(a.DetectedSpan(0, 5, "first_name", "Alice"),))
    plan = source.detect(_POLICY, detector=detector).resolve(declarations=(name,))
    client = a.Anonymizer()
    observed = client.execute(plan)
    assert isinstance(observed, Observation)
    with pytest.raises(a.InvalidConfigError, match="require Substitute"):
        client.execute(plan.assess(lambda _: True), observation=observed)
    answer = client.execute(
        plan.replace(a.Substitute(), proposer=lambda r: {e.alias: "Taylor" for e in r.entries}), observation=observed
    )
    assert answer.released["t"]["name"] == "Taylor"
    detector.assert_called_once()


def test_unsupported_observation_routes_are_refused_before_read_or_execution(tmp_path: Path) -> None:
    client = a.Anonymizer()
    detector = Mock(return_value=())
    source = a.bind([{"id": "t", "name": "Alice"}], fields=["name"])
    plan = source.detect(_POLICY, detector=detector)
    observed = client.execute(plan)
    detector.assert_called_once()
    path = tmp_path / "source.csv"
    path.write_text("text\nAlice\n")
    inputs: tuple[Any, ...] = (
        a.AnonymizerInput(source=str(path)),
        a.TextRecordsInput(records=[a.TextRecord(id="t", text="Alice")]),
    )
    config = a.AnonymizerConfig(detect=_POLICY, replace=a.Redact())
    with (
        patch.object(facade, "read_input") as read,
        patch.object(client, "_run_internal") as protect,
        patch.object(client, "_maybe_emit_telemetry") as emit,
    ):
        for data in inputs:
            with pytest.raises(a.InvalidConfigError):
                client.observe(data=data, detect=_POLICY)
            with pytest.raises(a.InvalidConfigError):
                client.run(data=data, config=config, observation=observed)
        preview: Any = client.preview
        with pytest.raises(TypeError):
            preview(data=source, config=config, observation=observed)
        with pytest.raises(a.InvalidConfigError, match="Rewrite"):
            client.execute(plan.rewrite(a.Rewrite()), observation=observed)
        with patch.object(client._replace_runner, "run") as opaque, pytest.raises(a.InvalidConfigError, match="stock"):
            client.execute(plan.replace(a.Redact()), observation=observed)
        opaque.assert_not_called()
        detector.assert_called_once()
        emit.assert_not_called()
        read.assert_not_called()
        protect.assert_not_called()


def test_legacy_overrides_receive_no_observation_keyword() -> None:
    client = a.Anonymizer()
    plan = a.bind([{"id": "t", "name": "Alice"}], fields=["name"]).detect(_POLICY, detector=lambda _: ())
    with (
        patch.object(client, "run", wraps=client.run) as run,
        patch.object(client, "assess", wraps=client.assess) as assess,
        patch.object(client, "_run_internal", wraps=client._run_internal) as internal,
        patch.object(client, "_run_internal_impl", wraps=client._run_internal_impl) as impl,
    ):
        client.execute(plan.assess(lambda _: True))
        client.execute(plan.replace(a.Redact()))
    for method in (run, assess, internal, impl):
        method.assert_called_once()
        assert "observation" not in method.call_args.kwargs
        assert "replay" not in method.call_args.kwargs


@pytest.mark.parametrize("other_client", [False, True])
@pytest.mark.parametrize("change", ["selection", "model"])
def test_workflow_identity_alone_does_not_authorize_reuse(other_client: bool, change: str) -> None:
    workflow = _Detector()
    issuer = a.Anonymizer(detection_workflow=workflow)
    client = a.Anonymizer(detection_workflow=workflow) if other_client else issuer
    source = a.bind([{"id": "t", "name": "Alice"}], fields=["name"])
    plan = source.detect(_POLICY)
    observed = issuer.execute(plan)
    if change == "selection":
        selection = client._selected_models.detection
        selection.entity_validator.append(selection.entity_validator[0])
    else:
        model = client._model_configs[0]
        client._model_configs[0] = model.model_copy(update={"model": "changed"})
    check = Mock()
    with pytest.raises(a.InvalidConfigError):
        client.execute(plan.assess(check), observation=observed)
    check.assert_not_called()
    assert workflow.calls == [["0"]]
