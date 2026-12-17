# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A record withheld at the detect step still restricts the call's substitutes.

Record A, "ZX9917 or ZX9917" with only the first occurrence spanned, fails at ``detect`` with ``unspanned_value``.
Record B's model reply equals A's account number, so B gets a placeholder: in record mode, under a stable Session and
on a call after a Session restore. The control spans both occurrences: A is released and B is still refused. A row
whose entity payload is malformed fails at ``replace`` and contributes nothing to the identifiers."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig

from anonymizer.config.anonymizer_config import AnonymizerConfig, TextRecord, TextRecordsInput
from anonymizer.config.models import ReplaceModelSelection
from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_REPLACED_TEXT,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.result import DetectedSpan, DetectionFrame
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.replace.replace_runner import ReplacementWorkflow
from anonymizer.graph import SessionSnapshot
from anonymizer.interface.anonymizer import Anonymizer
from tests.engine.test_inner_identifier_refusal import _Backend, _Detector

A_TEXT = "ZX9917 or ZX9917"
B_TEXT = "QR3344"
FIRST = DetectedSpan(0, 6, "account_number", "ZX9917")
SECOND = DetectedSpan(10, 16, "account_number", "ZX9917")
B_SPAN = DetectedSpan(0, 6, "account_number", "QR3344")
REPLIES = {"QR3344": "ZX9917", "ZX9917": "AB0001"}


def _run(
    a_spans: tuple[DetectedSpan, ...], records: list[tuple[str, str]], session: Session | None
) -> tuple[dict[str, tuple[str, bool]], dict[str, str], _Backend]:
    anonymizer = Anonymizer(detection_workflow=_Detector({A_TEXT: a_spans, B_TEXT: (B_SPAN,)}, {}))
    backend = _Backend(REPLIES)
    cast(Any, anonymizer._replace_runner)._llm_workflow._backend = backend
    data = TextRecordsInput(records=[TextRecord(id=rid, text=text) for rid, text in records])
    result = anonymizer.run(config=AnonymizerConfig(replace=Substitute()), data=data, session=session)
    column = next(c for c in result.dataframe.columns if c.endswith("_replaced"))
    out = {
        rid: (result.dataframe[column].iloc[i], any(r.placeholder for r in result.replacement_map(i)))
        for i, rid in enumerate(result.dataframe["id"])
    }
    return out, {f.record_id: f"{f.step}:{f.reason}" for f in result.failed_records}, backend


@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable"])
def test_a_record_withheld_at_detect_still_refuses_its_value_to_another_record(stable: bool) -> None:
    session = Session(stable_replacements=True) if stable else None
    out, failed, backend = _run((FIRST,), [("A", A_TEXT), ("B", B_TEXT)], session)
    assert failed == {"A": "detect:unspanned_value"}
    b_output, b_placeholder = out["B"]
    assert b_placeholder and b_output.startswith("[SUBSTITUTE_ACCOUNT_NUMBER")
    assert backend.offered == [[["QR3344"]]]  # the withheld record is never offered


@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable"])
def test_control_both_occurrences_spanned_releases_a_and_refuses_b(stable: bool) -> None:
    session = Session(stable_replacements=True) if stable else None
    out, failed, _ = _run((FIRST, SECOND), [("A", A_TEXT), ("B", B_TEXT)], session)
    assert not failed
    assert out["A"] == ("AB0001 or AB0001", False)
    assert out["B"][1]


def test_a_held_substitute_is_refused_after_a_restore_when_a_withheld_record_claims_it() -> None:
    session = Session(stable_replacements=True)
    first, _, _ = _run((FIRST,), [("B", B_TEXT)], session)
    assert first["B"] == ("ZX9917", False)
    restored = Session.restore(SessionSnapshot.from_bytes(session.snapshot().to_bytes()))
    out, failed, _ = _run((FIRST,), [("A", A_TEXT), ("B", B_TEXT)], restored)
    assert failed == {"A": "detect:unspanned_value"}
    assert out["B"][1]


def test_a_malformed_entity_payload_fails_its_record_and_restricts_nothing(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    malformed = {"entities": [{"value": "ZX9917", "label": None, "start_position": 0, "end_position": 6}]}
    b_entities = {"entities": [{"value": "QR3344", "label": "account_number", "start_position": 0, "end_position": 6}]}
    frame = pd.DataFrame(
        {
            COL_TEXT: [A_TEXT, B_TEXT],
            COL_FINAL_ENTITIES: [malformed, b_entities],
            COL_ENTITIES_BY_VALUE: [
                {"entities_by_value": [{"value": "ZX9917", "labels": ["account_number"]}]},
                {"entities_by_value": [{"value": "QR3344", "labels": ["account_number"]}]},
            ],
            RECORD_ID_COLUMN: ["A", "B"],
        }
    )
    llm_workflow = LlmReplaceWorkflow(adapter=cast(Any, None))
    cast(Any, llm_workflow)._backend = _Backend(REPLIES)
    result = ReplacementWorkflow(llm_workflow=llm_workflow).run_with_detection(
        frame,
        detect=lambda df: DetectionFrame(df, [], tuple(range(len(df)))),
        replace_method=Substitute(),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )
    assert [(f.record_id, f.step) for f in result.failed_records] == [("A", "replace")]
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["B"]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["ZX9917"]


class _PreSessionMaps(LlmReplaceWorkflow):
    """A map workflow override written before ``session`` and ``restricting`` existed."""

    def generate_validated_maps(  # ty: ignore[invalid-method-override]
        self,
        dataframe: pd.DataFrame,
        *,
        model_configs: list[ModelConfig],
        selected_models: ReplaceModelSelection,
        instructions: str | None = None,
        entities_column: str = COL_ENTITIES_BY_VALUE,
        preview_num_records: int | None = None,
        consistency: str = "record",
    ) -> Any:
        return super().generate_validated_maps(
            dataframe,
            model_configs=model_configs,
            selected_models=selected_models,
            instructions=instructions,
            entities_column=entities_column,
            preview_num_records=preview_num_records,
            consistency=cast(Any, consistency),
        )


def test_a_pre_session_map_override_runs_with_a_withheld_record_and_skips_its_restriction() -> None:
    detector = _Detector({A_TEXT: (FIRST,), B_TEXT: (B_SPAN,)}, {})
    base = Anonymizer(detection_workflow=detector)
    maps = _PreSessionMaps(adapter=cast(Any, base)._adapter)
    cast(Any, maps)._backend = _Backend(REPLIES)
    anonymizer = Anonymizer(detection_workflow=detector, replace_runner=ReplacementWorkflow(llm_workflow=maps))
    data = TextRecordsInput(records=[TextRecord(id="A", text=A_TEXT), TextRecord(id="B", text=B_TEXT)])
    result = anonymizer.run(config=AnonymizerConfig(replace=Substitute()), data=data)
    assert [(f.record_id, f.step, f.reason) for f in result.failed_records] == [("A", "detect", "unspanned_value")]
    column = next(c for c in result.dataframe.columns if c.endswith("_replaced"))
    assert result.dataframe[column].tolist() == ["ZX9917"]  # the documented limit: an override is not restricted
