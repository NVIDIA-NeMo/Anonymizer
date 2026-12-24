# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observe the facade boundary through public calls, including the CLI's real file adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pandas as pd
import pytest

import anonymizer as a
from anonymizer.engine.constants import RECORD_ID_COLUMN
from anonymizer.interface import anonymizer as facade


class _EmptyDetector:
    def run(self, dataframe: pd.DataFrame, **_: object) -> a.DetectorResult:
        return a.DetectorResult(tuple(a.DetectorRow(key, ()) for key in dataframe[RECORD_ID_COLUMN]))


@pytest.mark.parametrize("assessment", [False, True])
def test_composition_honors_public_overrides_and_bound_identity(assessment: bool) -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 12, "body": "first"}], fields=["body"])
    detector = Mock(return_value=())
    analysis = data.detect(a.Detect(), detector=detector)
    method = "assess" if assessment else "run"
    plan = analysis.assess(lambda _: True) if assessment else analysis.replace(a.Redact())
    with (
        patch.object(sdk, method, wraps=getattr(sdk, method)) as public,
        patch.object(sdk, "_submit", wraps=sdk._submit) as submit,
        patch.object(facade, "read_input", wraps=facade.read_input) as read,
        patch.object(sdk, "_run_internal", wraps=sdk._run_internal) as protect,
        patch.object(sdk, "_maybe_emit_telemetry") as report,
    ):
        result = sdk.execute(plan)
    public.assert_called_once()
    submit.assert_called_once()
    read.assert_called_once()
    detector.assert_called_once()
    assert submit.call_args.args[0].data is data
    assert protect.call_count == report.call_count == int(not assessment)
    if assessment:
        assert result.field(12, "body").assessment is True
        assert not result.released
    else:
        assert protect.call_args.kwargs["binding_graph"].targets[0] is data.datum(12, "body")
        assert result.released[12]["body"] == "first"


def test_assessment_never_opens_unbound_files(tmp_path: Path) -> None:
    sdk = a.Anonymizer()
    source = tmp_path / "unselected.csv"
    source.write_text("text\nfirst\n")
    unbound: Any = a.AnonymizerInput(source=str(source))
    with patch.object(facade, "read_input") as read, pytest.raises(a.InvalidConfigError, match="bound fields"):
        sdk.assess(data=unbound, detect=a.Detect(), check=lambda _: True)
    read.assert_not_called()
