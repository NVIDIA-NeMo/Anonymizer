# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``--consistency`` and ``replace.consistency``: "record" by default, "session" from a flag or a ``--config`` file,
a flag over the file in either direction, and the retired "run" refused. Each invocation starts a fresh Session."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pandas as pd
import pytest

from anonymizer.engine.constants import COL_REPLACEMENT_MAP, COL_TEXT
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.ndd.adapter import NddAdapter, WorkflowRunResult
from anonymizer.interface.anonymizer import Anonymizer
from anonymizer.interface.cli.app import app
from tests.engine.test_replace_session import _Detector, _entities
from tests.interface.cli.test_cli_config_file import _error, _validated, _write

_TWO_RECORDS = ["Alice arrived.", "ALICE left."]


@pytest.fixture
def two_records(tmp_path: Path) -> Path:
    path = tmp_path / "data.csv"
    pd.DataFrame({"text": _TWO_RECORDS}).to_csv(path, index=False)
    return path


@pytest.mark.parametrize(
    ("file", "flag", "expected"),
    [
        (None, None, "record"),
        ("session", None, "session"),
        ("record", None, "record"),
        (None, "session", "session"),
        ("session", "record", "record"),
        ("record", "session", "session"),
    ],
    ids=[
        "default",
        "file-session",
        "file-record",
        "flag-session",
        "file-session-flag-record",
        "file-record-flag-session",
    ],
)
def test_the_consistency_comes_from_the_flag_over_the_file(
    two_records: Path, tmp_path: Path, file: str | None, flag: str | None, expected: str
) -> None:
    args = ["substitute", "--source", str(two_records)]
    if file is not None:
        args += ["--config", str(_write(tmp_path, {"replace": {"kind": "substitute", "consistency": file}}))]
    if flag is not None:
        args += ["--consistency", flag]
    code, config = _validated(args)
    assert code == 0 and config is not None
    assert config.replace.consistency == expected


@pytest.mark.parametrize("where", ["flag", "file"])
def test_the_retired_run_consistency_is_refused(
    two_records: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], where: str
) -> None:
    args = ["substitute", "--source", str(two_records)]
    if where == "file":
        config_path = _write(tmp_path, {"replace": {"kind": "substitute", "consistency": "run"}})
        args += ["--config", str(config_path)]
        prefix = f"Error: {config_path}: replace.consistency: "
    else:
        args += ["--consistency", "run"]
        prefix = "Error: --consistency: "
    code, config = _validated(args)
    assert code != 0 and config is None
    assert _error(capsys) == (
        prefix + "'run' is no longer a consistency value; use 'session', which gives each call a fresh Session, or"
        " pass your own Session(stable_replacements=True) to share substitutes across calls"
    )


class _Kept(Anonymizer):
    """The Anonymizer with the stub detector, keeping each call's replaced texts."""

    texts: list[list[str]] = []

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(detection_workflow=cast(EntityDetectionWorkflow, _Detector()), **kwargs)

    def run(self, **kwargs: Any) -> Any:
        result = super().run(**kwargs)
        type(self).texts.append(list(result.dataframe["text_replaced"]))
        return result

    def preview(self, **kwargs: Any) -> Any:
        result = super().preview(**kwargs)
        type(self).texts.append(list(result.dataframe["text_replaced"]))
        return result


def _invoke(verb: str, source: Path, proposals: dict[str, str], *extra: str) -> list[str]:
    """``anonymizer <verb> substitute`` over ``source`` with the stub detector, the model proposing
    ``proposals[value]``; the replaced texts."""

    def run_workflow(self: NddAdapter, df: pd.DataFrame, *, workflow_name: str, **_: Any) -> WorkflowRunResult:
        assert workflow_name == "replace-map-generation", workflow_name
        out = df.copy().reset_index(drop=True)
        out[COL_REPLACEMENT_MAP] = [
            {
                "replacements": [
                    {"original": e["value"], "label": e["label"], "synthetic": proposals[e["value"]]}
                    for e in _entities(str(text))["entities"]
                ]
            }
            for text in out[COL_TEXT]
        ]
        return WorkflowRunResult(dataframe=out, failed_records=[], source_positions=tuple(range(len(out))))

    _Kept.texts = []
    with (
        patch("anonymizer.interface.cli.commands.Anonymizer", _Kept),
        patch.object(NddAdapter, "run_workflow", run_workflow),
        pytest.raises(SystemExit) as exc,
    ):
        app([verb, "substitute", "--source", str(source), *extra])
    assert exc.value.code in (0, None)
    (texts,) = _Kept.texts
    return texts


@pytest.mark.parametrize("verb", ["run", "preview"])
@pytest.mark.parametrize(
    ("args", "expected"),
    [([], ["Robin arrived.", "Morgan left."]), (["--consistency", "session"], ["Robin arrived.", "ROBIN left."])],
    ids=["record", "session"],
)
def test_the_two_records_through_the_cli(
    two_records: Path, tmp_path: Path, verb: str, args: list[str], expected: list[str]
) -> None:
    output = tmp_path / "out.csv"
    extra = [*args, "--output", str(output)] if verb == "run" else args
    assert _invoke(verb, two_records, {"Alice": "Robin", "ALICE": "Morgan"}, *extra) == expected
    if verb == "run":
        assert list(pd.read_csv(output)["text_replaced"]) == expected


@pytest.mark.parametrize("verb", ["run", "preview"])
def test_each_cli_invocation_starts_a_fresh_session(two_records: Path, tmp_path: Path, verb: str) -> None:
    extra = ["--consistency", "session", *(["--output", str(tmp_path / "out.csv")] if verb == "run" else [])]
    first = _invoke(verb, two_records, {"Alice": "Robin", "ALICE": "Morgan"}, *extra)
    # A Session kept between invocations would give Alice the first invocation's Robin again.
    second = _invoke(verb, two_records, {"Alice": "Taylor", "ALICE": "Morgan"}, *extra)
    assert (first, second) == (["Robin arrived.", "ROBIN left."], ["Taylor arrived.", "TAYLOR left."])
