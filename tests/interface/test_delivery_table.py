# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Table, file and CLI results release only approved text.

One batch mixes a built-in card and email that share digits, which the coverage check withholds, with a valid
sibling. Local synthetic rules, no model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

import anonymizer as a
from anonymizer.engine.replace import route
from anonymizer.engine.replace.replace_runner import ReplacementResult, ReplacementWorkflow
from anonymizer.interface.cli._output import write_result
from anonymizer.interface.cli.main import main
from anonymizer.interface.results import AnonymizerResult

_OVERLAP = "pay 4111 1111 1111 1111@billing.example.com now"
_SIBLING = "mail ana@example.com now"
_THIRD = "mail bo@example.com now"
# The ids are themselves sensitive: the default file must not carry them.
_IDS = ["owner-x@ids.example.com", "owner-y@ids.example.com", "owner-z@ids.example.com"]
_ORIGINALS = ("4111 1111 1111", "1111@billing.example.com", "ana@example.com", "bo@example.com", "ids.example.com")
_RELEASED = ["mail [REDACTED_EMAIL] now", "mail [REDACTED_EMAIL] now"]
_FILE = "text_replaced\nmail [REDACTED_EMAIL] now\nmail [REDACTED_EMAIL] now\n"
_RULES = [
    a.BuiltinRegex(label=label, validate_matches_with_llm=False, detect_additional_matches=False)
    for label in ("credit_debit_card", "email")
]
_POLICY = a.Detect(entity_labels=["credit_debit_card", "email"], regex_rules=_RULES)


@pytest.fixture
def sdk(tmp_path: Path) -> a.Anonymizer:
    return a.Anonymizer(artifact_path=tmp_path, data_designer_run_config=a.RunConfig(otel_metrics_port=None))


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "rows.csv"
    rows = {"id": _IDS, "text": [_OVERLAP, _SIBLING, _THIRD], "ancillary": ["a0", "a1", "a2"]}
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _run(sdk: a.Anonymizer, source: Path, method: Any = None) -> AnonymizerResult:
    config = a.AnonymizerConfig(detect=_POLICY, replace=method or a.Redact(), emit_telemetry=False)
    return sdk.run(config=config, data=a.AnonymizerInput(source=str(source), text_column="text", id_column="id"))


def _holds_original(text: str) -> bool:
    return any(original in text for original in _ORIGINALS)


@pytest.mark.parametrize("cells", ["00031415", '"00031415"', "00031415\n1,ordinary", "00031415\n1,NA"])
def test_csv_matches_string_parquet_in_preview_and_run(sdk: a.Anonymizer, tmp_path: Path, cells: str) -> None:
    csv = tmp_path / "input.csv"
    csv.write_text(f"id,body\n001,{cells}\n")
    parquet = tmp_path / "input.parquet"
    expected = pd.read_csv(csv, dtype=str, keep_default_na=False)
    expected.to_parquet(parquet, index=False)
    rule = a.RegexRule(
        label="code", pattern="00031415|NA", validate_matches_with_llm=False, detect_additional_matches=False
    )
    config = a.AnonymizerConfig(
        detect=a.Detect(entity_labels=["code"], builtin_regexes=False, regex_rules=[rule]),
        replace=a.Redact(),
        emit_telemetry=False,
    )
    for path in (csv, parquet):
        data = a.AnonymizerInput(source=str(path), text_column="body", id_column="id")
        preview = sdk.preview(config=config, data=data, num_records=1)
        result = sdk.run(config=config, data=data)
        assert preview.delivery()["body_replaced"].tolist() == ["[REDACTED_CODE]"]
        assert result.dataframe["id"].tolist() == expected["id"].tolist()
        assert result.dataframe["body"].tolist() == expected["body"].tolist()
        assert result.delivery()["body_replaced"].tolist() == [
            "ordinary" if value == "ordinary" else "[REDACTED_CODE]" for value in expected["body"]
        ]


def test_table_withholds_the_failed_candidate_and_keeps_it_in_the_trace(sdk: a.Anonymizer, source: Path) -> None:
    result = _run(sdk, source)
    assert [result.outcome(row).qualification for row in range(3)] == ["not_met", "met", "met"]
    assert result.dataframe["text_replaced"].tolist() == [None, *_RELEASED]
    assert result.dataframe["id"].tolist() == _IDS
    assert result.trace_dataframe["text_replaced"].tolist() == ["pay 4111 1111 1111 [REDACTED_EMAIL] now", *_RELEASED]


@pytest.mark.parametrize("method", [a.Redact(), a.Hash(key="synthetic-test-only-00000000000000000000")])
def test_delivery_holds_only_approved_text(sdk: a.Anonymizer, source: Path, method: Any) -> None:
    result = _run(sdk, source, method)
    delivery = result.delivery()
    assert list(delivery.columns) == ["text_replaced"]
    assert delivery.index.equals(pd.RangeIndex(2))
    assert delivery["text_replaced"].tolist() == result.dataframe["text_replaced"].tolist()[1:]
    assert not _holds_original(delivery.to_csv())


def test_delivery_ignores_working_edits_and_strategy_changes(sdk: a.Anonymizer, source: Path, tmp_path: Path) -> None:
    result = _run(sdk, source)
    result.dataframe.loc[1, "text_replaced"] = _SIBLING
    assert result.delivery()["text_replaced"].tolist() == _RELEASED
    result.dataframe.sort_values("id", ascending=False, inplace=True)
    result.dataframe["text_replaced"] = result.dataframe["text_replaced"].fillna(result.dataframe["text"])
    result.dataframe["text_rewritten"] = result.dataframe["text"]
    result.trace_dataframe["text_replaced"] = _OVERLAP
    result.resolved_text_column = "id"
    result.replace_method = a.Annotate()
    exported = result.delivery()
    exported.iloc[0, 0] = _THIRD
    assert write_result(result, tmp_path / "out.csv").read_text() == _FILE


def test_preview_and_evaluation_keep_the_values_approved_for_each_id(sdk: a.Anonymizer, source: Path) -> None:
    config = a.AnonymizerConfig(detect=_POLICY, replace=a.Redact(), emit_telemetry=False)
    data = a.AnonymizerInput(source=str(source), text_column="text", id_column="id")
    source.write_text(source.read_text().replace(_THIRD, "also " + _THIRD))
    preview = sdk.preview(config=config, data=data, num_records=3)
    preview.dataframe["text_replaced"] = preview.dataframe["text"]
    preview.trace_dataframe["text_replaced"] = preview.trace_dataframe["text"]
    assert preview.delivery()["text_replaced"].tolist() == [_RELEASED[0], "also " + _RELEASED[1]]

    def judge(self: ReplacementWorkflow, dataframe: pd.DataFrame, **_: Any) -> ReplacementResult:
        return ReplacementResult(dataframe.iloc[[2, 0]].reset_index(drop=True), [])

    with patch.object(ReplacementWorkflow, "evaluate", judge):
        evaluated = sdk.evaluate(preview)
    assert evaluated.delivery()["text_replaced"].tolist() == ["also " + _RELEASED[1]]


def test_result_without_saved_values_cannot_rebuild_delivery_from_working_data(sdk: a.Anonymizer, source: Path) -> None:
    result = _run(sdk, source)
    del result._delivery  # Simulate a result pickled before approved values were saved.
    with pytest.raises(ValueError, match="no saved delivery values"):
        result.delivery()


def test_delivery_drops_private_index_and_metadata(sdk: a.Anonymizer, tmp_path: Path) -> None:
    source = tmp_path / "input.parquet"
    frame = pd.DataFrame({"id": _IDS, "text": [_OVERLAP, _SIBLING, _THIRD]}, index=pd.Index(_IDS, name="owner"))
    frame.to_parquet(source)
    result = _run(sdk, source)
    assert result.dataframe.index.tolist() == _IDS
    result.dataframe.attrs["private"] = _IDS[0]
    result.dataframe.columns.name = _IDS[1]
    delivery = result.delivery()
    assert delivery.index.equals(pd.RangeIndex(2)) and delivery.index.name is None
    assert delivery.columns.name is None and not delivery.attrs
    assert delivery["text_replaced"].tolist() == _RELEASED
    assert not _holds_original(delivery.to_csv())
    path = tmp_path / "delivery.parquet"
    delivery.to_parquet(path)
    restored = pd.read_parquet(path)
    pd.testing.assert_frame_equal(restored, delivery)
    assert not restored.attrs
    assert result.dataframe.index.tolist() == _IDS


def test_written_file_holds_no_original_or_id(sdk: a.Anonymizer, source: Path, tmp_path: Path) -> None:
    written = write_result(_run(sdk, source), tmp_path / "out.csv", tmp_path / "working.csv")
    assert written.read_text() == _FILE
    working = pd.read_csv(tmp_path / "working.csv")
    assert working["id"].tolist() == _IDS
    assert working["text"].tolist() == [_OVERLAP, _SIBLING, _THIRD]
    assert working["text_replaced"].isna().tolist() == [True, False, False]


def test_written_parquet_holds_no_original_or_id(sdk: a.Anonymizer, source: Path, tmp_path: Path) -> None:
    written = pd.read_parquet(write_result(_run(sdk, source), tmp_path / "out.parquet"))
    assert written.to_dict("list") == {"text_replaced": _RELEASED}


def test_an_undecided_required_check_delivers_nothing(sdk: a.Anonymizer, source: Path, tmp_path: Path) -> None:
    with patch.object(route, "_verify_admitted_covered", lambda text, source, claims, evidence, assess: assess(None)):
        result = _run(sdk, source)
    assert {result.outcome(row).reason for row in range(3)} == {"could_not_assess"}
    assert result.dataframe["text_replaced"].tolist() == [None, None, None]
    assert result.delivery().empty
    assert write_result(result, tmp_path / "out.csv").read_text() == "text_replaced\n"


def test_a_result_without_outcomes_has_no_delivery_table(sdk: a.Anonymizer, source: Path, tmp_path: Path) -> None:
    ran = _run(sdk, source)
    bare = AnonymizerResult(
        dataframe=ran.dataframe, trace_dataframe=ran.trace_dataframe, resolved_text_column="text", failed_records=[]
    )
    short = AnonymizerResult(
        dataframe=ran.dataframe.iloc[1:],
        trace_dataframe=ran.trace_dataframe.iloc[1:],
        resolved_text_column="text",
        failed_records=[],
        _outcomes=ran._outcomes,
    )
    for result in (bare, short):
        with pytest.raises(ValueError, match="no protection outcome"):
            result.delivery()
        with pytest.raises(ValueError, match="no protection outcome"):
            write_result(result, tmp_path / "out.csv", tmp_path / "working.csv")
    assert not (tmp_path / "out.csv").exists() and not (tmp_path / "working.csv").exists()


def test_a_detection_only_result_has_no_delivery_table(sdk: a.Anonymizer, source: Path) -> None:
    ran = _run(sdk, source)
    columns = ["id", "text", "final_entities"]
    detected = AnonymizerResult(
        dataframe=ran.dataframe[columns],
        trace_dataframe=ran.trace_dataframe,
        resolved_text_column="text",
        failed_records=[],
        _outcomes=ran._outcomes,
    )
    with pytest.raises(ValueError, match="no output text column"):
        detected.delivery()


def test_annotate_has_no_delivery_table_and_is_written_whole(sdk: a.Anonymizer, source: Path, tmp_path: Path) -> None:
    result = _run(sdk, source, a.Annotate())
    with pytest.raises(ValueError, match="Annotate"):
        result.delivery()
    written = pd.read_csv(write_result(result, tmp_path / "out.csv"))
    assert written["text"].tolist() == [_OVERLAP, _SIBLING, _THIRD]


def _cli(source: Path, tmp_path: Path, *extra: str, mode: str = "redact", code: int = 0) -> None:
    config = tmp_path / "detect.json"
    config.write_text(json.dumps({"detect": _POLICY.model_dump(mode="json", exclude_unset=True)}))
    args = ["anonymizer", "run", mode, "--source", str(source), "--text-column", "text", "--id-column", "id"]
    args += ["--config", str(config), "--no-emit-telemetry", "--artifact-path", str(tmp_path / "artifacts"), *extra]
    with patch.object(sys, "argv", args), pytest.raises(SystemExit) as stop:
        main()
    assert (stop.value.code or 0) == code


def test_cli_default_file_is_the_delivery_table(
    source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli(source, tmp_path)
    assert (tmp_path / "rows_anonymized.csv").read_text() == _FILE
    assert not (tmp_path / "working.csv").exists()
    printed = capsys.readouterr()
    assert "Records released: 2. Withheld: 1. Failed: 0." in printed.out
    assert "Partial output: the file holds the released records only." in printed.out
    assert not _holds_original(printed.out + printed.err)


def test_cli_complete_run_prints_no_partial_notice(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clean = tmp_path / "clean.csv"
    pd.DataFrame({"id": _IDS[1:], "text": [_SIBLING, _THIRD]}).to_csv(clean, index=False)
    _cli(clean, tmp_path)
    assert (tmp_path / "clean_anonymized.csv").read_text() == _FILE
    printed = capsys.readouterr().out
    assert "Records released: 2. Withheld: 0. Failed: 0." in printed and "Partial output" not in printed


def test_cli_working_file_is_explicit(source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _cli(source, tmp_path, "--working-file", str(tmp_path / "working.csv"))
    assert (tmp_path / "rows_anonymized.csv").read_text() == _FILE
    working = (tmp_path / "working.csv").read_text()
    assert all(original in working for original in _ORIGINALS)
    assert "Private working table written to:" in capsys.readouterr().out


def test_cli_refuses_one_path_for_both_files(source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = str(tmp_path / "out.csv")
    _cli(source, tmp_path, "--output", out, "--working-file", out, code=2)
    assert not (tmp_path / "out.csv").exists()
    assert "Working file path must differ" in capsys.readouterr().err


@pytest.mark.parametrize("alias", ["outputs", "source-public", "source-private"])
def test_cli_refuses_hard_links_before_writing(source: Path, tmp_path: Path, alias: str) -> None:
    public, private = tmp_path / "public.csv", tmp_path / "private.csv"
    if alias == "source-public":
        public.hardlink_to(source)
    else:
        public.write_bytes(b"existing public file")
    private.hardlink_to(public if alias == "outputs" else source)
    before = {p: p.read_bytes() for p in (source, public, private)}
    _cli(source, tmp_path, "--output", str(public), "--working-file", str(private), code=2)
    assert {p: p.read_bytes() for p in before} == before


def test_writer_checks_for_aliases_at_write_time(sdk: a.Anonymizer, source: Path, tmp_path: Path) -> None:
    result = _run(sdk, source)
    public, private = tmp_path / "public.csv", tmp_path / "private.csv"
    public.write_bytes(b"existing public file")
    private.hardlink_to(public)
    with pytest.raises(a.InvalidConfigError, match="Working file path must differ"):
        write_result(result, public, private)
    assert private.read_bytes() == public.read_bytes() == b"existing public file"


@pytest.mark.parametrize("first", ["redact", "annotate"])
def test_cli_default_files_stay_separate_in_either_order(source: Path, tmp_path: Path, first: str) -> None:
    released = tmp_path / "rows_anonymized.csv"
    annotated = tmp_path / "rows_annotated.csv"
    _cli(source, tmp_path, mode=first)
    existing, other = (released, annotated) if first == "redact" else (annotated, released)
    before = existing.read_bytes()
    assert not other.exists()
    _cli(source, tmp_path, mode="annotate" if first == "redact" else "redact")
    assert existing.read_bytes() == before
    assert released.read_text() == _FILE
    assert pd.read_csv(annotated)["text"].tolist() == [_OVERLAP, _SIBLING, _THIRD]


@pytest.mark.parametrize("mode", ["redact", "annotate"])
def test_cli_refuses_linked_default_files(source: Path, tmp_path: Path, mode: str) -> None:
    released = tmp_path / "rows_anonymized.csv"
    annotated = tmp_path / "rows_annotated.csv"
    released.write_text(_FILE)
    annotated.hardlink_to(released)
    _cli(source, tmp_path, mode=mode, code=2)
    assert released.read_text() == annotated.read_text() == _FILE


def test_cli_annotate_writes_the_whole_table_with_a_notice(
    source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli(source, tmp_path, mode="annotate")
    written = pd.read_csv(tmp_path / "rows_annotated.csv")
    assert written["id"].tolist() == _IDS and written["text"].tolist() == [_OVERLAP, _SIBLING, _THIRD]
    printed = capsys.readouterr().out
    assert "Annotate output keeps the original values. Treat this file as private." in printed
    assert "Records released" not in printed


def test_cli_without_outcome_evidence_writes_no_file(
    source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bare = AnonymizerResult(
        dataframe=pd.DataFrame({"id": _IDS, "text_replaced": ["a", "b", "c"]}),
        trace_dataframe=pd.DataFrame(),
        resolved_text_column="text",
        failed_records=[],
    )
    with patch("anonymizer.interface.cli.commands.Anonymizer") as built:
        built.return_value.run.return_value = bare
        _cli(source, tmp_path, "--working-file", str(tmp_path / "working.csv"), code=1)
    assert not (tmp_path / "rows_anonymized.csv").exists() and not (tmp_path / "working.csv").exists()
    printed = capsys.readouterr()
    assert "no protection outcome" in printed.err and not _holds_original(printed.out + printed.err)
