# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A retry keeps occurrence identity and distinguishes row failures from call failures."""

from pathlib import Path

import pandas as pd
import pytest

import anonymizer as a
from anonymizer.interface.errors import AnonymizerWorkflowError


def test_regex_causes_follow_caller_keys_through_reordered_retry(tmp_path: Path) -> None:
    sdk = a.Anonymizer(artifact_path=str(tmp_path), data_designer_run_config=a.RunConfig(otel_metrics_port=None))
    manifest = {"s": "JOB11", "v": "JOB42", "c": "JOB22 JOB23", "w": "JOB42"}
    path = tmp_path / "batch.parquet"

    def check(candidate: a.RegexCandidate) -> bool:
        if candidate.value == "JOB42":
            raise LookupError("private-sentinel")
        return True

    def run(keys: str, *, corrected: bool = False):
        rows = [{"rid": key, "text": manifest[key]} for key in keys]
        pd.DataFrame(rows, index=pd.Index([8] * len(rows))).to_parquet(path)
        rule = a.RegexRule(
            label="job",
            pattern=r"JOB[0-9]{2}",
            validator=None if corrected else check,
            validate_matches_with_llm=False,
            detect_additional_matches=False,
        )
        detect = a.Detect(
            entity_labels=["job"],
            builtin_regexes=False,
            regex_rules=[rule],
            regex_limits=a.RegexLimits(max_matches_per_rule=10 if corrected else 1),
        )
        return sdk.run(
            data=a.AnonymizerInput(source=str(path), id_column="rid"),
            config=a.AnonymizerConfig(detect=detect, replace=a.Redact()),
        )

    for keys in ("svcw", "wcvs"):
        batch = run(keys)
        assert batch.dataframe["rid"].tolist() == ["s"]
        assert {f.record_id: f.cause for f in batch.failed_records} == {
            "v": "regex_validator_raised",
            "w": "regex_validator_raised",
            "c": "regex_match_limit",
        }
        assert len({f.reason for f in batch.failed_records}) == 1
        assert "private-sentinel" not in repr(batch.failed_records)
    for pending in ("vcw", "cwv"):
        with pytest.raises(AnonymizerWorkflowError) as caught:
            run(pending)
        assert isinstance(caught.value, a.AnonymizerError)
    retry = run("wcv", corrected=True)
    assert not retry.failed_records
    assert sorted(retry.dataframe["rid"]) == ["c", "v", "w"]


def test_missing_proposals_return_decisions_but_thrown_errors_abort(tmp_path: Path) -> None:
    sdk = a.Anonymizer(artifact_path=str(tmp_path), data_designer_run_config=a.RunConfig(otel_metrics_port=None))
    rows = a.bind([{"id": key, "note": "Alice"} for key in ("a", "b")], fields=["note"])
    stage = rows.detect(
        a.Detect(entity_labels=["first_name"], builtin_regexes=False),
        detector=lambda field: (a.DetectedSpan(0, 5, "first_name", field.text),),
    )
    result = sdk.execute(stage.replace(a.Substitute(), proposer=lambda _: {}))
    assert not result.released
    assert [result.field(key, "note").reason for key in ("a", "b")] == ["missing_output"] * 2

    def unavailable(_: a.Proposal) -> dict[str, str]:
        raise TimeoutError

    with pytest.raises(TimeoutError):
        sdk.execute(stage.replace(a.Substitute(), proposer=unavailable))
