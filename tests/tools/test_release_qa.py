# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tools/release_qa run.py and compare.py, driven end to end through the parity harness's scripted backend.

Two scripted "builds" stand in for a release and a candidate: build b's detector no longer finds "Acme", a stable
change. Each repeat draws Substitute's synthetic values from a different pool, which stands in for sampling noise.
No model, detector or network is used.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest

import anonymizer
from tests.parity import harness

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASE_QA_ROOT = REPO_ROOT / "tools/release_qa"
DEFAULT_MODEL_CONFIGS = Path(anonymizer.__file__).parent / "config/default_model_configs"
MODES = ("redact", "hash", "annotate", "substitute", "rewrite")
CASE_FOR_MODE = {"redact": "redact", "hash": "hash", "annotate": "annotate", "substitute": "substitute"}
CASE_FOR_MODE["rewrite"] = "rewrite_staged"


@pytest.fixture
def run_tool(load_tool: Callable[..., ModuleType], request: pytest.FixtureRequest) -> ModuleType:
    return load_tool(f"release_qa_run_{request.node.name}", RELEASE_QA_ROOT / "run.py")


@pytest.fixture
def compare_tool(load_tool: Callable[..., ModuleType], request: pytest.FixtureRequest) -> ModuleType:
    return load_tool(f"release_qa_compare_{request.node.name}", RELEASE_QA_ROOT / "compare.py")


@pytest.fixture
def records(tmp_path: Path) -> Path:
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps({"id": i, "text": t}) + "\n" for i, t in harness.RECORDS), encoding="utf-8")
    return path


@pytest.fixture
def sampled_pools(run_tool: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give each new Anonymizer (one per repeat) the next pool of synthetic values."""
    saved = dict(harness.SYNTHETIC)
    pools = [saved, {k: v + "a" for k, v in saved.items()}, {k: v + "o" for k, v in saved.items()}]
    built = [0]

    def make(*args: Any, **kwargs: Any) -> anonymizer.Anonymizer:
        harness.SYNTHETIC.clear()
        harness.SYNTHETIC.update(pools[built[0] % len(pools)])
        built[0] += 1
        return anonymizer.Anonymizer(*args, **kwargs)

    monkeypatch.setattr(run_tool, "Anonymizer", make)
    monkeypatch.setenv("ANONYMIZER_HASH_KEY", "release-qa-test-key")
    yield
    harness.SYNTHETIC.clear()
    harness.SYNTHETIC.update(saved)


def _run_build(run_tool: ModuleType, records: Path, out: Path, *, drop_acme: bool, repeats: int = 3) -> None:
    """run.py's main, once per mode, under that mode's scripted case."""
    cases = {case.name: case for case in harness.CASES}
    for mode in MODES:
        case = cases[CASE_FOR_MODE[mode]]
        if drop_acme:
            case = dataclasses.replace(case, lexicon={k: v for k, v in case.lexicon.items() if k != "Acme"})
        argv = [str(records), str(out / mode), "--modes", mode, "--repeats", str(repeats)]
        argv += ["--model-configs", str(DEFAULT_MODEL_CONFIGS / "models.yaml")]
        argv += ["--model-providers", str(DEFAULT_MODEL_CONFIGS / "providers.yaml")]
        with harness.scripted(case):
            assert run_tool.main(argv) == 0
        # main writes <out>/<mode>/run<n>; lift it one level so the build's directory holds every mode.
        for run_dir in sorted((out / mode / mode).iterdir()):
            run_dir.rename(out / mode / run_dir.name)
        (out / mode / mode).rmdir()


@pytest.fixture
def builds(run_tool: ModuleType, records: Path, tmp_path: Path, sampled_pools: None) -> tuple[Path, Path]:
    a, b = tmp_path / "a", tmp_path / "b"
    _run_build(run_tool, records, a, drop_acme=False)
    _run_build(run_tool, records, b, drop_acme=True)
    return a, b


def _table(stdout: str) -> dict[tuple[str, str], str]:
    """The record x mode verdict table, keyed by (record, mode)."""
    lines = [line for line in stdout.splitlines() if line.startswith("| ")]
    header = [cell.strip() for cell in lines[0].strip("|").split("|")]
    table = {}
    for line in lines[1:]:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[0] == "mode":
            break
        table.update({(cells[0], mode): verdict for mode, verdict in zip(header[1:], cells[1:], strict=True)})
    return table


def _persistent_rows(stdout: str) -> dict[tuple[str, str], tuple[str, str]]:
    """The every-run table, keyed by (mode, record)."""
    section = stdout.split("| mode | record | every run of a | every run of b |")[1]
    rows = {}
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if line.startswith("| ") and len(cells) == 4:
            rows[(cells[0], cells[1])] = (cells[2], cells[3])
    return rows


def test_run_writes_one_result_per_mode_and_repeat(builds: tuple[Path, Path]) -> None:
    a, _ = builds
    for mode in MODES:
        cells = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((a / mode).glob("run*/result.json"))]
        assert [cell["run"] for cell in cells] == [1, 2, 3]
        assert all(cell["mode"] == mode and "error_type" not in cell for cell in cells)
        assert cells[0]["build"]["version"] == anonymizer.__version__
    redact = json.loads((a / "redact/run1/result.json").read_text(encoding="utf-8"))
    row_a = next(row for row in redact["rows"] if row["id"] == "a")
    assert row_a["entities"] == [["Acme", "organization_name", 15, 19], ["Alice", "first_name", 0, 5]]
    assert ["c", "entity-detection"] in redact["failed"]
    # Rewrite's user frame has no entities; run.py reads them from the trace frame.
    rewrite = json.loads((a / "rewrite/run1/result.json").read_text(encoding="utf-8"))
    assert any(row["entities"] for row in rewrite["rows"])


def test_compare_reports_a_stable_change_as_changed(
    compare_tool: ModuleType, builds: tuple[Path, Path], capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    a, b = builds
    assert compare_tool.main([str(a), str(b), "--json", str(tmp_path / "diff.json")]) == 1
    stdout = capsys.readouterr().out
    table = _table(stdout)
    assert table[("a", "redact")] == "changed (entities,output)"
    assert table[("a", "hash")] == "changed (entities,output)"
    # Substitute's text is sampled, so only the entities count as a change there.
    assert table[("a", "substitute")] == "changed (entities)"
    assert table[("d", "redact")] == "same"
    assert "changed: redact a" in stdout
    cells = json.loads((tmp_path / "diff.json").read_text(encoding="utf-8"))
    assert {(c["mode"], c["id"]) for c in cells if c["verdict"].startswith("changed")} >= {("redact", "a")}


def test_compare_lists_failures_shared_by_every_run_even_when_both_sides_match(
    compare_tool: ModuleType, builds: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = builds
    compare_tool.main([str(a), str(b)])
    stdout = capsys.readouterr().out
    assert _table(stdout)[("c", "redact")] == "same"
    persistent = _persistent_rows(stdout)
    assert persistent[("redact", "c")] == ('failed=["entity-detection"]', 'failed=["entity-detection"]')
    assert persistent[("substitute", "c")] == ('failed=["replace-map-generation"]', 'failed=["replace-map-generation"]')
    assert persistent[("rewrite", "a")] == ('failed=["rewrite-pipeline"]', 'failed=["rewrite-pipeline"]')


def test_compare_needs_two_runs_a_side_to_call_a_change(
    compare_tool: ModuleType, builds: tuple[Path, Path], capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    a, b = builds
    single = tmp_path / "b-single"
    for mode in MODES:
        shutil.copytree(b / mode / "run1", single / mode / "run1")
    assert compare_tool.main([str(a), str(single)]) == 0
    assert _table(capsys.readouterr().out)[("a", "redact")] == "unconfirmed (entities,output)"


def test_compare_calls_a_mode_only_one_side_ran_unconfirmed(
    compare_tool: ModuleType, builds: tuple[Path, Path], capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    a, _ = builds
    redact_only = tmp_path / "a-redact-only"
    shutil.copytree(a / "redact", redact_only / "redact")
    assert compare_tool.main([str(a), str(redact_only)]) == 0
    table = _table(capsys.readouterr().out)
    assert table[("a", "redact")] == "same"
    assert table[("a", "hash")].startswith("unconfirmed")
    assert not any(verdict == "same" for (_, mode), verdict in table.items() if mode != "redact")


def test_compare_of_a_directory_with_itself_changes_nothing(
    compare_tool: ModuleType, builds: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    a, _ = builds
    assert compare_tool.main([str(a), str(a)]) == 0
    table = _table(capsys.readouterr().out)
    # The synthetic values vary across repeats, so sampled output is noise even against itself; nothing else differs.
    assert set(table.values()) <= {"same", "noise (output)"}
    assert {mode for (_, mode), verdict in table.items() if verdict != "same"} <= {"substitute", "rewrite"}
    assert "noise (output)" in table.values()


@pytest.mark.parametrize(
    ("a", "b", "verdict"),
    [
        (["x", "x", "x"], ["x", "x"], "same"),
        (["x", "x", "y"], ["x", "y", "y"], "noise"),
        (["x", "y"], ["x", "y"], "noise"),
        (["x", "x"], ["y", "y"], "changed"),
        (["x"], ["y", "y"], "unconfirmed"),
        (["x"], ["x"], "same"),
        ([], ["x", "x"], "unconfirmed"),
        (["x", "x"], [], "unconfirmed"),
    ],
)
def test_classify_calls_same_only_when_every_run_agrees(
    compare_tool: ModuleType, a: list[str], b: list[str], verdict: str
) -> None:
    assert compare_tool.classify(a, b) == verdict


def test_run_keeps_the_error_type_and_not_its_message(
    run_tool: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    class Failing:
        def run(self, **kwargs: Any) -> None:
            raise ValueError("record text Alice")

    data = run_tool.TextRecordsInput(records=[run_tool.TextRecord(id="a", text="Alice")])
    cell = run_tool.run_cell(Failing(), run_tool.MODES["redact"](), data)
    assert cell["error_type"] == "builtins.ValueError"
    assert cell["frames"]
    assert "Alice" not in json.dumps(cell)
    assert "record text Alice" in capsys.readouterr().err


def test_run_rejects_bad_arguments_before_any_run(run_tool: ModuleType, records: Path, tmp_path: Path) -> None:
    models = ["--model-configs", "m.yaml", "--model-providers", "p.yaml"]
    with pytest.raises(SystemExit):
        run_tool.main([str(records), str(tmp_path / "out"), "--modes", "redact,nope", *models])
    occupied = tmp_path / "occupied"
    (occupied / "redact").mkdir(parents=True)
    with pytest.raises(SystemExit):
        run_tool.main([str(records), str(occupied), "--modes", "redact", *models])
    assert not (tmp_path / "out").exists()


def _side(protected: Any, repeats: int = 2) -> dict[str, list[dict[str, Any]]]:
    """One mode's repeats of a single row that differs from another side's only in its release decision."""
    row = {"id": "a", "output": "[REDACTED] works", "entities": [["Alice", "first_name", 0, 5]],
           "needs_human_review": None, "qualification": "met", "terminal": "success", "advisories": [],
           "protected": protected}  # fmt: skip
    return {"redact": [{"mode": "redact", "run": n, "rows": [dict(row)], "failed": []} for n in range(repeats)]}


@pytest.mark.parametrize(("a", "b"), [(True, False), (False, True)])
def test_compare_reports_a_release_decision_change_as_changed(compare_tool: ModuleType, a: bool, b: bool) -> None:
    [cell] = compare_tool.compare(_side(a), _side(b))
    assert cell["verdict"] == "changed (protected)"
    assert cell["fields"]["protected"] == {"verdict": "changed", "a": [json.dumps(a)], "b": [json.dumps(b)]}


def test_compare_calls_a_release_decision_that_varies_across_repeats_noise(compare_tool: ModuleType) -> None:
    a = _side(True)
    a["redact"][1]["rows"][0]["protected"] = False
    [cell] = compare_tool.compare(a, _side(False))
    assert cell["verdict"] == "noise (protected)"


@pytest.mark.parametrize("explicit", [True, False])
def test_compare_reports_an_unavailable_release_decision_against_an_explicit_one_as_changed(
    compare_tool: ModuleType, explicit: bool
) -> None:
    # An older build exposes no release decision; each side is stable over two runs and the values differ.
    [cell] = compare_tool.compare(_side("unavailable"), _side(explicit))
    assert cell["verdict"] == "changed (protected)"
    assert cell["fields"]["protected"]["a"] == ['"unavailable"']


def test_run_records_the_release_decision_or_unavailable(
    run_tool: ModuleType, builds: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    a, _ = builds
    redact = json.loads((a / "redact/run1/result.json").read_text(encoding="utf-8"))
    assert {type(row["protected"]) for row in redact["rows"]} == {bool}
    assert any(row["protected"] for row in redact["rows"])

    class OldResult:
        """A result from a build without ``AnonymizerResult.outcome`` (v0.6.0 and older)."""

        dataframe = pd.DataFrame({"text_replaced": ["[REDACTED]"]})
        trace_dataframe = dataframe
        resolved_text_column = "text"
        failed_records: list[Any] = []

    class OldBuild:
        def run(self, **kwargs: Any) -> OldResult:
            return OldResult()

    data = run_tool.TextRecordsInput(records=[run_tool.TextRecord(id="a", text="Alice")])
    cell = run_tool.run_cell(OldBuild(), run_tool.MODES["redact"](), data)
    assert cell["rows"][0]["protected"] == "unavailable"


def _rewrite_side(output: Any, repeats: int = 2) -> dict[str, list[dict[str, Any]]]:
    """A Rewrite row that is not_met, unprotected and flagged in every run; only ``output`` varies by side."""
    row = {"id": "a", "output": output, "entities": [["Alice", "first_name", 0, 5]],
           "needs_human_review": True, "qualification": "not_met", "terminal": "success", "advisories": [],
           "protected": False}  # fmt: skip
    return {"rewrite": [{"mode": "rewrite", "run": n, "rows": [dict(row)], "failed": []} for n in range(repeats)]}


def _write_side(root: Path, side: dict[str, list[dict[str, Any]]]) -> Path:
    for mode, cells in side.items():
        for n, cell in enumerate(cells, 1):
            path = root / mode / f"run{n}" / "result.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(cell), encoding="utf-8")
    return root


@pytest.mark.parametrize(("a", "b"), [("Someone works at a firm.", None), (None, "Someone works at a firm.")])
def test_compare_reports_rewrite_text_lost_on_one_build_as_changed(
    compare_tool: ModuleType, tmp_path: Path, a: Any, b: Any
) -> None:
    [cell] = compare_tool.compare(_rewrite_side(a), _rewrite_side(b))
    assert cell["verdict"] == "changed (output)"
    side_a, side_b = _write_side(tmp_path / "a", _rewrite_side(a)), _write_side(tmp_path / "b", _rewrite_side(b))
    assert compare_tool.main([str(side_a), str(side_b)]) == 1


def test_compare_calls_differently_sampled_rewrite_text_text(compare_tool: ModuleType) -> None:
    [cell] = compare_tool.compare(_rewrite_side("Someone works."), _rewrite_side("A person works."))
    assert cell["verdict"] == "text (output)"


@pytest.mark.parametrize(
    "text",
    [
        "[SUBSTITUTE_FIRST_NAME_1] studied here.",
        "SUBSTITUTE_FIRST_NAME_1 studied here.",
        "[SUBSTITUTE FIRST NAME 1] studied here.",
        "SUBSTITUTE FIRST NAME 1 studied here.",
        "substitute_first_name_1 studied here.",
        "[SUBSTITUTE-FIRST-NAME-1] studied here.",
        "SUBSTITUTE_FIRST_NAME1 studied here.",
        "(SUBSTITUTE_FIRST_NAME_1) studied here.",
    ],
)
def test_compare_counts_the_placeholder_forms_the_rewrite_check_flags(compare_tool: ModuleType, text: str) -> None:
    cells = _rewrite_side(text)["rewrite"]
    assert compare_tool.view(cells[0], "a")["placeholders"] == 1
    assert "placeholders=1" in compare_tool._persistent(cells, "a")


@pytest.mark.parametrize(
    "text",
    [
        "[FIRST_NAME_1] studied here.",
        "Maria studied here.",
        "Substitute teachers studied here.",
        "RESUBSTITUTE_FIRST_NAME_1 studied here.",
    ],
)
def test_compare_counts_no_placeholder_in_ordinary_text(compare_tool: ModuleType, text: str) -> None:
    assert compare_tool.view(_rewrite_side(text)["rewrite"][0], "a")["placeholders"] == 0


def test_compare_counts_each_placeholder(compare_tool: ModuleType) -> None:
    text = "[SUBSTITUTE_FIRST_NAME_1] met substitute_city_2."
    assert compare_tool.view(_rewrite_side(text)["rewrite"][0], "a")["placeholders"] == 2
