# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the output template in ``skills/anonymizer/SKILL.md`` against a stub model endpoint.

The template is read from SKILL.md at test time, its placeholders are filled, and it runs as a script in a temporary
working directory with only a loopback endpoint and no API key. Only a private, approved full review may
write a result, and the file must contain precisely the reviewed text.

Set ``ANONYMIZER_SKILL_MD`` to run the same checks against another copy of SKILL.md (for example, an older revision).
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml
from data_designer.config.models import ModelProvider

import anonymizer
from anonymizer import graph as g
from anonymizer.engine.ndd.model_loader import (
    DEFAULT_CONFIG_DIR,
    parse_model_configs,
    parse_model_providers,
    validate_model_alias_references,
    validate_model_configs_reference_providers,
)
from anonymizer.engine.schemas.rewrite import RawSensitivityDispositionSchema, StrictRawSensitivityDispositionSchema
from anonymizer.interface.anonymizer import Anonymizer
from anonymizer.interface.errors import InvalidConfigError
from tests.skills.stub_endpoint import StubEndpoint, _structured_payload


@pytest.mark.parametrize("schema", [RawSensitivityDispositionSchema, StrictRawSensitivityDispositionSchema])
@pytest.mark.parametrize("include_latent", [False, True])
def test_disposition_stub_uses_numbered_inventory_only(
    schema: type[RawSensitivityDispositionSchema], include_latent: bool
) -> None:
    text = """Alice Smith, Bob Jones, and Paris appear here as unrelated prompt examples.
<input>
Tagged document: Alice Smith visited Paris.
Explicit entities with stable IDs, labels, and values:
{"id": 1, "label": "custom_name", "value": "Not in the stub vocabulary"}
{"id": 2, "label": "custom_alias", "value": "Not in the stub vocabulary"}
Categories for explicit entities:
{}
Latent entities with stable IDs, values, and supporting evidence:
{"id": 3, "label": "relationship", "value": "parent"}
</input>"""
    if not include_latent:
        text = text.replace('{"id": 3, "label": "relationship", "value": "parent"}', "(none)")
    payload = _structured_payload(schema.model_json_schema(), text)
    decisions = schema.model_validate(payload).sensitivity_disposition
    assert [entry.id for entry in decisions] == ([1, 2, 3] if include_latent else [1, 2])
    assert [entry.protection_method_suggestion for entry in decisions] == (
        ["replace", "replace", "suppress_inference"] if include_latent else ["replace", "replace"]
    )
    assert all(
        set(entry) == {"id", "sensitivity", "protection_method_suggestion", "low_sensitivity_reason"}
        for entry in payload["sensitivity_disposition"]
    )


SKILL_MD = Path(
    os.environ.get("ANONYMIZER_SKILL_MD") or Path(__file__).resolve().parents[2] / "skills/anonymizer/SKILL.md"
)
TEMPLATE_MARKER = "def main()"
LLM_PROVIDER = "stub-llm"
DETECTOR_PROVIDER = "local-gliner2"
INPUT_ROWS = [
    "Alice Smith lives in Paris and works at Acme Corp.",
    "Bob Jones sent the invoice to Carol Lee in Paris.",
    "Carol Lee, an engineer at Acme Corp, met Alice Smith.",
]
PLACEHOLDER_VALUES = {
    "text_column": "text",
    "data_summary": "Short synthetic sentences about people and workplaces",
    "protect": "Names of people, their employer, and the city where they live",
    "preserve": "The social relationships and the sequence of events in the text",
    "instructions": "keep names plausible ",
}
REPLACE_JUDGE_LINE = "{}: 3/3 passed (0 unscored)"
REPLACE_JUDGES = ("type_fidelity_valid", "relational_consistency_valid", "attribute_fidelity_valid")


def _skill_python_blocks(markdown: str) -> list[str]:
    return re.findall(r"^```python\n(.*?)^```", markdown, re.S | re.M)


def _load_template() -> str:
    blocks = [block for block in _skill_python_blocks(SKILL_MD.read_text(encoding="utf-8")) if TEMPLATE_MARKER in block]
    assert len(blocks) == 1, (
        f"expected one python block containing {TEMPLATE_MARKER!r} in {SKILL_MD}, found {len(blocks)}"
    )
    return blocks[0]


def _choose_strategy(source: str, strategy: str) -> str:
    """Keep the template's Rewrite config, or uncomment its Replace config and drop the Rewrite one."""
    if strategy == "rewrite":
        return source
    if strategy == "redact":
        source = _choose_strategy(source, "replace")
        return source.replace(
            "    detect = Detect()",
            """    from anonymizer import BuiltinRegex, Redact
    rule = BuiltinRegex(label="email", validate_matches_with_llm=False, detect_additional_matches=False)
    detect = Detect(entity_labels=["email"], regex_rules=[rule])""",
        ).replace(
            'replace=Substitute(instructions="TODO: domain guidance for plausible replacements")', "replace=Redact()"
        )
    lines = source.splitlines()
    replace_at = next(i for i, line in enumerate(lines) if line.strip().startswith("# Replace mode ("))
    rewrite_at = next(i for i, line in enumerate(lines) if line.strip().startswith("# Rewrite mode ("))
    return_at = next(i for i, line in enumerate(lines) if line.strip() == "return data, config")
    uncommented = [
        re.sub(r"^(\s*)# ?", r"\1", line, count=1) if line.strip() else line
        for line in lines[replace_at + 1 : rewrite_at]
    ]
    return "\n".join([*lines[: replace_at + 1], *uncommented, *lines[return_at:]])


def _fill_placeholders(source: str, input_path: Path) -> str:
    values = {**PLACEHOLDER_VALUES, "source": str(input_path)}

    def fill(match: re.Match[str]) -> str:
        assert match.group(1) in values, f"no test value for template placeholder {match.group(0)!r}"
        return f"{match.group(1)}={values[match.group(1)]!r}"

    filled = re.sub(r'\b(\w+)="TODO[^"\n]*"', fill, source)
    assert '"TODO' not in filled, "template still holds an unfilled placeholder"
    return filled


def _stub_model_providers(endpoint: StubEndpoint) -> list[ModelProvider]:
    """A custom provider list that keeps the detector's provider, as the skill's provider setup text requires."""
    return [
        ModelProvider(name=LLM_PROVIDER, endpoint=endpoint.url, provider_type="openai", api_key="stub-key"),
        ModelProvider(name=DETECTOR_PROVIDER, endpoint=endpoint.url, provider_type="openai", api_key="EMPTY"),
    ]


def _stub_model_configs() -> str:
    """The bundled model pool with every LLM alias moved to the stub provider; the detector keeps its provider."""
    bundled = yaml.safe_load((DEFAULT_CONFIG_DIR / "models.yaml").read_text(encoding="utf-8"))
    for config in bundled["model_configs"]:
        if config["provider"] != DETECTOR_PROVIDER:
            config["provider"] = LLM_PROVIDER
    return yaml.safe_dump(bundled)


@pytest.fixture
def endpoint() -> Iterator[StubEndpoint]:
    stub = StubEndpoint()
    stub.start()
    try:
        yield stub
    finally:
        stub.stop()


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    pd.DataFrame({"text": INPUT_ROWS}).to_csv(tmp_path / "input.csv", index=False)
    return tmp_path


@pytest.fixture
def run_template(
    workdir: Path, endpoint: StubEndpoint, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> Callable[..., str]:
    """Return a runner that executes the filled template with the given CLI args and returns its stdout."""
    real_anonymizer = anonymizer.Anonymizer

    def stub_anonymizer(**kwargs: Any) -> Anonymizer:
        # The template builds a plain ``Anonymizer()``; give it the custom provider setup the stub needs.
        return real_anonymizer(
            model_providers=_stub_model_providers(endpoint),
            model_configs=_stub_model_configs(),
            artifact_path=workdir / "artifacts",
            **kwargs,
        )

    monkeypatch.setattr(anonymizer, "Anonymizer", stub_anonymizer)

    def run(strategy: str, *args: str) -> str:
        source = _fill_placeholders(_choose_strategy(_load_template(), strategy), workdir / "input.csv")
        namespace: dict[str, Any] = {
            "__name__": "__main__",
            "__file__": str(workdir / "anonymize_template.py"),
        }
        monkeypatch.setattr(sys, "argv", ["anonymize_template.py", *args])
        capsys.readouterr()
        exec(compile(source, "anonymize_template.py", "exec"), namespace)
        return capsys.readouterr().out

    return run


def _assert_judge_summary(output: str, strategy: str, evaluate: bool) -> None:
    """With ``--evaluate`` the template prints its mode's judge summary for all three rows; without it, none."""
    expected = ["entity_coverage: mean=1.00  scored=3/3"]
    if strategy == "replace":
        expected += [REPLACE_JUDGE_LINE.format(judge) for judge in REPLACE_JUDGES]
    else:
        expected.append("judge_evaluation: 3/3 scored")
    lines = output.splitlines()
    for line in expected:
        assert (line in lines) == evaluate, f"{line!r} {'missing from' if evaluate else 'unexpected in'}:\n{output}"


def _assert_no_exports(workdir: Path) -> None:
    assert {p.name for p in workdir.iterdir()} <= {"input.csv", "artifacts", ".anonymizer-artifacts"}


@pytest.mark.parametrize("full", [False, True], ids=["preview", "full"])
@pytest.mark.parametrize("evaluate", [False, True], ids=["plain", "evaluate"])
@pytest.mark.parametrize("strategy", ["rewrite", "replace"])
def test_template_default_keeps_results_private(
    strategy: str, evaluate: bool, full: bool, run_template: Callable[..., str], workdir: Path
) -> None:
    args = ["--full"] if full else ["--num-records", "3"]
    output = run_template(strategy, *args, *(["--evaluate"] if evaluate else []))
    assert ("Processed 3 rows." if full else "Previewed 3 rows.") in output
    _assert_no_exports(workdir)
    assert "Alice Smith" not in output and "Row 1 " not in output
    if strategy == "rewrite":
        assert "leakage_mass:" in output and "utility_score:" in output
    _assert_judge_summary(output, strategy, evaluate)


def _terminal(monkeypatch: pytest.MonkeyPatch, replies: list[str]) -> None:
    answers = iter(replies)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))


_EXPORT = ("--full", "--review", "--export", "reviewed.parquet")


@pytest.mark.parametrize("strategy", ["rewrite", "replace"])
@pytest.mark.parametrize("evaluate", [False, True], ids=["plain", "evaluate"])
def test_export_exactly_the_reviewed_text_from_one_run(
    strategy: str, evaluate: bool, run_template: Callable[..., str], workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch, ["yes", "yes", "yes", "EXPORT"])
    calls = []
    original = Anonymizer.run

    def counted(self: Anonymizer, **kwargs: Any) -> Any:
        calls.append(1)
        return original(self, **kwargs)

    monkeypatch.setattr(Anonymizer, "run", counted)
    output = run_template(strategy, *_EXPORT, *(["--evaluate"] if evaluate else []))
    assert len(calls) == 1
    _assert_judge_summary(output, strategy, evaluate)
    reviewed = [ast.literal_eval(line.split(" ", 2)[2]) for line in output.splitlines() if line.startswith("Row ")]
    assert len(reviewed) == 3 and not set(reviewed).intersection(INPUT_ROWS)
    saved = pq.read_table(workdir / "reviewed.parquet")
    assert saved.to_pydict() == {"text": reviewed}
    assert "Exported 3 reviewed rows." in output


@pytest.mark.parametrize("args", [_EXPORT, _EXPORT[1:], ("--full", "--export", "reviewed.parquet")])
def test_export_requires_full_interactive_review(
    args: tuple[str, ...], run_template: Callable[..., str], workdir: Path
) -> None:
    with pytest.raises(SystemExit, match="2"):
        run_template("replace", *args)
    _assert_no_exports(workdir)


def test_declining_export_writes_nothing(
    run_template: Callable[..., str], workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch, ["yes", "yes", "yes", "no"])
    with pytest.raises(SystemExit, match="Export declined"):
        run_template("replace", *_EXPORT)
    _assert_no_exports(workdir)


@pytest.mark.parametrize("evaluate", [False, True])
@pytest.mark.parametrize("missing", ["", "   "])
def test_redact_holds_missing_csv_cells_before_review_or_judging(
    evaluate: bool,
    missing: str,
    run_template: Callable[..., str],
    workdir: Path,
    endpoint: StubEndpoint,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (workdir / "input.csv").write_text(f"id,text\n1,help@example.test\n2,{missing}\n", encoding="utf-8")
    _terminal(monkeypatch, [])
    with pytest.raises(SystemExit, match="Missing or blank source text"):
        run_template("redact", *_EXPORT, *(["--evaluate"] if evaluate else []))
    assert not endpoint.models_seen
    _assert_no_exports(workdir)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_private_export_escapes_path_and_refuses_overwrite(
    run_template: Callable[..., str], workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = workdir / "review\nfile.parquet"
    _terminal(monkeypatch, ["yes", "yes", "yes", "EXPORT"] * 2)
    args = (*_EXPORT[:-1], str(path))
    previous = os.umask(0o022)
    try:
        output = run_template("redact", *args)
    finally:
        os.umask(previous)
    assert f"Destination {ascii(str(path))}" in output.splitlines()
    assert path.stat().st_mode & 0o777 == 0o600
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        run_template("redact", *args)
    assert path.read_bytes() == original


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_refuse_shared_destination(
    run_template: Callable[..., str], workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = workdir / "shared"
    shared.mkdir()
    shared.chmod(0o755)
    _terminal(monkeypatch, [])
    with pytest.raises(SystemExit, match="2"):
        run_template("redact", *_EXPORT[:-1], str(shared / "output.parquet"))
    assert not list(shared.iterdir())


@pytest.mark.parametrize("hold", ["failed", "withheld", "unqualified", "missing", "review", "advisory", "finding"])
def test_hold_prevents_review_and_export(
    hold: str, run_template: Callable[..., str], workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch, [])  # Asking for approval here is a failure.
    outcome = g.TargetOutcome(
        terminal="success",
        qualification="not_met" if hold == "unqualified" else "met",
        available=True,
        protected=hold not in {"withheld", "unqualified"},
        advisories=(g.Advisory("coverage", "coverage", "could_not_assess"),) if hold == "advisory" else (),
    )
    result = SimpleNamespace(
        dataframe=pd.DataFrame(
            {
                "source": ["synthetic"],
                "source_replaced": [None if hold == "missing" else "private"],
                "source_rewritten": ["private"],
                "utility_score": [1.0],
                "leakage_mass": [0.0],
                "needs_human_review": [hold == "review"],
            }
        ),
        resolved_text_column="source",
        failed_records=[object()] if hold == "failed" else [],
        outcome=lambda row: outcome,
        findings=lambda row: ("variant_kept",) if hold == "finding" else (),
    )
    monkeypatch.setattr(Anonymizer, "run", lambda *args, **kwargs: result)
    with pytest.raises(SystemExit, match="failures|Nothing exported"):
        run_template("rewrite" if hold == "review" else "replace", *_EXPORT)
    _assert_no_exports(workdir)


def test_offline_skill_examples_cover_group_holds_and_serialized_arguments(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbid_network(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Unexpected network lookup in a local-only recipe")

    monkeypatch.setattr("socket.getaddrinfo", forbid_network)
    blocks = _skill_python_blocks(SKILL_MD.read_text(encoding="utf-8"))
    tickets, trace = (block for block in blocks if TEMPLATE_MARKER not in block)
    bound: dict[str, Any] = {}
    exec(tickets, bound)
    result = bound["result"]
    assert bound["report"].released == {}
    assert bound["report"].field(1, "body").assessment == 1
    assert result.released == {1: {"subject": "Reply", "body": "[REDACTED_EMAIL]"}}
    blockers = result.field(2, "subject").outcome.withheld_by
    assert [bound["tickets"].sources[d] for d in blockers] == [anonymizer.FieldSource(2, "body")]
    arguments: dict[str, Any] = {}
    exec(trace, arguments)
    (tree,) = arguments["sample"].traces
    assert "debug" not in tree and tree["kind"] == "mail"
    assert json.loads(tree["args"]) == {"id": "[REDACTED_ORDER_ID]", "to": "[REDACTED_EMAIL]"}
    _assert_no_exports(workdir)


def test_substitute_run_with_entities_in_every_row_round_trips_through_parquet(
    endpoint: StubEndpoint, workdir: Path
) -> None:
    anonymizer_ = Anonymizer(
        model_providers=_stub_model_providers(endpoint),
        model_configs=_stub_model_configs(),
        artifact_path=workdir / "artifacts",
    )
    config = anonymizer.AnonymizerConfig(replace=anonymizer.Substitute())
    data = anonymizer.AnonymizerInput(source=str(workdir / "input.csv"), text_column="text")

    result = anonymizer_.run(config=config, data=data)
    assert len(result.dataframe) == len(INPUT_ROWS)
    assert all(len(cell["entities"]) > 0 for cell in result.dataframe["final_entities"])
    result.dataframe.to_parquet(workdir / "output.parquet")

    saved = pd.read_parquet(workdir / "output.parquet")
    for saved_cell, run_cell in zip(saved["final_entities"], result.dataframe["final_entities"], strict=True):
        # pd.read_parquet returns list cells as numpy arrays; their elements are the entity dicts.
        saved_entities = list(saved_cell["entities"])
        assert saved_entities
        assert all(isinstance(entity, dict) for entity in saved_entities)
        assert saved_entities == list(run_cell["entities"])


def test_rewrite_evaluate_with_entities_in_every_row_round_trips_through_parquet(
    endpoint: StubEndpoint, workdir: Path
) -> None:
    anonymizer_ = Anonymizer(
        model_providers=_stub_model_providers(endpoint),
        model_configs=_stub_model_configs(),
        artifact_path=workdir / "artifacts",
    )
    privacy_goal = anonymizer.PrivacyGoal(
        protect=PLACEHOLDER_VALUES["protect"], preserve=PLACEHOLDER_VALUES["preserve"]
    )
    config = anonymizer.AnonymizerConfig(rewrite=anonymizer.Rewrite(privacy_goal=privacy_goal))
    data = anonymizer.AnonymizerInput(source=str(workdir / "input.csv"), text_column="text")

    evaluated = anonymizer_.evaluate(anonymizer_.run(config=config, data=data))
    assert len(evaluated.dataframe) == len(INPUT_ROWS)
    evaluated.dataframe.to_parquet(workdir / "output.parquet")

    saved = pd.read_parquet(workdir / "output.parquet")
    expected = evaluated.dataframe["judge_evaluation"].tolist()
    assert all(isinstance(cell, dict) for cell in expected)
    assert saved["judge_evaluation"].tolist() == expected


def test_template_run_reaches_detector_validator_and_rewriter_through_custom_providers(
    run_template: Callable[..., str], endpoint: StubEndpoint
) -> None:
    run_template("rewrite", "--full")

    pool = {config["model"] for config in yaml.safe_load(_stub_model_configs())["model_configs"]}
    selected = parse_model_configs(_stub_model_configs()).selected_models
    pool_by_alias = {config.alias: config.model for config in parse_model_configs(_stub_model_configs()).model_configs}
    assert endpoint.models_seen <= pool
    assert pool_by_alias[selected.detection.entity_detector] in endpoint.models_seen
    # These roles share a model; their response schemas prove both requests reached the stub (#352).
    assert frozenset({"rewritten_text"}) in endpoint.response_shapes_seen
    assert frozenset({"decisions"}) in endpoint.response_shapes_seen


def test_custom_provider_setup_follows_the_skill_bullet(endpoint: StubEndpoint) -> None:
    """The setup the skill describes is two objects, and a custom provider list must keep the detector's provider."""
    text = SKILL_MD.read_text(encoding="utf-8")
    assert "`model_providers`" in text and "`model_configs`" in text
    assert f"keep `{DETECTOR_PROVIDER}`" in text

    providers = parse_model_providers(_stub_model_providers(endpoint))
    parsed = parse_model_configs(_stub_model_configs())
    validate_model_configs_reference_providers(parsed.model_configs, providers)
    validate_model_alias_references(
        parsed.model_configs, parsed.selected_models, check_rewrite=True, check_substitute=True
    )

    detector_only_llm_provider = [provider for provider in providers if provider.name == LLM_PROVIDER]
    with pytest.raises(InvalidConfigError, match=DETECTOR_PROVIDER):
        Anonymizer(model_providers=detector_only_llm_provider, model_configs=_stub_model_configs())
