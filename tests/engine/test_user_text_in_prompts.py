# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""User text (``Rewrite.instructions``) reaches the prompts that take it as literal text, and no other prompt.

The end-to-end cases run the real DataDesigner render with a scripted model client, so the Jinja environment and
delimiters are DataDesigner's own; only the HTTP client is replaced.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig, ModelProvider
from data_designer.engine.models.clients import factory as client_factory
from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionRequest, ChatCompletionResponse
from data_designer.engine.processing.ginja.environment import UserTemplateSandboxEnvironment
from data_designer.interface.data_designer import DataDesigner

from anonymizer.config.anonymizer_config import AnonymizerConfig, AnonymizerInput, Rewrite
from anonymizer.config.models import ReplaceModelSelection, RewriteModelSelection
from anonymizer.config.rewrite import EvaluationCriteria, PrivacyGoal
from anonymizer.engine.constants import (
    COL_ANY_HIGH_LEAKED,
    COL_ENTITIES_FOR_REPLACE,
    COL_ENTITY_EXAMPLES,
    COL_FULL_REWRITE,
    COL_LEAKAGE_MASS,
    COL_LEAKED_PRIVACY_ITEMS,
    COL_REPLACEMENT_MAP_FOR_PROMPT,
    COL_REWRITE_BASELINE_TEXT,
    COL_REWRITE_DISPOSITION_BLOCK,
    COL_REWRITE_TAGGED_TEXT,
    COL_REWRITTEN_TEXT,
    COL_REWRITTEN_TEXT_NEXT,
    COL_TAG_NOTATION,
    COL_TEXT,
    COL_UTILITY_SCORE,
)
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.ndd.adapter import NddAdapter
from anonymizer.engine.prompt_utils import jinja_literal
from anonymizer.engine.replace.llm_replace_workflow import _get_replacement_mapping_prompt
from anonymizer.engine.rewrite import rewrite_workflow
from anonymizer.engine.rewrite.combined_rewrite_workflow import CombinedRewriteWorkflow
from anonymizer.engine.rewrite.repair import RepairParams, _render_repair_prompt
from anonymizer.engine.rewrite.rewrite_generation import RewriteGenerationWorkflow
from anonymizer.engine.rewrite.rewrite_workflow import RewriteWorkflow
from anonymizer.engine.workflow_columns.response.config import ResponseColumnConfig
from anonymizer.interface.anonymizer import Anonymizer

# Template syntax a user might type, including a block end that would close a plain raw block early.
USER_TEXT = "Keep {{ x }} and {% if y %}z{% endif %} {# note #} {% endraw %}{{ 7 * 7 }} as written."
_PROVIDER = ModelProvider(name="scripted", endpoint="http://scripted.invalid/v1", api_key="unused")
_GOAL = PrivacyGoal(protect="Names of people", preserve="The general meaning of the text")


class _RecordingClient:
    """Records each request's message text and replies with ``reply``."""

    def __init__(self, prompts: list[str], reply: str) -> None:
        self._prompts = prompts
        self._reply = reply

    def _response(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self._prompts.append(json.dumps(request.messages, default=str, ensure_ascii=False))
        return ChatCompletionResponse(message=AssistantMessage(content=self._reply))

    def completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return self._response(request)

    async def acompletion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return self._response(request)

    def supports_chat_completion(self) -> bool:
        return True

    def close(self) -> None:
        return None

    async def aclose(self) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)


@pytest.fixture
def prompts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    sent: list[str] = []

    def create_model_client(model_config: ModelConfig, *args: Any, **kwargs: Any) -> _RecordingClient:
        return _RecordingClient(sent, '{"rewritten_text": "Someone works here."}')

    monkeypatch.setattr(client_factory, "create_model_client", create_model_client)
    return sent


def _model(alias: str) -> ModelConfig:
    return ModelConfig(alias=alias, model=alias, provider=_PROVIDER.name, skip_health_check=True)


def _rendered(text: str) -> str:
    """``text`` as it appears inside the JSON-encoded messages a client receives."""
    return json.dumps(text, ensure_ascii=False)[1:-1]


def test_jinja_literal_survives_its_own_block_end() -> None:
    from data_designer.engine.processing.ginja.environment import (
        NativeJinjaSandboxEnvironment,
        UserTemplateSandboxEnvironment,
    )

    for environment in (UserTemplateSandboxEnvironment, NativeJinjaSandboxEnvironment):
        env = environment(allowed_references=["col"])
        template = "A " + jinja_literal(USER_TEXT) + " {{ col }}"
        env.validate_template(template)
        assert env.render_template(template, {"col": "v"}) == f"A {USER_TEXT} v"


def test_rewrite_instructions_reach_the_rewrite_prompt_verbatim_through_datadesigner(
    tmp_path: Path, stub_rewrite_model_selection: RewriteModelSelection, prompts: list[str]
) -> None:
    columns = RewriteGenerationWorkflow().columns(
        selected_models=stub_rewrite_model_selection, privacy_goal=_GOAL, instructions=USER_TEXT
    )
    rewrite = next(column for column in columns if column.name == COL_FULL_REWRITE)
    assert isinstance(rewrite, ResponseColumnConfig)
    seeded = pd.DataFrame(
        {
            COL_TEXT: ["Alice works here."],
            COL_TAG_NOTATION: ["xml"],
            COL_REWRITE_TAGGED_TEXT: ["<first_name>Alice</first_name> works here."],
            COL_REWRITE_DISPOSITION_BLOCK: [[{"entity_label": "first_name", "entity_value": "Alice",
                                              "sensitivity": "high", "protection_method_suggestion": "generalize"}]],
            COL_REPLACEMENT_MAP_FOR_PROMPT: [{"replacements": []}],
        }
    )  # fmt: skip
    adapter = NddAdapter(data_designer=DataDesigner(artifact_path=tmp_path, model_providers=[_PROVIDER]))

    adapter.run_workflow(
        seeded,
        model_configs=[_model(rewrite.model_alias)],
        columns=[rewrite],
        workflow_name="rewrite-instructions",
    )

    assert len(prompts) == 1
    assert "<user_instructions>" in prompts[0]
    assert _rendered(USER_TEXT) in prompts[0]


def test_rewrite_prompt_without_instructions_is_unchanged(stub_rewrite_model_selection: RewriteModelSelection) -> None:
    def prompt(**kwargs: Any) -> str:
        columns = RewriteGenerationWorkflow().columns(
            selected_models=stub_rewrite_model_selection, privacy_goal=_GOAL, **kwargs
        )
        column = next(column for column in columns if column.name == COL_FULL_REWRITE)
        assert isinstance(column, ResponseColumnConfig)
        return column.prompt

    assert prompt(instructions=None) == prompt(instructions="  ") == prompt()
    assert "user_instructions" not in prompt()


def test_repair_prompt_takes_instructions_as_plain_text() -> None:
    row = {
        COL_TEXT: "Alice works here.",
        COL_REWRITE_BASELINE_TEXT: "Alice works here.",
        COL_REWRITTEN_TEXT: "Alice works here.",
        COL_LEAKAGE_MASS: 1.0,
        COL_ANY_HIGH_LEAKED: True,
        COL_LEAKED_PRIVACY_ITEMS: "- name",
        COL_UTILITY_SCORE: 0.9,
    }
    goal = _GOAL.to_prompt_string()

    with_text = _render_repair_prompt(
        row, RepairParams(privacy_goal_str=goal, max_privacy_leak=1.0, instructions=USER_TEXT)
    )
    without = _render_repair_prompt(row, RepairParams(privacy_goal_str=goal, max_privacy_leak=1.0))

    assert f"\n{USER_TEXT}\n</user_instructions>" in with_text  # not rendered as Jinja, so not wrapped
    assert "{% raw %}" not in with_text
    assert "user_instructions" not in without


def _payload(column: Any) -> str:
    """Everything a column hands its model: its prompt, system prompt and generator parameters."""
    params = getattr(column, "generator_params", None)
    return " ".join(
        str(part)
        for part in (
            getattr(column, "prompt", None),
            getattr(column, "system_prompt", None),
            params.model_dump_json() if params is not None else None,
        )
        if part is not None
    )


def test_combined_graph_gives_instructions_only_to_rewrite_and_repair(
    stub_rewrite_model_selection: RewriteModelSelection, stub_replace_model_selection: ReplaceModelSelection
) -> None:
    graph = CombinedRewriteWorkflow(adapter=Mock()).build_graph(
        selected_models=stub_rewrite_model_selection,
        replace_model_selection=stub_replace_model_selection,
        privacy_goal=_GOAL,
        evaluation=EvaluationCriteria(max_repair_iterations=2),
        data_summary="Support tickets.",
        instructions="MARKER-7731",
    )

    carrying = {column.name for column in graph.columns if "MARKER-7731" in _payload(column)}

    assert carrying == {COL_FULL_REWRITE, *(state.rewritten_text for state in graph.repair_states)}


def test_staged_workflow_gives_instructions_only_to_rewrite_and_repair(
    monkeypatch: pytest.MonkeyPatch, stub_rewrite_model_selection: RewriteModelSelection
) -> None:
    workflow = RewriteWorkflow(adapter=Mock())
    built: list[Any] = []

    def recording(build: Any) -> Any:
        def columns(**kwargs: Any) -> list[Any]:
            result = build(**kwargs)
            built.extend(result)
            return result

        return columns

    def run_columns(adapter: Any, frame: Any, columns: list[Any], **_: Any) -> Any:
        built.extend(columns)
        raise _Stop

    monkeypatch.setattr(rewrite_workflow, "run_columns", run_columns)
    monkeypatch.setattr(workflow._evaluate_wf, "columns", recording(workflow._evaluate_wf.columns))
    monkeypatch.setattr(workflow._repair_wf, "columns", recording(workflow._repair_wf.columns))
    rows = rewrite_workflow._Rows(pd.DataFrame({COL_TEXT: ["Alice works here."]}))

    with pytest.raises(_Stop):
        workflow._pipeline(
            rows,
            model_configs=[],
            selected_models=stub_rewrite_model_selection,
            privacy_goal=_GOAL,
            data_summary="Support tickets.",
            preview_num_records=None,
            strict_entity_protection=False,
            instructions="MARKER-7731",
        )
    workflow._evaluate_repair_stages(
        rows,
        model_configs=[],
        selected_models=stub_rewrite_model_selection,
        privacy_goal=_GOAL,
        evaluation=EvaluationCriteria(max_repair_iterations=1),
        preview_num_records=None,
        instructions="MARKER-7731",
    )

    assert {column.name for column in built if "MARKER-7731" in _payload(column)} == {
        COL_FULL_REWRITE,
        COL_REWRITTEN_TEXT_NEXT,
    }


class _Stop(Exception):
    pass


class _RecordingRunner(RewriteWorkflow):
    """A caller's runner: ``Anonymizer`` calls its ``run`` with the rewrite options after detection."""

    def __init__(self, adapter: Any) -> None:
        super().__init__(adapter)
        self.options: dict[str, Any] = {}

    def run(self, dataframe: pd.DataFrame, **options: Any) -> Any:
        self.options = options
        raise _Stop


def test_anonymizer_passes_rewrite_instructions_to_the_runner(tmp_path: Path) -> None:
    detector = EntityDetectionWorkflow(adapter=Mock())
    detector.detect_frame = Mock(
        side_effect=lambda frame, **_: DetectionFrame(
            dataframe=frame, failed_records=[], source_positions=tuple(range(len(frame)))
        )
    )
    csv_path = tmp_path / "input.csv"
    pd.DataFrame({"text": ["Alice works here."]}).to_csv(csv_path, index=False)
    runner = _RecordingRunner(adapter=Mock())
    anonymizer = Anonymizer(detection_workflow=detector, rewrite_runner=runner)

    with pytest.raises(_Stop):
        anonymizer.run(
            config=AnonymizerConfig(rewrite=Rewrite(privacy_goal=_GOAL, instructions=USER_TEXT), emit_telemetry=False),
            data=AnonymizerInput(source=str(csv_path), text_column="text"),
        )

    assert runner.options["instructions"] == USER_TEXT


def _render_with_datadesigner(template: str, record: dict[str, Any]) -> str:
    """``template`` rendered by DataDesigner's prompt environment, allowed to read ``record``'s columns."""
    env = UserTemplateSandboxEnvironment(allowed_references=list(record))
    env.validate_template(template)
    return env.render_template(template, record)


def test_substitute_instructions_are_sent_as_written() -> None:
    prompt = _get_replacement_mapping_prompt(entities_column=COL_ENTITIES_FOR_REPLACE, instructions=USER_TEXT)

    rendered = _render_with_datadesigner(
        prompt,
        {
            "tagged_text": "<first_name>Alice</first_name> works here.",
            COL_ENTITIES_FOR_REPLACE: [{"value": "Alice", "labels_str": "first_name"}],
            COL_ENTITY_EXAMPLES: "first_name: Maria",
        },
    )

    assert f"Additional instructions: {USER_TEXT}\n" in rendered


def _data_summary_prompts(summary: str) -> dict[str, str]:
    """Every prompt that carries ``data_summary``; each is rendered as Jinja before it is sent."""
    from anonymizer.engine.detection import detection_workflow as detection
    from anonymizer.engine.evaluation.entity_coverage_judge import _coverage_prompt
    from anonymizer.engine.rewrite.domain_classification import _get_domain_classification_prompt
    from anonymizer.engine.rewrite.rewrite_generation import _get_rewrite_prompt
    from anonymizer.engine.rewrite.sensitivity_disposition import _get_sensitivity_disposition_prompt

    return {
        "validation": detection._get_validation_prompt(data_summary=summary, labels=["first_name"]),
        "augmentation": detection._get_augment_prompt(data_summary=summary, labels=["first_name"]),
        "latent": detection._get_latent_prompt(data_summary=summary, privacy_goal=_GOAL),
        "domain": _get_domain_classification_prompt(summary),
        "disposition": _get_sensitivity_disposition_prompt(_GOAL, data_summary=summary),
        "rewrite": _get_rewrite_prompt(_GOAL, summary),
        "entity_coverage": _coverage_prompt(entity_labels=None, data_summary=summary),
    }


@pytest.mark.parametrize("name", list(_data_summary_prompts("x")))
def test_data_summary_is_sent_as_written(name: str) -> None:
    from jinja2 import ChainableUndefined, Environment

    prompt = _data_summary_prompts(USER_TEXT)[name]

    # Lenient on the prompt's own column references, which this render does not supply.
    rendered = Environment(undefined=ChainableUndefined).from_string(prompt).render()

    assert USER_TEXT in rendered


def _render_leniently(prompt: str) -> str:
    """``prompt`` rendered as Jinja, lenient on the prompt's own column references, which this render does not supply."""
    from jinja2 import ChainableUndefined, Environment

    return Environment(undefined=ChainableUndefined).from_string(prompt).render()


TEMPLATE_GOAL = PrivacyGoal(
    protect="Names of people, ids such as {{ 7*7 }} and {% endraw %} markers",
    preserve="The general meaning, including {# notes #} and {{ x }}",
)


def _goal_prompts(goal: PrivacyGoal) -> dict[str, str]:
    """Every prompt that carries the privacy goal and is rendered as Jinja (repair is not, and takes it as is)."""
    from anonymizer.engine.detection import detection_workflow as detection
    from anonymizer.engine.rewrite.final_judge import _judge_prompt
    from anonymizer.engine.rewrite.rewrite_generation import _get_rewrite_prompt
    from anonymizer.engine.rewrite.sensitivity_disposition import _get_sensitivity_disposition_prompt

    return {
        "rewrite": _get_rewrite_prompt(goal),
        "disposition": _get_sensitivity_disposition_prompt(goal),
        "latent": detection._get_latent_prompt(data_summary=None, privacy_goal=goal),
        "final_judge": _judge_prompt(goal),
    }


@pytest.mark.parametrize("name", list(_goal_prompts(_GOAL)))
def test_privacy_goal_is_sent_as_written(name: str) -> None:
    rendered = _render_leniently(_goal_prompts(TEMPLATE_GOAL)[name])

    assert f"PROTECT: {TEMPLATE_GOAL.protect}" in rendered
    assert f"PRESERVE: {TEMPLATE_GOAL.preserve}" in rendered


TEMPLATE_LABEL = "ticket_{{ 7*7 }}_{% endraw %}"


def _label_prompts(label: str) -> dict[str, str]:
    """Every Jinja-rendered prompt that splices label names, given ``label`` as a custom label."""
    from anonymizer.engine.detection import detection_workflow as detection
    from anonymizer.engine.evaluation.entity_coverage_judge import _coverage_prompt

    return {
        "augment": detection._get_augment_prompt(data_summary=None, labels=["first_name", label]),
        "augment_strict": detection._get_augment_prompt(
            data_summary=None, labels=["first_name", label], strict_labels=True
        ),
        "validation": detection._get_validation_prompt(data_summary=None, labels=["first_name", label]),
        "latent_excluded": detection._get_latent_prompt(
            data_summary=None, privacy_goal=_GOAL, excluded_entity_labels=[label]
        ),
        "coverage_scoped": _coverage_prompt(entity_labels=["first_name", label]),
        "coverage_excluded": _coverage_prompt(entity_labels=None, excluded_entity_labels=[label]),
    }


@pytest.mark.parametrize("name", list(_label_prompts("x")))
def test_custom_label_names_are_sent_as_written(name: str) -> None:
    rendered = _render_leniently(_label_prompts(TEMPLATE_LABEL)[name])

    assert TEMPLATE_LABEL in rendered


# sha256 of each prompt built from the default privacy goal and default labels at the base of this change. Text with
# no "{" is not wrapped, so these prompts are unchanged.
_DEFAULT_PROMPT_SHA256 = {
    "augment": "6dba8f64b328975d7b7ac3378981c4ac97b8e9d2e314764cc7f798a50e1bca11",
    "augment_strict": "03088d97ef30f28e6c2133ae87d0dc5f1f0c40b473326b4be8cdac341d87b98b",
    "coverage_all": "ef7e42dea5ce9ca78a1c8da496674e5c13cbf2de187e205c626fd5c2a79a0ce3",
    "coverage_scoped": "148ccd078b84e7d8ef14a5b2c3970fe3d53d8fd23f381b0f4011ef2c0ae214cb",
    "disposition": "005c4641712091e1550363c3b20a3efab01d4c6c5cf24151e3b23b550d35aee8",
    "disposition_strict": "fb33682a533609543d743bf3050229617962a07cd34c4dccefb9d9622786c9bb",
    "final_judge": "749967f77bb0ad1fa9e0cc13f091c759804c9d3bb40c2e17edd505a24ab3cfb0",
    "latent": "c7a1bcd368b60f2a90cd32037f94121b20900f09c5c8d639aba1063bd567160d",
    "latent_excluded": "af9690c3521b56d1daee29b2731ee600a065b5179b5aa95ef5e707c72bd63c4b",
    "rewrite": "75d6b102d39341773ef7c3b8f0c4547a18b8e9ffb6e66bec97626c2ab507585f",
    "validation": "a313578e68d7e7f5c7c273529fe823ddaddd721f67b259898fe5c3901c4e4d97",
}


def _default_prompts() -> dict[str, str]:
    from anonymizer.engine.constants import DEFAULT_ENTITY_LABELS
    from anonymizer.engine.detection import detection_workflow as detection
    from anonymizer.engine.evaluation.entity_coverage_judge import _coverage_prompt
    from anonymizer.engine.rewrite.final_judge import _judge_prompt
    from anonymizer.engine.rewrite.rewrite_generation import _get_rewrite_prompt
    from anonymizer.engine.rewrite.sensitivity_disposition import _get_sensitivity_disposition_prompt

    goal, labels = PrivacyGoal(), sorted(DEFAULT_ENTITY_LABELS)
    return {
        "rewrite": _get_rewrite_prompt(goal),
        "disposition": _get_sensitivity_disposition_prompt(goal),
        "disposition_strict": _get_sensitivity_disposition_prompt(goal, strict_entity_protection=True),
        "final_judge": _judge_prompt(goal),
        "latent": detection._get_latent_prompt(data_summary=None, privacy_goal=goal),
        "latent_excluded": detection._get_latent_prompt(
            data_summary=None, privacy_goal=goal, excluded_entity_labels=["occupation"]
        ),
        "validation": detection._get_validation_prompt(data_summary=None, labels=labels),
        "augment": detection._get_augment_prompt(data_summary=None, labels=labels),
        "augment_strict": detection._get_augment_prompt(data_summary=None, labels=labels, strict_labels=True),
        "coverage_all": _coverage_prompt(entity_labels=None, excluded_entity_labels=["occupation"]),
        "coverage_scoped": _coverage_prompt(entity_labels=labels),
    }


def test_prompts_from_default_goal_and_labels_are_unchanged() -> None:
    import hashlib

    observed = {name: hashlib.sha256(prompt.encode()).hexdigest() for name, prompt in _default_prompts().items()}

    assert observed == _DEFAULT_PROMPT_SHA256
