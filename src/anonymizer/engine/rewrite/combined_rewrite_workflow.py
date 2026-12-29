# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from data_designer.config import SkipConfig, custom_column_generator
from data_designer.config.column_configs import CustomColumnConfig, LLMStructuredColumnConfig
from data_designer.config.column_types import ColumnConfigT
from data_designer.config.models import ModelConfig

from anonymizer.config.models import ReplaceModelSelection, RewriteModelSelection
from anonymizer.config.rewrite import EvaluationCriteria, PrivacyGoal
from anonymizer.engine.constants import (
    COL_ANY_HIGH_LEAKED,
    COL_ENTITIES_BY_VALUE,
    COL_ENTITIES_FOR_REPLACE,
    COL_ENTITIES_FOR_REPLACE_JSON,
    COL_ENTITY_EXAMPLES,
    COL_EVALUATION_UNAVAILABLE,
    COL_LEAKAGE_MASS,
    COL_LEAKED_PRIVACY_ITEMS,
    COL_NEEDS_HUMAN_REVIEW,
    COL_NEEDS_REPAIR,
    COL_PRIVACY_ITEMS_OMITTED,
    COL_PRIVACY_QA_REANSWER,
    COL_QUALITY_QA_COMPARE,
    COL_QUALITY_QA_REANSWER,
    COL_REPAIR_ITERATIONS,
    COL_REPLACEMENT_MAP,
    COL_REPLACEMENT_MAP_RAW,
    COL_REPLACEMENT_MAP_SOURCE,
    COL_REWRITE_REPLACEMENT_READY,
    COL_REWRITTEN_TEXT,
    COL_REWRITTEN_TEXT_INITIAL,
    COL_REWRITTEN_TEXT_NEXT,
    COL_UTILITY_SCORE,
    COL_WEIGHTED_LEAKAGE_RATE,
)
from anonymizer.engine.ndd.adapter import NddAdapter
from anonymizer.engine.ndd.model_loader import resolve_model_alias
from anonymizer.engine.ndd.model_response import step_names
from anonymizer.engine.ndd.workflow_utils import run_columns
from anonymizer.engine.replace.llm_replace_workflow import (
    REPLACEMENT_MAP_SOURCE_LLM,
    _create_entity_examples,
    _enrich_entities_for_template,
    _filter_replacement_map_to_input_entities,
    _fold_replacement_maps,
    _get_replacement_mapping_prompt,
    _requested_values,
)
from anonymizer.engine.rewrite.evaluate import EvaluateWorkflow
from anonymizer.engine.rewrite.parsers import normalize_payload
from anonymizer.engine.rewrite.repair import RepairWorkflow
from anonymizer.engine.rewrite.response_summary import evaluation_unavailable
from anonymizer.engine.rewrite.review import ReviewRun
from anonymizer.engine.rewrite.rewrite_workflow import (
    _EVALUATION_PAYLOAD_COLUMNS,
    RewriteWorkflow,
    _join_new_columns,
    _Rows,
)
from anonymizer.engine.row_partitioning import ROW_ORDER_COL
from anonymizer.engine.schemas import EntitiesByValueSchema, EntityReplacementMapSchema

logger = logging.getLogger("anonymizer.rewrite.combined_workflow")


@dataclass(frozen=True)
class EvaluationState:
    iteration: int
    rewritten_text: str
    quality_reanswer: str
    privacy_reanswer: str
    privacy_omitted: str
    quality_compare: str
    utility_score: str
    leakage_mass: str
    weighted_leakage_rate: str
    any_high_leaked: str
    needs_repair: str

    def columns(self) -> dict[str, str]:
        """Canonical names to this round's columns, in dependency order."""
        return {
            COL_REWRITTEN_TEXT: self.rewritten_text,
            COL_QUALITY_QA_REANSWER: self.quality_reanswer,
            COL_PRIVACY_QA_REANSWER: self.privacy_reanswer,
            COL_PRIVACY_ITEMS_OMITTED: self.privacy_omitted,
            COL_QUALITY_QA_COMPARE: self.quality_compare,
            COL_UTILITY_SCORE: self.utility_score,
            COL_LEAKAGE_MASS: self.leakage_mass,
            COL_WEIGHTED_LEAKAGE_RATE: self.weighted_leakage_rate,
            COL_ANY_HIGH_LEAKED: self.any_high_leaked,
            COL_NEEDS_REPAIR: self.needs_repair,
        }


@dataclass(frozen=True)
class RepairState:
    iteration: int
    leaked_items: str
    rewritten_text: str


@dataclass(frozen=True)
class CombinedRewriteGraph:
    columns: list[ColumnConfigT]
    evaluation_states: list[EvaluationState]
    repair_states: list[RepairState]
    internal_columns: list[str]


def _iteration_column(column: str, iteration: int) -> str:
    return f"{column}__iteration_{iteration}"


def _evaluation_state(iteration: int, rewritten_text: str) -> EvaluationState:
    return EvaluationState(
        iteration=iteration,
        rewritten_text=rewritten_text,
        quality_reanswer=_iteration_column(COL_QUALITY_QA_REANSWER, iteration),
        privacy_reanswer=_iteration_column(COL_PRIVACY_QA_REANSWER, iteration),
        privacy_omitted=_iteration_column(COL_PRIVACY_ITEMS_OMITTED, iteration),
        quality_compare=_iteration_column(COL_QUALITY_QA_COMPARE, iteration),
        utility_score=_iteration_column(COL_UTILITY_SCORE, iteration),
        leakage_mass=_iteration_column(COL_LEAKAGE_MASS, iteration),
        weighted_leakage_rate=_iteration_column(COL_WEIGHTED_LEAKAGE_RATE, iteration),
        any_high_leaked=_iteration_column(COL_ANY_HIGH_LEAKED, iteration),
        needs_repair=_iteration_column(COL_NEEDS_REPAIR, iteration),
    )


def _repair_state(iteration: int) -> RepairState:
    return RepairState(
        iteration=iteration,
        leaked_items=_iteration_column(COL_LEAKED_PRIVACY_ITEMS, iteration),
        rewritten_text=_iteration_column(COL_REWRITTEN_TEXT_NEXT, iteration),
    )


@custom_column_generator(
    required_columns=[COL_ENTITIES_BY_VALUE],
    side_effect_columns=[COL_ENTITIES_FOR_REPLACE, COL_ENTITIES_FOR_REPLACE_JSON],
)
def _prepare_replacement_inputs(row: dict[str, Any]) -> dict[str, Any]:
    parsed = EntitiesByValueSchema.from_raw(row.get(COL_ENTITIES_BY_VALUE))
    row[COL_ENTITY_EXAMPLES] = _create_entity_examples(parsed)
    row[COL_ENTITIES_FOR_REPLACE] = _enrich_entities_for_template(parsed)
    row[COL_ENTITIES_FOR_REPLACE_JSON] = json.dumps(row[COL_ENTITIES_FOR_REPLACE])
    return row


@custom_column_generator(
    required_columns=[COL_REPLACEMENT_MAP_RAW, COL_ENTITIES_BY_VALUE],
    side_effect_columns=[COL_REPLACEMENT_MAP_SOURCE],
)
def _filter_replacement_map(row: dict[str, Any]) -> dict[str, Any]:
    parsed = EntitiesByValueSchema.from_raw(row.get(COL_ENTITIES_BY_VALUE))
    requested = bool(parsed.entities_by_value)  # a row with no entity skipped the request
    filtered = _filter_replacement_map_to_input_entities(
        raw_map=row.get(COL_REPLACEMENT_MAP_RAW, {"replacements": []}) if requested else {"replacements": []},
        parsed_entities=parsed,
    )
    row[COL_REPLACEMENT_MAP] = _fold_replacement_maps([filtered], "record", [_requested_values(parsed)])[0]
    row[COL_REPLACEMENT_MAP_SOURCE] = REPLACEMENT_MAP_SOURCE_LLM
    return row


def _replacement_columns(selected_models: ReplaceModelSelection) -> list[ColumnConfigT]:
    replace_alias = resolve_model_alias("replacement_generator", selected_models)
    return [
        CustomColumnConfig(
            name=COL_ENTITY_EXAMPLES,
            generator_function=_prepare_replacement_inputs,
        ),
        LLMStructuredColumnConfig(
            name=COL_REPLACEMENT_MAP_RAW,
            prompt=_get_replacement_mapping_prompt(entities_column=COL_ENTITIES_FOR_REPLACE),
            model_alias=replace_alias,
            output_format=EntityReplacementMapSchema,
            # A row with only latent entities has nothing to replace: no request, and no unparsed map to drop it.
            skip=SkipConfig(when=f"{{{{ not {COL_ENTITIES_FOR_REPLACE} }}}}"),
        ),
        CustomColumnConfig(
            name=COL_REPLACEMENT_MAP,
            generator_function=_filter_replacement_map,
            propagate_skip=False,  # a skipped request's row still gets its (empty) map
        ),
    ]


def _canonical_row(row: dict[str, Any], mapping: dict[str, str]) -> dict[str, Any]:
    canonical = row.copy()
    for original, remapped in mapping.items():
        if remapped in row:
            canonical[original] = row[remapped]
    return canonical


def _remap_custom_column(
    column: ColumnConfigT,
    mapping: dict[str, str],
    *,
    skip: SkipConfig | None = None,
) -> CustomColumnConfig:
    if not isinstance(column, CustomColumnConfig):
        raise TypeError(f"Expected CustomColumnConfig, got {type(column).__name__}")

    generator = column.generator_function
    metadata = generator.custom_column_metadata
    aliases = list(metadata["model_aliases"])
    outputs = {name: mapping.get(name, name) for name in (column.name, *metadata["side_effect_columns"])}
    remapped = custom_column_generator(
        required_columns=[mapping.get(name, name) for name in metadata["required_columns"]],
        side_effect_columns=[outputs[name] for name in metadata["side_effect_columns"]],
        model_aliases=aliases,
    )

    def publish(row: dict[str, Any], generated: dict[str, Any]) -> dict[str, Any]:
        for original, renamed in outputs.items():
            row[renamed] = generated.get(original)
        return row

    if aliases:

        @remapped
        async def remapped_generator(row: dict[str, Any], generator_params: Any, models: dict) -> dict[str, Any]:
            with step_names(mapping):  # each round's requests count in that round's window
                generated = await generator(_canonical_row(row, mapping), generator_params, models)
            return publish(row, generated)

    elif column.generator_params is not None:

        @remapped
        def remapped_generator(row: dict[str, Any], generator_params: Any) -> dict[str, Any]:
            return publish(row, generator(_canonical_row(row, mapping), generator_params))

    else:

        @remapped
        def remapped_generator(row: dict[str, Any]) -> dict[str, Any]:
            return publish(row, generator(_canonical_row(row, mapping)))

    updates: dict[str, Any] = {
        "name": mapping.get(column.name, column.name),
        "generator_function": remapped_generator,
    }
    if skip is not None:
        updates["skip"] = skip
    return column.model_copy(update=updates)


def _evaluation_columns(
    adapter: NddAdapter,
    *,
    selected_models: RewriteModelSelection,
    evaluation: EvaluationCriteria,
    state: EvaluationState,
    review: ReviewRun | None = None,
) -> list[ColumnConfigT]:
    mapping = state.columns()
    return [
        _remap_custom_column(column, mapping)
        for column in EvaluateWorkflow(adapter).columns(
            selected_models=selected_models,
            evaluation=evaluation,
            review=review,
            revision=state.iteration,
        )
    ]


def _repair_columns(
    adapter: NddAdapter,
    *,
    selected_models: RewriteModelSelection,
    privacy_goal: PrivacyGoal,
    evaluation: EvaluationCriteria,
    previous: EvaluationState,
    state: RepairState,
    instructions: str | None = None,
    review: ReviewRun | None = None,
) -> list[ColumnConfigT]:
    mapping = {
        COL_PRIVACY_QA_REANSWER: previous.privacy_reanswer,
        COL_REWRITTEN_TEXT: previous.rewritten_text,
        COL_LEAKAGE_MASS: previous.leakage_mass,
        COL_WEIGHTED_LEAKAGE_RATE: previous.weighted_leakage_rate,
        COL_ANY_HIGH_LEAKED: previous.any_high_leaked,
        COL_UTILITY_SCORE: previous.utility_score,
        COL_LEAKED_PRIVACY_ITEMS: state.leaked_items,
        COL_REWRITTEN_TEXT_NEXT: state.rewritten_text,
    }
    columns = RepairWorkflow(adapter).columns(
        selected_models=selected_models,
        privacy_goal=privacy_goal,
        effective_threshold=evaluation.repair_threshold,
        instructions=instructions,
        review=review,
        revision=previous.iteration,
    )
    condition = SkipConfig(when=f"{{{{ not {previous.needs_repair} }}}}")
    return [
        _remap_custom_column(column, mapping, skip=condition if index == 0 else None)
        for index, column in enumerate(columns)
    ]


def _finalization_column(states: list[EvaluationState]) -> CustomColumnConfig:
    mappings = [state.columns() for state in states]
    required_columns = list(dict.fromkeys(name for mapping in mappings for name in mapping.values()))
    required_columns.append(COL_REWRITE_REPLACEMENT_READY)
    side_effect_columns = [
        COL_EVALUATION_UNAVAILABLE,
        COL_PRIVACY_ITEMS_OMITTED,
        COL_QUALITY_QA_REANSWER,
        COL_PRIVACY_QA_REANSWER,
        COL_QUALITY_QA_COMPARE,
        COL_UTILITY_SCORE,
        COL_LEAKAGE_MASS,
        COL_WEIGHTED_LEAKAGE_RATE,
        COL_ANY_HIGH_LEAKED,
        COL_NEEDS_REPAIR,
        COL_REPAIR_ITERATIONS,
        COL_NEEDS_HUMAN_REVIEW,
        COL_REWRITTEN_TEXT_NEXT,
    ]

    @custom_column_generator(
        required_columns=required_columns,
        side_effect_columns=side_effect_columns,
    )
    def finalize(row: dict[str, Any]) -> dict[str, Any]:
        chosen = next((i for i in reversed(range(len(states))) if row.get(states[i].needs_repair) is not None), 0)
        state = states[chosen]
        # The rounds before the chosen one are dropped with the internal columns: keep which steps had no response.
        # ``_quality_qa`` is not required: the evaluation columns already wait for it, and a graph may lack it.
        unavailable = 0
        for earlier in states[: chosen + 1]:
            unavailable |= evaluation_unavailable(
                row,
                rewritten_text=earlier.rewritten_text,
                quality_reanswer=earlier.quality_reanswer,
                quality_compare=earlier.quality_compare,
                privacy_reanswer=earlier.privacy_reanswer,
                privacy_omitted=earlier.privacy_omitted,
            )
        row[COL_EVALUATION_UNAVAILABLE] = unavailable
        # Only the chosen round's omission counts against its candidate; earlier ones are in the summary bit above.
        for name, column in mappings[chosen].items():
            value = row.get(column)
            row[name] = normalize_payload(value) if name in _EVALUATION_PAYLOAD_COLUMNS else value
        row[COL_REPAIR_ITERATIONS] = state.iteration
        # As staged keeps ``_rewritten_text__next``: the candidate of the round chosen above, None before any repair.
        row[COL_REWRITTEN_TEXT_NEXT] = row[COL_REWRITTEN_TEXT] if state.iteration > 0 else None
        # A placeholder that keeps the column's place and type: ``_finish_rows`` assigns the flag after the final checks.
        row[COL_NEEDS_HUMAN_REVIEW] = False
        return row

    return CustomColumnConfig(
        name=COL_REWRITTEN_TEXT,
        generator_function=finalize,
        propagate_skip=False,
    )


class CombinedRewriteWorkflow(RewriteWorkflow):
    """Proof-of-concept rewrite workflow executed as one DataDesigner graph."""

    _stage = "CombinedRewriteWorkflow.run"

    def build_graph(
        self,
        *,
        selected_models: RewriteModelSelection,
        replace_model_selection: ReplaceModelSelection,
        privacy_goal: PrivacyGoal,
        evaluation: EvaluationCriteria,
        data_summary: str | None = None,
        strict_entity_protection: bool = False,
        instructions: str | None = None,
        review: ReviewRun | None = None,
    ) -> CombinedRewriteGraph:
        columns = _replacement_columns(replace_model_selection)
        pipeline = self._pipeline_columns(
            selected_models, privacy_goal, data_summary, strict_entity_protection, instructions
        )
        columns.extend(
            _remap_custom_column(column, {COL_REWRITTEN_TEXT: COL_REWRITTEN_TEXT_INITIAL})
            if column.name == COL_REWRITTEN_TEXT
            else column
            for column in pipeline
        )
        loop = self._evaluation_graph(selected_models, privacy_goal, evaluation, instructions, review)
        internal = [
            COL_ENTITY_EXAMPLES,
            COL_ENTITIES_FOR_REPLACE,
            COL_ENTITIES_FOR_REPLACE_JSON,
            COL_REPLACEMENT_MAP_RAW,
        ]
        return CombinedRewriteGraph(
            columns + loop.columns, loop.evaluation_states, loop.repair_states, internal + loop.internal_columns
        )

    def _evaluation_graph(
        self,
        selected_models: RewriteModelSelection,
        privacy_goal: PrivacyGoal,
        evaluation: EvaluationCriteria,
        instructions: str | None,
        review: ReviewRun | None,
    ) -> CombinedRewriteGraph:
        """Each repair consumes the preceding evaluation and feeds one more evaluation."""
        columns: list[ColumnConfigT] = []
        states: list[EvaluationState] = []
        repairs: list[RepairState] = []
        text = COL_REWRITTEN_TEXT_INITIAL
        for iteration in range(evaluation.max_repair_iterations + 1):
            state = _evaluation_state(iteration, text)
            states.append(state)
            columns.extend(
                _evaluation_columns(
                    self._adapter, selected_models=selected_models, evaluation=evaluation, state=state, review=review
                )
            )
            if iteration == evaluation.max_repair_iterations:
                break
            repair = _repair_state(iteration)
            repairs.append(repair)
            columns.extend(
                _repair_columns(
                    self._adapter,
                    selected_models=selected_models,
                    privacy_goal=privacy_goal,
                    evaluation=evaluation,
                    previous=state,
                    state=repair,
                    review=review,
                    instructions=instructions,
                )
            )
            text = repair.rewritten_text
        columns.append(_finalization_column(states))
        internal = [name for state in states for name in state.columns().values()]
        internal.extend(repair.leaked_items for repair in repairs)
        return CombinedRewriteGraph(columns, states, repairs, internal)

    def _produce(
        self,
        rows: _Rows,
        *,
        model_configs: list[ModelConfig],
        selected_models: RewriteModelSelection,
        replace_model_selection: ReplaceModelSelection,
        privacy_goal: PrivacyGoal,
        evaluation: EvaluationCriteria,
        data_summary: str | None = None,
        preview_num_records: int | None = None,
        strict_entity_protection: bool = False,
        instructions: str | None = None,
    ) -> Callable[[], None]:
        """Label classification, then one combined workflow call over ``rows``, leaving the final candidates in
        ``rows.frame``."""

        def generate() -> None:
            self._entity_classification_wf.classify_rows(
                rows.frame, adapter=self._adapter, model_configs=model_configs, selected_models=selected_models
            )
            extra: dict[str, Any] = {}
            if rows.review and type(self).build_graph is CombinedRewriteWorkflow.build_graph:
                extra["review"] = rows.review
            graph = self.build_graph(
                selected_models=selected_models,
                replace_model_selection=replace_model_selection,
                privacy_goal=privacy_goal,
                evaluation=evaluation,
                data_summary=data_summary,
                strict_entity_protection=strict_entity_protection,
                **extra,
                # Only when set: a caller's build_graph override may keep the 0.4.0 signature, which lacks it.
                **({"instructions": instructions} if instructions else {}),
            )
            run_result, _ = run_columns(
                self._adapter,
                rows.frame,
                graph.columns,
                model_configs=model_configs,
                workflow_name="rewrite-combined",
                ordinals=tuple(rows.frame[ROW_ORDER_COL]) if rows.review else None,
                preview_num_records=preview_num_records,
            )
            rows.frame = _join_new_columns(
                rows.frame, run_result.dataframe, source_positions=run_result.source_positions
            ).drop(columns=graph.internal_columns, errors="ignore")
            rows.failed.extend(run_result.failed_records)

        return generate
