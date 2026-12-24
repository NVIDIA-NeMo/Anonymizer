# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapt stock and caller-provided protection runners to one invocation with detection."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import TypedDict

import pandas as pd

from anonymizer.config.anonymizer_config import AnonymizerConfig, Rewrite
from anonymizer.config.options import RunContext
from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.constants import RECORD_ID_COLUMN
from anonymizer.engine.detection.detect_step import fold_detection_frame
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.graph_core.authoring import Mention, ProtectionGraph
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.ndd.backend import check_cancelled
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.replace.occurrence_plan import Binding
from anonymizer.engine.replace.replace_runner import ReplacementResult, ReplacementWorkflow
from anonymizer.engine.rewrite.combined_rewrite_workflow import CombinedRewriteWorkflow
from anonymizer.engine.rewrite.rewrite_workflow import RewriteResult, RewriteWorkflow
from anonymizer.engine.row_partitioning import placed_output
from anonymizer.interface.bound_run import BoundCall

logger = logging.getLogger("anonymizer")
_Detect = Callable[[pd.DataFrame], DetectionFrame]
_Result = ReplacementResult | RewriteResult


def _after_detection(
    run: Callable[[pd.DataFrame], _Result], frame: pd.DataFrame, *, detect: _Detect, rewrite: bool
) -> _Result:
    """Only the legacy run() override consumes a ready detection frame and needs placement by record ID."""
    check_cancelled()
    start = time.perf_counter()
    detected = detect(frame)
    elapsed = time.perf_counter() - start
    if rewrite:
        # Apply the graph's nested-span rule and keep the original positions of surviving rows.
        folded, straddling = fold_detection_frame(detected.dataframe)
        positions = detected.source_positions
        if straddling and positions:
            dropped = {failure.record_id for failure in straddling}
            positions = tuple(
                pos
                for pos, key in zip(positions, detected.dataframe[RECORD_ID_COLUMN], strict=True)
                if key not in dropped
            )
        detected = replace(
            detected,
            dataframe=folded,
            failed_records=[*detected.failed_records, *straddling],
            source_positions=positions,
        )

    # The override can edit its copy. Placement uses the original IDs and never trusts an override's outcomes.
    check_cancelled()
    result = run(detected.dataframe.copy())
    check_cancelled()
    placed, later = placed_output(
        detected.dataframe,
        result.dataframe,
        detected.failed_records,
        list(result.failed_records),
        "rewrite" if rewrite else "replace",
    )
    output = RewriteResult if rewrite else ReplacementResult
    return output(
        dataframe=placed,
        failed_records=[*detected.failed_records, *later],
        detection=detected,
        detection_elapsed=elapsed,
    )


class _ReplacementOptions(TypedDict, total=False):
    session: Session
    binding_graph: ProtectionGraph
    resolver: Callable[[Mention, Binding], Binding]
    proposal_workflow: LlmReplaceWorkflow | None


class _RewriteOptions(TypedDict, total=False):
    instructions: str
    rewrite_config: Rewrite
    binding_graph: ProtectionGraph


def execute_protection(
    frame: pd.DataFrame,
    *,
    detect: _Detect,
    config: AnonymizerConfig,
    context: RunContext,
    replace_runner: ReplacementWorkflow,
    rewrite_runner: RewriteWorkflow,
    session: Session | None,
    graph: ProtectionGraph | None,
    bound: BoundCall | None,
) -> _Result:
    """Execute exactly one selected workflow. Stock runners own detection inside their graph."""

    def detect_and_announce(source: pd.DataFrame) -> DetectionFrame:
        result = detect(source)
        if bound is not None:
            bound.record_detection(source, result)
        logger.info("🔄 Running replacement" if config.replace is not None else "✏️ Running rewrite pipeline")
        return result

    # Only pass optional keywords when used. Older overrides may predate those options.
    models = list(context.model_configs)
    if config.replace is not None:
        options: _ReplacementOptions = {}
        if session is not None and session.mode.stable_replacements:
            options["session"] = session
        if graph is not None:
            options["binding_graph"] = graph
        if bound is not None and isinstance(config.replace, Substitute):
            options.update(resolver=bound.resolve, proposal_workflow=bound.workflow)
        override = replace_runner.__class__.run is not ReplacementWorkflow.run
        invoke = partial(
            replace_runner.run if override else replace_runner.run_with_detection,
            replace_method=config.replace,
            model_configs=models,
            selected_models=context.models.replace,
            preview_num_records=context.preview_num_records,
            **options,
        )
    else:
        rewrite = config.rewrite
        assert rewrite is not None
        extra: _RewriteOptions = {}
        if rewrite.instructions:
            extra["instructions"] = rewrite.instructions
        if rewrite.evaluator is not None or rewrite.targeted_repair or graph is not None:
            extra["rewrite_config"] = rewrite
        if graph is not None:
            extra["binding_graph"] = graph
        override = rewrite_runner.__class__.run not in (RewriteWorkflow.run, CombinedRewriteWorkflow.run)
        invoke = partial(
            rewrite_runner.run if override else rewrite_runner.run_with_detection,
            model_configs=models,
            selected_models=context.models.rewrite,
            replace_model_selection=context.models.replace,
            privacy_goal=rewrite.privacy_goal,
            evaluation=rewrite.evaluation,
            data_summary=context.data_summary,
            preview_num_records=context.preview_num_records,
            strict_entity_protection=rewrite.strict_entity_protection,
            **extra,
        )

    if override:
        return _after_detection(invoke, frame, detect=detect_and_announce, rewrite=config.replace is None)
    return invoke(frame, detect=detect_and_announce)
