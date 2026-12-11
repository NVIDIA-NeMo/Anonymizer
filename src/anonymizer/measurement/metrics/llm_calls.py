# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations


def estimate_llm_calls_by_stage(
    *,
    mode: str,
    strategy: str,
    has_grouped_entities: bool,
    decision_request_count: int | None,
    repair_iterations: int = 0,
    replace_map_generation_uses_llm: bool = True,
) -> dict[str, int | None]:
    """Estimate nominal model calls for one record, split by workflow stage.

    ``entity_detection`` counts the detector and augmenter calls; ``entity_decision`` counts decision-model requests
    (one per candidate, not counting the follow-up request when a relabel moves a span to another label family).
    """
    detection_calls = None if decision_request_count is None else 2
    replace_map_generation = 0
    if replace_map_generation_uses_llm and has_grouped_entities and (mode == "rewrite" or strategy == "Substitute"):
        replace_map_generation = 1

    if mode != "rewrite":
        return {
            "entity_detection": detection_calls,
            "entity_decision": decision_request_count,
            "replace_map_generation": replace_map_generation,
        }

    rewrite_body_calls = has_grouped_entities
    return {
        "entity_detection": detection_calls,
        "entity_decision": decision_request_count,
        "latent_entity_detection": 1 if rewrite_body_calls else 0,
        "replace_map_generation": replace_map_generation,
        "rewrite_pipeline": 5 if rewrite_body_calls else 0,
        "rewrite_evaluate": 3 * (1 + repair_iterations) if rewrite_body_calls else 0,
        "rewrite_repair": repair_iterations if rewrite_body_calls else 0,
        "rewrite_final_judge": 0,
    }
