# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind the Substitute slot transport to one dataset builder."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from typing import Any

from data_designer.config.column_configs import LLMStructuredColumnConfig
from data_designer.engine.column_generators.generators.llm_completion import LLMStructuredCellGenerator
from pydantic import BaseModel, PrivateAttr

from anonymizer.engine.constants import COL_SLOT_REQUEST_ATTEMPT, COL_SLOT_REQUEST_ID
from anonymizer.engine.errors import AnonymizerWorkflowError
from anonymizer.engine.ndd._source_frame import designer_hook
from anonymizer.engine.ndd.context_budget import PreparedAttempt, guarded_agenerate


class SlotColumn(LLMStructuredColumnConfig):
    """Mark only slot requests. Other structured calls can share both column name and model alias."""

    # This column belongs to one packing attempt. Store only the host envelope and
    # admission proof, outside the submitted config, prompt, seed and trace.
    _initial: dict[tuple[str, int], PreparedAttempt] = PrivateAttr(default_factory=dict)

    @staticmethod
    def _key(record: Mapping[str, object]) -> tuple[str, int] | None:
        key, attempt = record.get(COL_SLOT_REQUEST_ID), record.get(COL_SLOT_REQUEST_ATTEMPT)
        return (key, attempt) if isinstance(key, str) and type(attempt) is int else None

    def remember(self, record: Mapping[str, object], prepared: PreparedAttempt) -> None:
        if (key := self._key(record)) is not None and prepared.size is not None and prepared.fits is not False:
            self._initial[key] = prepared

    def retain(self, selected: Iterable[tuple[str, int]]) -> None:
        """Discard proofs for speculative reads that were split after an unknown width."""
        if self._initial:
            for key in self._initial.keys() - set(selected):
                del self._initial[key]

    def take(self, record: Mapping[str, object]) -> PreparedAttempt | None:
        key = self._key(record)
        return self._initial.pop(key, None) if key is not None else None

    def native(self) -> LLMStructuredColumnConfig:
        # DataDesigner selects generators by exact config type. Submit the validated fields under
        # the native type and retain the selection in the adapter for this run only.
        return LLMStructuredColumnConfig.model_construct(_fields_set=self.model_fields_set, **dict(self))


def slot_column(
    *,
    name: str,
    model_alias: str,
    prompt: str,
    output_format: dict[str, Any] | type[BaseModel],
    system_prompt: str | None = None,
) -> SlotColumn:
    return SlotColumn(
        name=name, model_alias=model_alias, prompt=prompt, output_format=output_format, system_prompt=system_prompt
    )


class _SlotGenerator(LLMStructuredCellGenerator):
    slot: SlotColumn

    def generate(self, data: dict) -> dict:
        raise AnonymizerWorkflowError("Substitute slots require asynchronous DataDesigner generation")

    async def agenerate(self, data: dict) -> dict:
        kwargs = self._prepare_generation_kwargs(data)
        # Let DD render the actual stored row. The transport rechecks any drift before sending.
        response, trace = await guarded_agenerate(
            self.model, native_trace=True, prepared=self.slot.take(data), **kwargs
        )
        return self._process_generation_result(data, response, trace)


@contextmanager
def bind_slot_generators(builder: Any, slots: Mapping[str, SlotColumn]) -> Generator[None]:
    """Keep the native graph and rendering, replacing only explicitly selected generators before scheduling."""

    def initialize(original: Callable[..., Any]) -> Any:
        generators, graph = original()
        pending = set(slots)
        for index, generator in enumerate(generators):
            if isinstance(generator, LLMStructuredCellGenerator) and generator.config.name in pending:
                replacement = _SlotGenerator(config=generator.config, resource_provider=generator.resource_provider)
                replacement.slot = slots[generator.config.name]
                generators[index] = replacement
                pending.remove(generator.config.name)
        if pending:
            raise AnonymizerWorkflowError("DataDesigner did not create the expected Substitute slot generator")
        return generators, graph

    try:
        with designer_hook(builder, "_initialize_generators_and_graph", initialize):
            yield
    finally:
        for column in slots.values():
            column._initial.clear()
