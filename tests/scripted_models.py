# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test helper: a model client that answers DataDesigner requests from a per-alias script, for tests that run a
malformed or crafted reply through the real DataDesigner run and model facade."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from data_designer.config.models import ModelConfig, ModelProvider
from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionRequest, ChatCompletionResponse

PROVIDER = ModelProvider(name="scripted", endpoint="http://scripted.invalid/v1", api_key="unused")

# A second, clean record keeps the run alive when the first record fails (DataDesigner raises when no record survives).
OTHER_TEXT = "Nothing to see."
OTHER_REPLIES = {
    "scripted-detector": '{"entities": []}',
    "scripted-augmenter": '```json\n{"entities": []}\n```',
    "scripted-domain": '{"domain": "META_TEXT", "domain_confidence": 0.5}',
    "scripted-rewriter": '{"rewritten_text": "Nothing to see."}',
    "scripted-meaning": '{"units": [{"id": 1, "aspect": "Topic", "unit": "Nothing to see.", "importance": "important"}]}',
}
GOOD_QA = (
    '```json\n{"items": [{"id": 1, "aspect": "Charge", "importance": "important", '
    '"question": "What is charged?", "reference_answer": "The card."}]}\n```'
)

MESSAGE_COUNTS: dict[str, list[int]] = defaultdict(list)


class ScriptedClient:
    """Replies per alias from a script for the record under test; the last reply repeats once the script runs out.

    Requests for the clean record get a fixed well-formed reply and are not counted.
    """

    def __init__(self, alias: str, script: dict[str, list[str]], calls: dict[str, int]) -> None:
        self._alias = alias
        self._script = script
        self._calls = calls

    def _response(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        if OTHER_TEXT in json.dumps(request.messages, default=str):
            content = OTHER_REPLIES.get(self._alias, GOOD_QA)
            return ChatCompletionResponse(message=AssistantMessage(content=content))
        replies = self._script[self._alias]
        index = self._calls[self._alias]
        self._calls[self._alias] += 1
        MESSAGE_COUNTS[self._alias].append(len(request.messages))
        return ChatCompletionResponse(message=AssistantMessage(content=replies[min(index, len(replies) - 1)]))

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


def model(alias: str) -> ModelConfig:
    return ModelConfig(alias=alias, model=alias, provider=PROVIDER.name, skip_health_check=True)
