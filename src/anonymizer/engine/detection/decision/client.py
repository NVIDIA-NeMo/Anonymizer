# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Async client for the System One decision API (``POST {endpoint}/systemone``).

A request carries ``{"model", "state", "questions"}``; the response carries ``{"answers": {name: answer}}``, where a
``noul`` answer has a probability under ``"noul"`` and a ``choice`` answer has ``"probabilities"`` per option.

The API key is resolved when the client is built and is only ever placed in the Authorization header; it is never
logged or included in error messages.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger("anonymizer.detection.decision")

SYSTEM_ONE_PATH = "/systemone"
_RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class DecisionModelError(RuntimeError):
    """A decision-model request failed after its retries."""


def resolve_api_key(api_key: str | None) -> str | None:
    """Resolve a provider ``api_key`` the way DataDesigner does: an environment variable name, else the literal."""
    if api_key is None or not api_key.strip() or api_key.strip().upper() == "EMPTY":
        return None
    return os.environ.get(api_key, api_key)


def system_one_url(endpoint: str) -> str:
    """The System One route under a provider endpoint (``https://host/v1`` -> ``https://host/v1/systemone``)."""
    base = endpoint.rstrip("/")
    return base if base.endswith(SYSTEM_ONE_PATH) else base + SYSTEM_ONE_PATH


@dataclass
class SystemOneClient:
    """Sends System One requests with bounded concurrency and retries on transient errors.

    Attributes:
        url: Full System One URL.
        model: Model id sent in every request body.
        api_key: Resolved key, or ``None`` for an unauthenticated server.
        max_parallel_requests: Requests in flight at once across every record this client serves.
        timeout: Seconds per request.
        max_retries: Retries after the first attempt for transient HTTP errors and connection failures.
        extra_headers: Additional request headers (from the provider config).
    """

    url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    max_parallel_requests: int = 16
    timeout: float = 120.0
    max_retries: int = 4
    extra_headers: dict[str, str] = field(default_factory=dict, repr=False)
    _semaphore: asyncio.Semaphore | None = field(default=None, init=False, repr=False)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def decide(self, http: httpx.AsyncClient, *, state: dict[str, Any], questions: dict[str, Any]) -> dict:
        """Ask ``questions`` about ``state`` and return the ``answers`` mapping."""
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_parallel_requests)
        body = {"model": self.model, "state": state, "questions": questions}
        async with self._semaphore:
            response = await self._post_with_retries(http, body)
        answers = response.get("answers")
        if not isinstance(answers, dict):
            raise DecisionModelError("decision-model response has no answers")
        return answers

    async def _post_with_retries(self, http: httpx.AsyncClient, body: dict[str, Any]) -> dict:
        for attempt in range(self.max_retries + 1):
            try:
                response = await http.post(self.url, json=body, headers=self._headers(), timeout=self.timeout)
            except httpx.TransportError as exc:
                if attempt == self.max_retries:
                    raise DecisionModelError(f"decision-model request failed: {type(exc).__name__}") from None
            else:
                if response.status_code < 400:
                    return response.json()
                if response.status_code not in _RETRY_STATUS or attempt == self.max_retries:
                    raise DecisionModelError(
                        f"decision-model request failed with HTTP {response.status_code}: {response.text[:300]}"
                    )
            delay = min(30.0, 2**attempt + random.random())
            logger.warning("decision-model request failed; retrying in %.1fs (attempt %d)", delay, attempt + 1)
            await asyncio.sleep(delay)
        raise AssertionError("unreachable")
