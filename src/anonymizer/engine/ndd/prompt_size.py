# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The size of a prompt as DataDesigner renders it, measured before the request is sent.

DataDesigner's secure rendering engine (its default) refuses to render a prompt longer than ``PROMPT_CHAR_LIMIT``
characters, and the refusal reaches the caller only as a generic generation failure, or as a raise when it is the run's
only row. Its native engine has no such limit. A request builder asks ``prompt_char_limit`` for the run's limit and,
when there is one, measures each row's prompt here first and fails a row over it itself. Rendering only measures:
nothing is executed.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping

from data_designer.config.run_config import JinjaRenderingEngine, RunConfig
from data_designer.config.utils.misc import extract_keywords_from_jinja2_template
from data_designer.engine.processing.ginja.environment import MAX_RENDERED_LEN, UserTemplateSandboxEnvironment
from data_designer.engine.processing.utils import deserialize_json_values, prepare_template_context

PROMPT_CHAR_LIMIT: int = MAX_RENDERED_LEN
"""The longest prompt, in characters, that DataDesigner renders (its secure engine's ``MAX_RENDERED_LEN``)."""


def prompt_char_limit(run_config: RunConfig | None) -> int | None:
    """The longest prompt a run under ``run_config`` renders: ``PROMPT_CHAR_LIMIT`` under the secure engine, which
    is also the engine without a run config; None under the native engine, which renders any length."""
    engine = run_config.jinja_rendering_engine if run_config is not None else JinjaRenderingEngine.SECURE
    return PROMPT_CHAR_LIMIT if JinjaRenderingEngine(engine) == JinjaRenderingEngine.SECURE else None


def rendered_prompt_chars(
    template: str, record: Mapping[str, object], *, keep_scalar_strings: bool = False
) -> int | None:
    """The length in characters of ``template`` rendered for ``record`` as DataDesigner's secure engine renders an LLM
    prompt: the columns the template reads, prepared as ``RunConfig.keep_template_scalar_strings`` says (JSON strings
    decoded by ``deserialize_json_values`` by default, which also turns a text such as "1.10" into 1.1; only JSON
    objects and arrays decoded when ``keep_scalar_strings``), through the secure sandbox, with no length limit. None
    when the row does not render here (a column missing or a value the sandbox refuses); the request then goes out as
    before and DataDesigner reports the row its own way."""
    referenced = extract_keywords_from_jinja2_template(template)
    columns = {name: record[name] for name in referenced if name in record}
    context = prepare_template_context(columns) if keep_scalar_strings else deserialize_json_values(columns)
    environment = UserTemplateSandboxEnvironment(allowed_references=list(context), max_rendered_len=sys.maxsize)
    try:
        return len(environment.render_template(template, context))
    except Exception:  # any render failure is DataDesigner's to report, not a size
        return None
