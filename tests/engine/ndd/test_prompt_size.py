# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``rendered_prompt_chars`` counts what DataDesigner renders, and DataDesigner's prompt limit is where it says."""

from __future__ import annotations

import json
from collections.abc import Mapping

import pytest
from data_designer.engine.column_generators.utils.prompt_renderer import PromptType, RecordBasedPromptRenderer
from data_designer.engine.models.recipes.response_recipes import TextResponseRecipe
from data_designer.engine.processing.ginja.environment import UserTemplateSandboxEnvironment
from data_designer.engine.processing.ginja.exceptions import UserTemplateError
from data_designer.engine.processing.utils import TemplateContextPreparer

from anonymizer.engine.constants import (
    COL_ENTITY_EXAMPLES,
    COL_REPLACEMENT_RETRY_CONTEXT,
    COL_SLOTS_FOR_REPLACE,
    COL_TAGGED_TEXT,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.ndd.prompt_size import PROMPT_CHAR_LIMIT, rendered_prompt_chars
from anonymizer.engine.replace.llm_replace_workflow import _SLOT_HEADING, _SLOT_LINE, _get_replacement_mapping_prompt

_RECORD = {
    RECORD_ID_COLUMN: "r1",
    COL_TEXT: "Alice met Bob.",
    COL_TAGGED_TEXT: "<<SENSITIVE:first_name>>Alice<</SENSITIVE:first_name>> met Bob.",
    COL_SLOTS_FOR_REPLACE: [{"id": "c1", "value": "Bob", "labels_str": "first_name"}],
    COL_ENTITY_EXAMPLES: "first_name (e.g. Maya, Noah)",
    # A JSON string: DataDesigner decodes it before rendering, so it renders as a Python mapping, not as written.
    COL_REPLACEMENT_RETRY_CONTEXT: json.dumps(
        {"replacements": [{"original": "Alice", "labels": ["first_name"], "synthetic": "Maya"}]}
    ),
}


def _datadesigner_render(template: str, record: Mapping[str, object], *, keep_scalar_strings: bool = False) -> str:
    """The user prompt as DataDesigner's LLM column renders it, before its response recipe is appended."""
    renderer = RecordBasedPromptRenderer(response_recipe=TextResponseRecipe())
    prepared = TemplateContextPreparer(keep_scalar_strings=keep_scalar_strings).prepare(dict(record))
    renderer.prepare_jinja2_multi_template_renderer(PromptType.USER_PROMPT.value, template, list(prepared))
    return renderer.render_multi_template(PromptType.USER_PROMPT.value, prepared)


@pytest.mark.parametrize("retry", [False, True], ids=["first", "retry"])
def test_the_count_matches_datadesigners_rendered_map_prompt(retry: bool) -> None:
    template = _get_replacement_mapping_prompt(
        entities_column=COL_SLOTS_FOR_REPLACE,
        instructions="Prefer {{ short }} names.",
        retry=retry,
        entity_heading=_SLOT_HEADING,
        entity_line=_SLOT_LINE,
    )
    rendered = _datadesigner_render(template, _RECORD)

    assert rendered_prompt_chars(template, _RECORD) == len(rendered)
    assert ("{'replacements': [{'original': 'Alice'" in rendered) is retry


def test_a_row_that_does_not_render_has_no_count() -> None:
    assert rendered_prompt_chars("Context: {{ tagged_text }}", {COL_TEXT: "no tagged text"}) is None


def test_datadesigner_renders_a_prompt_at_its_limit_and_refuses_one_character_more() -> None:
    template = "Context: {{ tagged_text }}"
    at_limit = {COL_TAGGED_TEXT: "x" * (PROMPT_CHAR_LIMIT - len("Context: "))}
    over = {COL_TAGGED_TEXT: at_limit[COL_TAGGED_TEXT] + "x"}
    environment = UserTemplateSandboxEnvironment(allowed_references=[COL_TAGGED_TEXT])

    assert PROMPT_CHAR_LIMIT == 512_000
    assert rendered_prompt_chars(template, at_limit) == PROMPT_CHAR_LIMIT
    assert len(environment.render_template(template, at_limit)) == PROMPT_CHAR_LIMIT
    assert rendered_prompt_chars(template, over) == PROMPT_CHAR_LIMIT + 1
    with pytest.raises(UserTemplateError, match="too large"):
        environment.render_template(template, over)


@pytest.mark.parametrize("keep_scalar_strings", [False, True], ids=["coerced", "kept"])
def test_the_count_follows_keep_template_scalar_strings(keep_scalar_strings: bool) -> None:
    # "1.10" renders as 1.1 when DataDesigner coerces scalar strings, and as written when it keeps them.
    template = "Context: {{ tagged_text }}"
    record = {COL_TAGGED_TEXT: "1.10"}
    rendered = _datadesigner_render(template, record, keep_scalar_strings=keep_scalar_strings)

    assert rendered == ("Context: 1.10" if keep_scalar_strings else "Context: 1.1")
    assert rendered_prompt_chars(template, record, keep_scalar_strings=keep_scalar_strings) == len(rendered)
