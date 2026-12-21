# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hash, Redact and Annotate refuse a placeholder inside a format spec when the strategy is built. A value placed
inside a format spec is read as format instructions: an invalid spec fails at replacement, and an excessive width can
exhaust memory. Fixed widths and precisions stay valid."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from anonymizer.config.replace_strategies import Annotate, Hash, Redact

KEY = "k" * 32
NESTED = "must not put a placeholder inside a format spec"


def _hash(template: str) -> Hash:
    return Hash(key=KEY, format_template=template)


def _redact(template: str) -> Redact:
    return Redact(format_template=template)


def _annotate(template: str) -> Annotate:
    return Annotate(format_template=template)


REFUSED: list[Any] = [
    *[
        pytest.param(_hash, t, id=f"hash-{t}")
        for t in [
            "<{digest:.0}{label:>{digest}}>",
            "{label:>{digest}}",
            "{label:.{digest}}",
            "{digest:>{label}}",
            "{label:{label}}{digest}",
            "{label:{}}{digest}",
            "{digest!r:>{digest}}",
            "{digest:{digest:{label}}}",
            "{digest:>{digest}x}",
        ]
    ],
    *[
        pytest.param(_redact, t, id=f"redact-{t}")
        for t in [
            "{label:>{label}}",
            "{label:.{label}}",
            "{label:{label}}",
            "{label:{text}}",
            "{label:{}}",
            "[{label!s:>{label}}]",
            "{label:{label:{label}}}",
        ]
    ],
    *[
        pytest.param(_annotate, t, id=f"annotate-{t}")
        for t in [
            "<{text}, {label:>{text}}>",
            "<{text:>{label}}, {label}>",
            "<{text:.{text}}, {label}>",
            "<{text}, {label:{label}}>",
            "<{text}, {label:{}}>",
            "<{text!r:>{text}}, {label}>",
            "<{text}, {label:{text:{label}}}>",
        ]
    ],
]


@pytest.mark.parametrize(("build", "template"), REFUSED)
def test_a_placeholder_inside_a_format_spec_is_refused(build: Callable[[str], Any], template: str) -> None:
    with pytest.raises(ValidationError, match=NESTED) as info:
        build(template)
    assert "fixed width or precision, such as {label:>12}" in str(info.value)


@pytest.mark.parametrize(
    ("build", "template"),
    [
        pytest.param(_hash, "{label[{digest}]}{digest}", id="hash-index"),
        pytest.param(_hash, "{label.{digest}}{digest}", id="hash-attribute"),
        pytest.param(_redact, "{label[{label}]}", id="redact-index"),
        pytest.param(_redact, "{label.{label}}", id="redact-attribute"),
        pytest.param(_annotate, "<{text[{label}]}, {label}>", id="annotate-index"),
        pytest.param(_annotate, "<{text}, {label.{text}}>", id="annotate-attribute"),
    ],
)
def test_a_placeholder_in_a_field_name_fails_closed(build: Callable[[str], Any], template: str) -> None:
    """Python reads these as an index or attribute of the field, not a nested spec; they are still refused."""
    with pytest.raises(ValidationError):
        build(template)


@pytest.mark.parametrize(
    ("build", "template", "rendered"),
    [
        pytest.param(_hash, "<HASH_{label}_{digest}>", "<HASH_NAME_", id="hash-default"),
        pytest.param(_hash, "{{{digest}}}", "{", id="hash-escaped"),
        pytest.param(_hash, "{label:>12}|{digest:.8}", "        NAME|", id="hash-fixed"),
        pytest.param(_hash, "{label!r}{digest!s}", "'NAME'", id="hash-conversions"),
        pytest.param(_hash, "{label:0<6.3}{digest:>14}", "NAM000  ", id="hash-fill-width-precision"),
        pytest.param(_redact, "[REDACTED_{label}]", "[REDACTED_NAME]", id="redact-default"),
        pytest.param(_redact, "{{{label}}}", "{NAME}", id="redact-escaped"),
        pytest.param(_redact, "{label:>12}", "        NAME", id="redact-fixed-width"),
        pytest.param(_redact, "[{label:.2}]", "[NA]", id="redact-fixed-precision"),
        pytest.param(_redact, "{label!r}", "'NAME'", id="redact-conversion"),
        pytest.param(_redact, "****", "****", id="redact-constant"),
        pytest.param(_annotate, "<{text}, {label}>", "<Alice, name>", id="annotate-default"),
        pytest.param(_annotate, "{{{text}}}:{label}", "{Alice}:name", id="annotate-escaped"),
        pytest.param(_annotate, "<{text:>8}, {label:.2}>", "<   Alice, na>", id="annotate-fixed"),
        pytest.param(_annotate, "<{text!s}, {label!r}>", "<Alice, 'name'>", id="annotate-conversions"),
    ],
)
def test_fixed_formatting_is_accepted(build: Callable[[str], Any], template: str, rendered: str) -> None:
    assert build(template).replace(text="Alice", label="name").startswith(rendered)


def test_a_value_read_as_format_instructions_is_refused() -> None:
    """Any value inside a spec was read as format instructions, not only digits. On 761e02b8, under a 1 GiB
    address-space cap, ``Redact(format_template="{label:{text}}").replace(">8", "name")`` returned ``"    NAME"``: the
    entity text ">8" right-aligned the label to width 8. The template is now refused at construction."""
    with pytest.raises(ValidationError, match=NESTED):
        Redact(format_template="{label:{text}}")


@pytest.mark.skipif(sys.platform != "linux", reason="address-space cap requires Linux RLIMIT_AS")
def test_a_width_taken_from_a_numeric_value_is_refused_before_it_can_exhaust_memory() -> None:
    """Before, this template was accepted and ``replace`` padded the label to the width the entity text spelled:
    "99999999999999" asked for about 100 TB. Under a 1 GiB address-space cap and a timeout, the template is now
    refused at construction and nothing is rendered."""
    code = textwrap.dedent(
        """
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
        from pydantic import ValidationError
        from anonymizer.config.replace_strategies import Annotate
        try:
            strategy = Annotate(format_template="<{text}, {label:>{text}}>")
        except ValidationError:
            print("refused")
        else:
            try:
                strategy.replace(text="99999999999999", label="number")
            except MemoryError:
                print("MemoryError")
            else:
                print("rendered")
        """
    )
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30, env=env, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "refused"
