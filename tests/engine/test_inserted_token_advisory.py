# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The added-value advisories (``no_detected_value_added``, ``undetected_value_kept``) skip text inside a token
Replace wrote: a detected "Court" (label ``court_name``) is not added back by ``[REDACTED_COURT_NAME]``, a Hash token
or a Substitute placeholder. A detected value that really reaches the output is still flagged."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from anonymizer.config.replace_strategies import Hash, Redact, ReplaceMethod
from anonymizer.engine.replace.inserted_labels import label_rule
from anonymizer.engine.value_matching import format_cause
from tests.engine import test_replace_session
from tests.engine.test_replace_session import _protect


@pytest.fixture(autouse=True)
def _court(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(test_replace_session.LABELS, "Court", "court_name")


def _advisories(result: Any, row: int) -> dict[str, tuple[str, str]]:
    return {a.check: (a.status, a.cause) for a in result.outcome(row).advisories}


@pytest.mark.parametrize(
    ("strategy", "replaced"),
    [
        pytest.param(Redact(), "The [REDACTED_COURT_NAME] ruled.", id="redact"),
        pytest.param(Hash(key="k" * 32), "The <HASH_COURT_NAME_38e54b3d7b25> ruled.", id="hash"),
    ],
)
def test_a_value_inside_the_inserted_token_is_not_added(tmp_path: Path, strategy: ReplaceMethod, replaced: str) -> None:
    kept: list[Any] = []
    output = _protect(tmp_path, ["The Court ruled."], {}, strategy=strategy, kept=kept)

    assert output["text_replaced"].tolist() == [replaced]
    advisories = _advisories(kept[0], 0)
    assert advisories["no_detected_value_added"] == ("passed", "")
    assert advisories["undetected_value_kept"] == ("passed", "")


def test_a_value_inside_a_placed_placeholder_is_not_added(tmp_path: Path) -> None:
    kept: list[Any] = []
    output = _protect(tmp_path, ["Court met Dave."], {"Court": "Dave", "Dave": "Zed"}, kept=kept)

    assert output["text_replaced"].tolist() == ["[SUBSTITUTE_COURT_NAME_1] met Zed."]
    advisories = _advisories(kept[0], 0)
    assert advisories["no_detected_value_added"] == ("passed", "")
    assert advisories["placeholder_in_text"] == ("failed", "placeholders:1")


def test_a_value_the_output_really_holds_is_still_flagged(tmp_path: Path) -> None:
    """Control: a substitute the model chose is not a token, so a detected value inside it counts; an undetected
    occurrence beside a Redact tag is still kept."""
    kept: list[Any] = []
    output = _protect(tmp_path, ["Court met Bob."], {"Court": "Dave", "Bob": "Court Hall"}, kept=kept)
    assert output["text_replaced"].tolist() == ["Dave met Court Hall."]
    assert _advisories(kept[0], 0)["no_detected_value_added"] == ("failed", "e0:N1,D1,O1")

    kept = []
    output = _protect(tmp_path, ["The Court and the court."], {}, strategy=Redact(), kept=kept)
    assert output["text_replaced"].tolist() == ["The [REDACTED_COURT_NAME] and the court."]
    assert _advisories(kept[0], 0)["undetected_value_kept"] == ("failed", "e0:N2,D1,O1")


def _agrees(result: Any, row: int, check: str) -> str:
    """The advisory's cause, checked against ``result.leftovers(row)``: the audit counts what the check counted."""
    cause = _advisories(result, row)[check][1]
    leftovers = result.leftovers(row)
    over = [x for x in leftovers if (x.over_bound if check == "no_detected_value_added" else x.undetected_kept)]
    assert format_cause(over) == cause
    return cause


def test_a_label_spelled_in_a_model_written_substitute_still_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a placeholder is a token: "city" inside the model's "the city of Lyon" is the detected value."""
    monkeypatch.setitem(test_replace_session.LABELS, "city", "location")
    kept: list[Any] = []
    output = _protect(tmp_path, ["Paris is a city."], {"Paris": "the city of Lyon", "city": "town"}, kept=kept)

    assert output["text_replaced"].tolist() == ["the city of Lyon is a town."]
    assert _advisories(kept[0], 0)["no_detected_value_added"][0] == "failed"
    assert _agrees(kept[0], 0, "no_detected_value_added") == "e1:N1,D1,O1"


def test_a_redact_template_without_the_label_field_skips_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A literal template is not a label spelling, even when it equals the label."""
    monkeypatch.setitem(test_replace_session.LABELS, "Alice", "alice")
    kept: list[Any] = []
    output = _protect(tmp_path, ["Alice ran."], {}, strategy=Redact(format_template="alice"), kept=kept)

    assert output["text_replaced"].tolist() == ["alice ran."]
    assert _advisories(kept[0], 0)["no_detected_value_added"][0] == "failed"
    assert _agrees(kept[0], 0, "no_detected_value_added") == "e0:N1,D1,O1"


def test_a_label_that_spells_the_value_is_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """By design: a configured label that spells the value ("alice" for "Alice") renders as a label, not the value."""
    monkeypatch.setitem(test_replace_session.LABELS, "Alice", "alice")
    kept: list[Any] = []
    output = _protect(tmp_path, ["Alice ran."], {}, strategy=Redact(), kept=kept)

    assert output["text_replaced"].tolist() == ["[REDACTED_ALICE] ran."]
    assert _advisories(kept[0], 0)["no_detected_value_added"] == ("passed", "")
    assert _agrees(kept[0], 0, "no_detected_value_added") == ""


def test_only_the_rendered_label_field_is_skipped(tmp_path: Path) -> None:
    """The skip covers the text the ``{label}`` field renders, not a literal of the template that spells the label:
    "court_name" after the field still holds the detected "Court"."""
    kept: list[Any] = []
    output = _protect(
        tmp_path, ["The Court ruled."], {}, strategy=Redact(format_template="{label}-court_name"), kept=kept
    )

    assert output["text_replaced"].tolist() == ["The COURT_NAME-court_name ruled."]
    assert _advisories(kept[0], 0)["no_detected_value_added"][0] == "failed"
    assert _agrees(kept[0], 0, "no_detected_value_added") == "e0:N1,D1,O1"
    (leftover,) = kept[0].leftovers(0)
    assert [(span.start, span.end) for span in leftover.output_spans] == [(15, 20)]


@pytest.mark.parametrize(
    ("strategy", "replaced"),
    [
        pytest.param(Redact(format_template="[{label:.5}]"), "The [COURT] ruled.", id="precision"),
        pytest.param(Redact(format_template="[{label:>12}]"), "The [  COURT_NAME] ruled.", id="padding"),
        pytest.param(Redact(format_template="[{label!r}]"), "The ['COURT_NAME'] ruled.", id="repr"),
        pytest.param(
            Hash(key="k" * 32, format_template="<H_{label:.5}_{digest}>"),
            "The <H_COURT_38e54b3d7b25> ruled.",
            id="hash-precision",
        ),
        pytest.param(
            Hash(key="k" * 32, format_template="{label:>256}_{digest}"),
            f"The {'COURT_NAME':>256}_38e54b3d7b25 ruled.",
            id="long-hash-label",
        ),
    ],
)
def test_a_formatted_label_field_is_skipped(tmp_path: Path, strategy: ReplaceMethod, replaced: str) -> None:
    """A conversion or format spec changes what the field renders; the rendered text is still the label."""
    kept: list[Any] = []
    output = _protect(tmp_path, ["The Court ruled."], {}, strategy=strategy, kept=kept)

    assert output["text_replaced"].tolist() == [replaced]
    advisories = _advisories(kept[0], 0)
    assert advisories["no_detected_value_added"] == ("passed", "")
    assert advisories["undetected_value_kept"] == ("passed", "")
    (leftover,) = kept[0].leftovers(0)
    assert not leftover.output_spans


def test_a_digit_label_is_found_in_its_field_not_in_the_digest() -> None:
    """A Hash digest of hex digits can spell a digit label; only the ``{label}`` field between the digests is skipped."""
    strategy = Hash(key="k" * 32, format_template="{digest}{label}{digest}")
    rule = label_rule(strategy)
    assert rule is not None
    patches = [strategy.replace(f"v{i}", "1") for i in range(50)]
    assert any("1" in patch[:12] for patch in patches)
    for patch in patches:
        assert rule("1", patch) == [(12, 13)]


def test_a_patch_that_is_not_the_templates_rendering_skips_nothing() -> None:
    rule = label_rule(Redact(format_template="[{label}]"))
    assert rule is not None
    assert rule("court_name", "[COURT_NAME]") == [(1, 11)]
    assert rule("court_name", "<COURT_NAME>") == []
    assert rule("court_name", "[COURT_NAME] x") == []


@pytest.mark.parametrize(
    ("value", "label", "strategy", "replaced"),
    [
        pytest.param(
            "Court",
            "court_name",
            Hash(key="k" * 32, format_template="{digest:.0}[{label}]"),
            "The [COURT_NAME] ruled.",
            id="empty-digest",
        ),
    ],
)
def test_a_label_field_is_skipped_whatever_the_template_renders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str, label: str, strategy: ReplaceMethod, replaced: str
) -> None:
    """The template is rendered with the placed label and digest, so an empty digest field still places the
    ``{label}`` field."""
    monkeypatch.setitem(test_replace_session.LABELS, value, label)
    kept: list[Any] = []
    output = _protect(tmp_path, [f"The {value} ruled."], {}, strategy=strategy, kept=kept)

    assert output["text_replaced"].tolist() == [replaced]
    assert _advisories(kept[0], 0)["no_detected_value_added"] == ("passed", "")
    assert _advisories(kept[0], 0)["undetected_value_kept"] == ("passed", "")
    assert _agrees(kept[0], 0, "no_detected_value_added") == ""


@pytest.mark.parametrize(
    "template", ["[{label:>{label}}]", "{label:>{digest}}dead{digest:.3}", "{digest!r:>{digest}}{label}"]
)
def test_a_nested_spec_skips_nothing(template: str) -> None:
    """A nested spec takes a width or precision from a value, so the template is never rendered for a candidate.
    The config refuses such a template; an unvalidated copy is built here to reach the guard."""
    strategy = (
        Hash.model_construct(key=SecretStr("k" * 32), format_template=template)
        if "digest" in template
        else Redact.model_construct(format_template=template)
    )
    assert label_rule(strategy) is None


@pytest.mark.skipif(sys.platform != "linux", reason="address-space cap requires Linux RLIMIT_AS")
@pytest.mark.parametrize(
    ("template", "patch"),
    [
        pytest.param("<{digest:.0}{label:>{digest}}>", "<123456789012COURT_NAME>", id="width-from-digest"),
        pytest.param("{label:>{digest}}dead{digest:.3}", "COURT_NAMEdead123", id="width-and-prefix"),
        pytest.param(
            "0012{digest:>{label}}-_{label:>{label}}-{digest:>{digest}}", "0012123456789012-_COURT_NAME-1", id="mixed"
        ),
    ],
)
def test_a_template_with_a_width_from_a_value_stays_bounded(template: str, patch: str) -> None:
    """Rendering a width taken from a candidate digest once allocated hundreds of gigabytes. Under a 1 GiB
    address-space cap and a timeout, the rule is absent (nothing is skipped) and the call returns at once. The config
    refuses such a template; an unvalidated copy is built here to reach the guard."""
    code = textwrap.dedent(
        f"""
        import resource
        from anonymizer.config.replace_strategies import Hash
        from anonymizer.engine.replace.inserted_labels import label_rule
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
        rule = label_rule(Hash.model_construct(digest_length=12, format_template={template!r}))
        print(None if rule is None else rule("court_name", {patch!r}))
        """
    )
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=10, env=env, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() in {"None", "[]"}


@pytest.mark.skipif(sys.platform != "linux", reason="address-space cap requires Linux RLIMIT_AS")
@pytest.mark.parametrize("template", ["{label:>256}_{digest}", "{label:>100000}_{digest}", "{label:0>100000}{digest}"])
def test_a_long_token_keeps_its_label_and_stays_bounded(template: str) -> None:
    """A literal width can make a token of any length; its candidates are the distinct hex runs, so the label is
    still placed, under a 1 GiB address-space cap and a timeout."""
    code = textwrap.dedent(
        f"""
        import resource
        from anonymizer.config.replace_strategies import Hash
        from anonymizer.engine.replace.inserted_labels import label_rule
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
        strategy = Hash(key="k" * 32, format_template={template!r})
        patch = strategy.replace("Court", "court_name")
        rule = label_rule(strategy)
        assert rule is not None
        start = patch.index("COURT_NAME") + len("COURT_NAME")
        print(rule("court_name", patch) == [(0, start)])
        """
    )
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=10, env=env, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "True"
