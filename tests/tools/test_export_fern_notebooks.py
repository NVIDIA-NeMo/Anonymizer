# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise notebook export and read-only validation outside a Git checkout."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "tools/docs/export_fern_notebooks.py"
PNG_BASE64 = "".join(
    (
        "iVBORw0KGgoA",
        "AAANSUhEUgAA",
        "AAEAAAABCAQA",
        "AAC1HAwCAAAA",
        "C0lEQVR42mP8",
        "/x8AAwMCAO+a",
        "H1sAAAAASUVO",
        "RK5CYII=",
    )
)


@pytest.fixture
def fixture_exporter(tmp_path: Path) -> Path:
    """Create an isolated exporter tree with a Unicode tutorial and no Git index."""
    pytest.importorskip("markdownify")
    pytest.importorskip("nbconvert")
    script = tmp_path / "tools/docs/export_fern_notebooks.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(SCRIPT, script)
    tutorials = tmp_path / "docs/tutorials"
    tutorials.mkdir(parents=True)
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "markdown",
                "id": "title",
                "metadata": {},
                "source": [
                    "# Tutorial\n",
                    "Unicode: café 🚀\n",
                    "Use {x} and <entity, label> in prose.\n",
                    "[Guide](../user-guide/configuration.md#privacy)\n",
                    "[Other tutorial](other.ipynb)\n",
                    "[Legacy setup](https://example.com/legacy/tutorials/#requirements)\n",
                    "> Dataset citations:\n>\n> - Example citation",
                ],
            },
            {
                "cell_type": "code",
                "id": "code",
                "metadata": {},
                "execution_count": 1,
                "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": "private saved output"},
                    {
                        "output_type": "display_data",
                        "data": {"text/html": "<table><tr><th>Value</th></tr><tr><td>42</td></tr></table>"},
                        "metadata": {},
                    },
                    {"output_type": "display_data", "data": {"image/png": PNG_BASE64}, "metadata": {}},
                ],
                "source": ["print('café ``` {x} <entity, label>')"],
            },
        ],
    }
    (tutorials / "example.ipynb").write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf-8")
    return script


def _run_exporter(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    return subprocess.run(
        [
            sys.executable,
            str(script),
            "--notebook-dir",
            "docs/tutorials",
            "--notebook-url-prefix",
            "https://example.com/checkout/docs/tutorials",
            "--link-alias",
            "https://example.com/legacy/tutorials/=/tutorials/overview",
            *args,
        ],
        cwd=script.parents[2],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_export_uses_utf8_and_check_accepts_current_companion(fixture_exporter: Path) -> None:
    result = _run_exporter(fixture_exporter)

    assert result.returncode == 0, result.stderr
    companion = fixture_exporter.parents[2] / "docs/tutorials/example.mdx"
    content = companion.read_bytes()
    assert "Unicode: café 🚀".encode() in content
    assert b"Use &#123;x&#125; and &lt;entity, label> in prose." in content
    assert "````python\nprint('café ``` {x} <entity, label>')\n````".encode() in content
    assert b"private saved output" not in content
    assert b"[Guide](/user-guide/configuration#privacy)" in content
    assert b"[Other tutorial](/tutorials/other)" in content
    assert b"[Legacy setup](/tutorials/overview#requirements)" in content
    assert b"> - Example citation" in content
    modified = companion.stat().st_mtime_ns

    result = _run_exporter(fixture_exporter, "--check")

    assert result.returncode == 0, result.stderr
    assert companion.read_bytes() == content
    assert companion.stat().st_mtime_ns == modified


@pytest.mark.parametrize("state", ["missing", "stale"])
def test_check_rejects_invalid_companion_without_writing(fixture_exporter: Path, state: str) -> None:
    companion = fixture_exporter.parents[2] / "docs/tutorials/example.mdx"
    if state == "stale":
        companion.write_text("stale café\n", encoding="utf-8")

    result = _run_exporter(fixture_exporter, "--check")

    assert result.returncode == 1
    assert "docs/tutorials/example.mdx" in result.stderr
    assert "mise run docs:fern:notebooks" in result.stderr
    if state == "missing":
        assert not companion.exists()
    else:
        assert companion.read_text(encoding="utf-8") == "stale café\n"


def test_check_reports_all_invalid_companions(fixture_exporter: Path) -> None:
    tutorials = fixture_exporter.parents[2] / "docs/tutorials"
    shutil.copyfile(tutorials / "example.ipynb", tutorials / "second.ipynb")

    result = _run_exporter(fixture_exporter, "--check")

    assert result.returncode == 1
    assert "docs/tutorials/example.mdx" in result.stderr
    assert "docs/tutorials/second.mdx" in result.stderr
    assert not list(tutorials.glob("*.mdx"))


def test_export_includes_saved_outputs_on_request(fixture_exporter: Path) -> None:
    result = _run_exporter(fixture_exporter, "--include-outputs")
    assert result.returncode == 0, result.stderr

    content = (fixture_exporter.parents[2] / "docs/tutorials/example.mdx").read_text(encoding="utf-8")
    assert "private saved output" in content
    assert "| Value |" in content
    assert "| 42 |" in content


def test_check_detects_missing_and_obsolete_images(fixture_exporter: Path) -> None:
    root = fixture_exporter.parents[2]
    result = _run_exporter(fixture_exporter, "--include-outputs")
    assert result.returncode == 0, result.stderr

    (image,) = (root / "docs/fern/assets/notebooks/example").glob("*.png")
    companion = root / "docs/tutorials/example.mdx"
    assert f"](/assets/notebooks/example/{image.name})" in companion.read_text(encoding="utf-8")
    expected_image = base64.b64decode(PNG_BASE64)
    assert image.read_bytes() == expected_image

    image.unlink()
    result = _run_exporter(fixture_exporter, "--include-outputs", "--check")
    assert result.returncode == 1
    assert "Missing or stale Fern notebook companions or assets" in result.stderr
    assert image.name in result.stderr
    assert not image.exists()
    image.write_bytes(expected_image)

    notebook = companion.with_suffix(".ipynb")
    data = json.loads(notebook.read_text(encoding="utf-8"))
    data["cells"][1]["outputs"].pop()
    notebook.write_text(json.dumps(data), encoding="utf-8")
    result = _run_exporter(fixture_exporter, "--include-outputs")
    assert result.returncode == 0, result.stderr
    assert f"](/assets/notebooks/example/{image.name})" not in companion.read_text(encoding="utf-8")

    result = _run_exporter(fixture_exporter, "--include-outputs", "--check")
    assert result.returncode == 1
    assert "Obsolete Fern notebook assets" in result.stderr
    assert image.name in result.stderr
    assert image.read_bytes() == expected_image


@pytest.mark.parametrize("assets_dir", ["docs/fern", "docs/fern/../outside"])
def test_export_requires_assets_directory_under_fern_root(fixture_exporter: Path, assets_dir: str) -> None:
    result = _run_exporter(fixture_exporter, "--include-outputs", "--assets-dir", assets_dir)

    # argparse rejects invalid asset directories before writing the page.
    assert result.returncode == 2
    assert "--assets-dir must be a subdirectory of docs/fern" in result.stderr
    assert not (fixture_exporter.parents[2] / "docs/tutorials/example.mdx").exists()


def test_export_uses_unique_url_safe_image_names_in_custom_directory(fixture_exporter: Path) -> None:
    root = fixture_exporter.parents[2]
    notebook = root / "docs/tutorials/example.ipynb"
    data = json.loads(notebook.read_text(encoding="utf-8"))
    # Exercise duplicate basenames in different directories and a filename with a space.
    image_names = ("train/plot.png", "test/plot.png", "my plot.png")
    data["cells"][1]["outputs"] = [
        {"output_type": "display_data", "data": {"image/png": PNG_BASE64}, "metadata": {"filename": name}}
        for name in image_names
    ]
    notebook.write_text(json.dumps(data), encoding="utf-8")

    # The exporter derives the link prefix from the custom directory.
    args = ("--include-outputs", "--assets-dir", "docs/fern/assets/custom images")
    result = _run_exporter(fixture_exporter, *args)
    assert result.returncode == 0, result.stderr

    # Each image link must use a unique, URL-safe name and match a file on disk.
    content = notebook.with_suffix(".mdx").read_text(encoding="utf-8")
    linked_names = re.findall(r"!\[png\]\(/assets/custom%20images/example/([A-Za-z0-9_-]+\.png)\)", content)
    assert len(linked_names) == len(set(linked_names)) == len(image_names)
    image_dir = root / "docs/fern/assets/custom images/example"
    assert {path.name for path in image_dir.iterdir()} == set(linked_names)
    for name in linked_names:
        assert (image_dir / name).read_bytes() == base64.b64decode(PNG_BASE64)

    # A second render in check mode must produce identical links and assets.
    result = _run_exporter(fixture_exporter, *args, "--check")
    assert result.returncode == 0, result.stderr
