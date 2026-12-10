# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export Anonymizer tutorials and their saved outputs to Fern MDX."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat
from bs4 import BeautifulSoup
from fern_notebook import export_notebooks
from markdownify import markdownify

DOCS = Path(__file__).resolve().parents[2] / "docs"


def rewrite_prose(source: str) -> str:
    """Use version-relative Fern routes for tutorial and concept links."""
    source = source.replace("https://nvidia-nemo.github.io/Anonymizer/latest/tutorials/", "/tutorials/overview")
    source = re.sub(r"\]\(\.\./(\d\d_[^/)]+)/\)", r"](/tutorials/\1)", source)
    return re.sub(r"\]\(\.\./\.\./concepts/([^/)]+)/?(#[^)]*)?\)", r"](/concepts/\1\2)", source)


def prepare_outputs(notebook: nbformat.NotebookNode) -> None:
    """Convert saved HTML outputs into static Markdown."""
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "text/html" in data:
                soup = BeautifulSoup(data.pop("text/html"), "html.parser")
                for tag in soup.select("style, script"):
                    tag.decompose()
                data["text/markdown"] = markdownify(str(soup), heading_style="ATX")


def make_intro(path: Path) -> str:
    """Link to the checked-in notebook and the tutorial setup page."""
    source_url = f"https://github.com/NVIDIA-NeMo/Anonymizer/blob/main/docs/notebooks/{path.name}"
    return f"[Open the runnable notebook on GitHub]({source_url}). See the [tutorial setup](/tutorials/overview)."


if __name__ == "__main__":
    sys.exit(
        export_notebooks(
            DOCS / "notebooks",
            rewrite_prose=rewrite_prose,
            make_intro=make_intro,
            assets=DOCS / "fern/assets/notebooks",
            prepare_outputs=prepare_outputs,
        )
    )
