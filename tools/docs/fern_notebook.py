# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render saved Jupyter notebooks as Fern MDX without executing them."""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

import nbformat
from nbconvert import MarkdownExporter

HEADER = """---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""


CODE_FENCE_TEMPLATE = """{% extends 'markdown/index.md.j2' %}
{% block input %}
{{ cell.metadata.fern_fence }}{{ cell.metadata.fern_language }}
{{ cell.source }}
{{ cell.metadata.fern_fence }}
{% endblock input %}
"""


def make_mdx_safe(text: str) -> str:
    """Escape prose expressions while leaving code fences intact."""
    lines = []
    fence = ""
    for line in text.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            token = marker[1]
            if not fence:
                fence = token
            elif token.startswith(fence) and not line[marker.end() :].strip():
                fence = ""
            lines.append(line)
            continue
        if not fence:
            line = re.sub(r":(?:meth|class|func|attr|mod):(?=`)", "", line)
            parts = re.split(r"(`+[^`]*`+)", line)
            for index, part in enumerate(parts):
                if part.startswith("`"):
                    part = html.unescape(part)
                    if line.lstrip().startswith("|"):
                        part = part.replace("|", r"\|")
                else:
                    part = part.replace(r"\_", "&#95;").replace("{", "&#123;").replace("}", "&#125;")
                    part = re.sub(r"<(https?://[^>]+)>", r"[\1](\1)", part)
                    part = part.replace("<", "&lt;")
                parts[index] = part
            line = "".join(parts)
        lines.append(line)
    return "\n".join(lines)


def render_notebook(
    path: Path,
    *,
    rewrite_prose: Callable[[str], str],
    intro: str = "",
    asset_prefix: str = "",
    prepare_outputs: Callable[[nbformat.NotebookNode], None] | None = None,
) -> tuple[str, dict[str, bytes]]:
    """Render a notebook and return the page and its extracted assets."""
    notebook = nbformat.read(path, as_version=4)
    title = path.stem
    if notebook.cells and notebook.cells[0].cell_type == "markdown":
        source = re.sub(r"<!--.*?-->", "", notebook.cells[0].source, flags=re.DOTALL).lstrip()
        if source.startswith("# "):
            heading, _, body = source.partition("\n")
            title = heading[2:].strip()
            notebook.cells[0].source = body

    language = notebook.metadata.get("language_info", {}).get("name", "python")
    for cell in notebook.cells:
        cell.source = cell.source.strip()
        if cell.cell_type == "code":
            runs = re.findall(r"`+", cell.source)
            fence_length = max(3, max(map(len, runs), default=0) + 1)
            cell.metadata.fern_fence = "`" * fence_length
            cell.metadata.fern_language = cell.metadata.get("magics_language", language)
        elif cell.cell_type == "markdown":
            source = re.sub(r"<!--.*?-->", "", cell.source, flags=re.DOTALL)
            cell.source = rewrite_prose(source)
    if prepare_outputs is not None:
        prepare_outputs(notebook)

    exporter = MarkdownExporter(exclude_output=prepare_outputs is None, raw_template=CODE_FENCE_TEMPLATE)
    text, resources = exporter.from_notebook_node(notebook)
    files: dict[str, bytes] = resources.get("outputs", {}) if prepare_outputs is not None else {}
    for name in files:
        text = text.replace(f"]({name})", f"]({asset_prefix}/{path.stem}/{name})")

    content = HEADER + f"title: {json.dumps(title)}\n---\n\n"
    content += "{/* Generated from the notebook by mise run docs:fern:notebooks. */}\n\n"
    if intro:
        content += intro + "\n\n"
    return content + make_mdx_safe(text.strip()) + "\n", files


def export_notebooks(
    directory: Path,
    *,
    rewrite_prose: Callable[[str], str],
    make_intro: Callable[[Path], str],
    assets: Path | None = None,
    prepare_outputs: Callable[[nbformat.NotebookNode], None] | None = None,
) -> int:
    """Write Fern companions or compare the generated content without writing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if generated pages or assets are missing or stale.")
    args = parser.parse_args()
    notebooks = sorted(directory.glob("*.ipynb"))
    if not notebooks:
        print(f"No notebooks found in {directory}.", file=sys.stderr)
        return 1

    stale = []
    for notebook in notebooks:
        content, images = render_notebook(
            notebook,
            rewrite_prose=rewrite_prose,
            intro=make_intro(notebook),
            asset_prefix="/assets/notebooks",
            prepare_outputs=prepare_outputs,
        )
        files = {notebook.with_suffix(".mdx"): content.encode("utf-8")}
        if assets is not None:
            files.update({assets / notebook.stem / Path(name).name: data for name, data in images.items()})
        for path, data in files.items():
            if path.is_file() and path.read_bytes() == data:
                continue
            if args.check:
                stale.append(path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    if stale:
        print("Missing or stale Fern notebook companions or assets:", file=sys.stderr)
        for path in stale:
            print(f"  {path}", file=sys.stderr)
        print("Regenerate with mise run docs:fern:notebooks.", file=sys.stderr)
    return int(bool(stale))
