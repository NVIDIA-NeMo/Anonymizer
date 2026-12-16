#!/usr/bin/env -S uv run --script
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "beautifulsoup4==4.14.3",
#     "markdownify==1.2.3",
#     "nbconvert==7.17.2",
#     "nbformat==5.10.4",
# ]
# ///

"""Render saved Jupyter notebooks as Fern MDX without executing them."""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from posixpath import join, normpath
from urllib.parse import urlsplit, urlunsplit

import nbformat
from bs4 import BeautifulSoup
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
        # Keep fenced notebook code verbatim, including braces and angle brackets.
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
            # Drop legacy Sphinx role markers while keeping the inline code they introduce.
            line = re.sub(r":(?:meth|class|func|attr|mod):(?=`)", "", line)
            parts = re.split(r"(`+[^`]*`+)", line)
            for index, part in enumerate(parts):
                if part.startswith("`"):
                    # Entities display literally in inline code. A pipe still needs an escape in a table.
                    part = html.unescape(part)
                    if line.lstrip().startswith("|"):
                        part = part.replace("|", r"\|")
                else:
                    # Saved outputs can contain dictionary literals and <entity, label>
                    # annotations. Escape them so MDX doesn't read them as JavaScript or JSX.
                    part = part.replace(r"\_", "&#95;").replace("{", "&#123;").replace("}", "&#125;")
                    # Preserve Markdown autolinks before escaping other angle brackets.
                    part = re.sub(r"<(https?://[^>]+)>", r"[\1](\1)", part)
                    part = part.replace("<", "&lt;")
                parts[index] = part
            line = "".join(parts)
        lines.append(line)
    return "\n".join(lines)


def rewrite_link(match: re.Match[str], notebook: Path, aliases: Mapping[str, str]) -> str:
    """Map notebook source links and MkDocs directory links to Fern routes."""
    target = urlsplit(match[1])
    path = target.path
    if alias := aliases.get(urlunsplit((target.scheme, target.netloc, path, "", ""))):
        path = alias
    elif target.scheme or target.netloc or not path or path.startswith("/"):
        return match[0]
    elif path.endswith(".ipynb"):
        path = f"/tutorials/{Path(path).stem}"
    elif path.endswith((".md", ".mdx")):
        path = normpath(join("/", notebook.parent.name, path.removesuffix(".mdx").removesuffix(".md")))
    elif path.endswith("/"):
        legacy_directory = f"/{notebook.parent.name}"
        path = normpath(join(legacy_directory, notebook.stem, path))
        parent, _, stem = path.rpartition("/")
        if parent == legacy_directory and notebook.with_name(f"{stem}.ipynb").is_file():
            path = f"/tutorials/{stem}"
    else:
        return match[0]
    return f"]({urlunsplit(('', '', path, target.query, target.fragment))})"


def prepare_outputs(notebook: nbformat.NotebookNode) -> None:
    """Convert saved HTML outputs to static Markdown."""
    # This dependency is resolved by the uv script environment.
    markdownify = import_module("markdownify").markdownify
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "text/html" in data:
                soup = BeautifulSoup(data.pop("text/html"), "html.parser")
                for tag in soup.select("style, script"):
                    tag.decompose()
                data["text/markdown"] = markdownify(str(soup), heading_style="ATX")


def render_notebook(
    path: Path,
    *,
    aliases: Mapping[str, str],
    intro: str,
    include_outputs: bool,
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
            cell.source = re.sub(r"\]\(([^)]+)\)", lambda match: rewrite_link(match, path, aliases), source)
    if include_outputs:
        prepare_outputs(notebook)

    exporter = MarkdownExporter(exclude_output=not include_outputs, raw_template=CODE_FENCE_TEMPLATE)
    text, resources = exporter.from_notebook_node(notebook)
    files: dict[str, bytes] = resources.get("outputs", {}) if include_outputs else {}
    for name in files:
        text = text.replace(f"]({name})", f"](/assets/notebooks/{path.stem}/{name})")

    content = HEADER + f"title: {json.dumps(title)}\n---\n\n"
    content += "{/* Generated from the notebook by mise run docs:fern:notebooks. */}\n\n"
    if intro:
        content += intro + "\n\n"
    return content + make_mdx_safe(text.strip()) + "\n", files


def link_alias(value: str) -> tuple[str, str]:
    """Parse an exact source URL and its Fern route."""
    source, separator, route = value.partition("=")
    if not separator or not source or not route.startswith("/"):
        raise argparse.ArgumentTypeError("Expected SOURCE=/fern/route.")
    return source, route


def main() -> int:
    """Write Fern companions or compare generated files without writing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook-dir", required=True, type=Path, help="Directory containing the .ipynb files.")
    parser.add_argument("--notebook-url-prefix", required=True, help="URL of the directory hosting runnable notebooks.")
    parser.add_argument("--intro", default="", help="Markdown to append after the runnable notebook link.")
    parser.add_argument("--link-alias", action="append", type=link_alias, default=[], metavar="SOURCE=/fern/route")
    parser.add_argument("--include-outputs", action="store_true", help="Render saved cell outputs without executing.")
    parser.add_argument("--assets-dir", type=Path, default=Path("docs/fern/assets/notebooks"))
    parser.add_argument("--check", action="store_true", help="Fail if generated pages or assets are missing or stale.")
    args = parser.parse_args()
    directory = args.notebook_dir.resolve()
    aliases = dict(args.link_alias)
    notebooks = sorted(directory.glob("*.ipynb"))
    if not notebooks:
        print(f"No notebooks found in {directory}.", file=sys.stderr)
        return 1

    stale = []
    for notebook in notebooks:
        notebook_url = f"{args.notebook_url_prefix.rstrip('/')}/{notebook.name}"
        intro = f"[Open the runnable notebook on GitHub]({notebook_url})."
        if args.intro:
            intro += f" {args.intro}"
        content, images = render_notebook(notebook, aliases=aliases, intro=intro, include_outputs=args.include_outputs)
        files = {notebook.with_suffix(".mdx"): content.encode("utf-8")}
        files.update({args.assets_dir / notebook.stem / Path(name).name: data for name, data in images.items()})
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


if __name__ == "__main__":
    sys.exit(main())
