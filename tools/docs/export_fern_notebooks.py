# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render saved Jupyter notebooks as Fern MDX without executing them."""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from posixpath import join, normpath
from urllib.parse import quote, urlsplit, urlunsplit

import nbformat
from bs4 import BeautifulSoup
from markdownify import markdownify
from nbconvert import MarkdownExporter

FERN_ROOT = Path("docs/fern")
DEFAULT_ASSETS_DIR = FERN_ROOT / "assets/notebooks"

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


def escape_mdx_part(part: str, *, in_table: bool) -> str:
    """Preserve inline code and escape literal text for MDX."""
    if part.startswith("`"):
        # Markdown does not decode HTML entities inside inline code.
        part = html.unescape(part)
        return part.replace("|", r"\|") if in_table else part

    # Saved dictionaries and <entity, label> annotations are plain text.
    part = part.replace(r"\_", "&#95;").replace("{", "&#123;").replace("}", "&#125;")
    # Preserve Markdown autolinks before escaping other angle brackets.
    part = re.sub(r"<(https?://[^>]+)>", r"[\1](\1)", part)
    return part.replace("<", "&lt;")


def escape_mdx_line(line: str) -> str:
    """Drop legacy Sphinx role markers and escape prose and inline code."""
    line = re.sub(r":(?:meth|class|func|attr|mod):(?=`)", "", line)
    parts = re.split(r"(`+[^`]*`+)", line)
    in_table = line.lstrip().startswith("|")
    return "".join(escape_mdx_part(part, in_table=in_table) for part in parts)


def make_mdx_safe(text: str) -> str:
    """Escape Markdown for MDX while preserving fenced code verbatim."""
    lines = []
    fence = ""
    for line in text.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker and not fence:
            fence = marker[1]
        elif marker and marker[1].startswith(fence) and not line[marker.end() :].strip():
            fence = ""
        lines.append(line if marker or fence else escape_mdx_line(line))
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


def convert_html_output(output: nbformat.NotebookNode) -> None:
    """Replace a saved HTML output with equivalent Markdown."""
    data = output.get("data", {})
    if "text/html" not in data:
        return
    soup = BeautifulSoup(data.pop("text/html"), "html.parser")
    for tag in soup.select("style, script"):
        tag.decompose()
    data["text/markdown"] = markdownify(str(soup), heading_style="ATX")


def prepare_cell_outputs(cell: nbformat.NotebookNode, cell_index: int) -> None:
    """Convert saved HTML and assign unique, URL-safe output names within a notebook."""
    for output_index, output in enumerate(cell.get("outputs", [])):
        convert_html_output(output)
        if "metadata" in output:
            # nbconvert adds the extension for each extracted MIME type.
            output.metadata["filename"] = f"output_{cell_index}_{output_index}"


def prepare_outputs(notebook: nbformat.NotebookNode) -> None:
    """Prepare saved outputs for static rendering."""
    for cell_index, cell in enumerate(notebook.cells):
        prepare_cell_outputs(cell, cell_index)


def render_notebook(
    path: Path,
    *,
    aliases: Mapping[str, str],
    intro: str,
    include_outputs: bool,
    assets_url_prefix: str,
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

    assets_url = f"{assets_url_prefix.rstrip('/')}/{quote(path.stem, safe='')}"
    # The Markdown template passes extracted filenames through path2url.
    exporter = MarkdownExporter(
        exclude_output=not include_outputs,
        raw_template=CODE_FENCE_TEMPLATE,
        filters={"path2url": lambda name: f"{assets_url}/{name}"},
    )
    text, resources = exporter.from_notebook_node(notebook)
    files: dict[str, bytes] = resources.get("outputs", {}) if include_outputs else {}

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


def update_generated_files(files: Mapping[Path, bytes], *, check: bool) -> list[Path]:
    """Write changed files or return paths that differ from the expected output."""
    stale = []
    for path, data in files.items():
        if path.is_file() and path.read_bytes() == data:
            continue
        if check:
            stale.append(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return stale


def report_files(message: str, paths: list[Path], guidance: str) -> None:
    """List generated files that need attention and how to fix them."""
    print(message, file=sys.stderr)
    for path in paths:
        display_path = path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path
        print(f"  {display_path}", file=sys.stderr)
    print(guidance, file=sys.stderr)


def main() -> int:
    """Write Fern companions or compare generated files without writing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook-dir", required=True, type=Path, help="Directory containing the .ipynb files.")
    parser.add_argument("--notebook-url-prefix", required=True, help="URL of the directory hosting runnable notebooks.")
    parser.add_argument("--intro", default="", help="Markdown to append after the runnable notebook link.")
    parser.add_argument("--link-alias", action="append", type=link_alias, default=[], metavar="SOURCE=/fern/route")
    parser.add_argument("--include-outputs", action="store_true", help="Render saved cell outputs without executing.")
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=DEFAULT_ASSETS_DIR,
        help="Dedicated directory for extracted images under docs/fern.",
    )
    parser.add_argument("--check", action="store_true", help="Fail if generated pages or assets are missing or stale.")
    args = parser.parse_args()
    directory = args.notebook_dir.resolve()
    aliases = dict(args.link_alias)
    assets_dir = args.assets_dir.resolve()
    fern_root = FERN_ROOT.resolve()
    if assets_dir == fern_root or not assets_dir.is_relative_to(fern_root):
        parser.error("--assets-dir must be a subdirectory of docs/fern")
    # Fern resolves image paths starting with / relative to its configuration directory.
    assets_url_prefix = "/" + quote(assets_dir.relative_to(fern_root).as_posix())
    notebooks = sorted(directory.glob("*.ipynb"))
    if not notebooks:
        print(f"No notebooks found in {directory}.", file=sys.stderr)
        return 1

    stale = []
    expected_assets: set[Path] = set()
    for notebook in notebooks:
        notebook_url = f"{args.notebook_url_prefix.rstrip('/')}/{notebook.name}"
        intro = f"[Open the runnable notebook on GitHub]({notebook_url})."
        if args.intro:
            intro += f" {args.intro}"
        content, images = render_notebook(
            notebook,
            aliases=aliases,
            intro=intro,
            include_outputs=args.include_outputs,
            assets_url_prefix=assets_url_prefix,
        )
        files = {notebook.with_suffix(".mdx"): content.encode("utf-8")}
        assets = {assets_dir / notebook.stem / name: data for name, data in images.items()}
        files.update(assets)
        expected_assets.update(assets)
        stale.extend(update_generated_files(files, check=args.check))

    obsolete = []
    if args.check and args.include_outputs:
        obsolete = sorted(path for path in assets_dir.rglob("*") if path.is_file() and path not in expected_assets)
    if stale:
        report_files(
            "Missing or stale Fern notebook companions or assets:",
            stale,
            "Regenerate with mise run docs:fern:notebooks.",
        )
    if obsolete:
        report_files("Obsolete Fern notebook assets:", obsolete, "Remove these generated assets and rerun the check.")
    return int(bool(stale or obsolete))


if __name__ == "__main__":
    sys.exit(main())
