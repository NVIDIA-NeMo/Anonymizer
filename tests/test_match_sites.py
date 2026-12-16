# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every call of a matching or identity primitive is listed in ``engine/match_sites.py`` with the check it serves and
its rule, and every check's rules are the ones the docs table "Which matching rule each check uses" names.

The scan reads the package source with ``ast`` and imports none of it. A site is a distinct (file, enclosing function,
primitive, rule) outside the three modules that define the primitives (``folds.py``, ``engine/value_matching.py``,
``engine/spans.py``). Line numbers are not part of a site, so moving code changes nothing; renaming its function does.
It finds:

- a call by name of a tracked function, through import aliases and re-exports (``_fold`` is ``session.normalize`` is
  ``value_key``), or by attribute on an imported module (``value_matching.count_values``, ``unicodedata.normalize``);
- a call inside a lambda or a comprehension, counted under the function that holds it, and a call inside a nested
  function, counted under its dotted qualname (``_fold_replacement_maps.render``);
- a ``re`` or ``regex`` function (``compile``, ``search``, ``sub``, ...) called with a literal pattern, a string, an
  f-string's literal parts or a ``+`` of strings, that holds ``\\w``, ``\\W`` or ``\\b`` (rule ``WORD_REGEX``), and
  otherwise one whose pattern is ``re.escape(...)`` or a ``+`` or f-string holding one: a plain, case-sensitive
  substring search (rule ``PLAIN``);
- a method called by attribute whatever its receiver: ``.casefold``, ``.container_of``, ``.uncovered``, ``.overlaps``.

The mode-taking primitives take their rule from the ``mode`` argument: ``MatchMode.X`` is rule ``X``, anything else
(``mode``, a variable) is ``BY_MODE``.

What the scan cannot see:

- a primitive passed or stored as a value and called later (``key=value_key``, ``map(value_key, values)``,
  ``fold = value_key`` then ``fold(x)``), or reached through ``getattr``, ``functools.partial``, ``importlib`` or a
  star import (``import anonymizer.folds as f`` then ``f.value_key(x)`` is seen);
- a regex whose pattern is not literal at the call (``re.compile(PATTERN)``, a pattern built from a variable or
  with ``%``, ``.format()`` or ``"".join``), a pattern stored as data and compiled elsewhere (the regex detector's
  rules), and the methods of a compiled pattern (``_WORD_RE.findall``: only its ``re.compile`` is a site);
- substring and identity tests on raw values written with ``in``, ``str.find``, ``str.count``, ``startswith``,
  ``==`` or dict membership: ``value in output_text`` in ``measurement/metrics/rewrite.py::_values_in_output``,
  ``value.strip() in text`` for an unjudged value in
  ``engine/evaluation/entity_coverage_judge.py::_filter_nonliteral_entities``, the fragment test in
  ``engine/ndd/model_loader.py::_quotes_any`` and the ``(original, label)`` map lookup in
  ``engine/replace/route.py::_patches``;
- a second call of the same primitive with the same rule in a function that already has that site: a site is
  listed once, whatever its number of calls (``value_matching.py``'s own ``.casefold()`` calls are counted instead);
- a word edge written without ``\\w``, ``\\W`` or ``\\b`` (``[A-Za-z0-9_]``, ``\\p{L}``), and a fold written with
  ``.lower()`` or ``.upper()``;
- calls in ``tests/`` and ``tools/``, and calls inside the three defining modules;
- which receiver a method has: a ``casefold``, ``container_of``, ``uncovered`` or ``overlaps`` method of any class
  counts;
- local scope beyond parameters: a parameter that shadows a tracked name is skipped, but a local assignment that
  shadows one is counted as the primitive, and an import inside one function resolves the name in the whole module;
- a mode not written as ``MatchMode.X``: ``mode="exact"``, ``MatchMode["EXACT"]``, ``VM.MatchMode.EXACT``,
  ``MatchMode`` under another name, a mode held in a variable or a default all read as ``BY_MODE``.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple

import pytest

from anonymizer.engine.match_sites import CHECKS, SITE_RULES, MatchSite, Rule
from anonymizer.engine.value_matching import MatchMode

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "anonymizer"
DOCS = ROOT / "docs" / "concepts" / "detection.md"
DOCS_HEADING = "### Which matching rule each check uses"

# The modules that define the primitives; their internals are covered by their own tests.
DEFINING = frozenset({"folds.py", "engine/value_matching.py", "engine/spans.py"})


# Each tracked function with a fixed rule, by the qualified name it is defined under.
PRIMITIVES: dict[str, Rule] = {
    "anonymizer.engine.value_matching.plain_outside": Rule.PLAIN,
    "anonymizer.engine.value_matching.occurrences": Rule.PLAIN,
    "anonymizer.engine.value_matching.entity_spans": Rule.SLICE,
    "anonymizer.engine.value_matching.normalized": Rule.FOLDED,
    "anonymizer.engine.value_matching.FoldedValues": Rule.FOLDED,
    "anonymizer.folds.value_key": Rule.VALUE_KEY,
    "anonymizer.folds.label_key": Rule.LABEL_KEY,
    "anonymizer.engine.detection.augmentation._find_exact_occurrences": Rule.PLAIN,
    "anonymizer.engine.detection.candidates.reconcile_candidates": Rule.LONGEST_FIRST,
    "anonymizer.engine.detection.candidates._rank_candidates": Rule.LONGEST_FIRST,
    "anonymizer.engine.detection.detect_step.covered_spans": Rule.GEOMETRY,
    "anonymizer.engine.spans.relation": Rule.GEOMETRY,
    "anonymizer.engine.spans.group_overlapping_spans": Rule.GEOMETRY,
    "anonymizer.engine.spans.straddlers": Rule.GEOMETRY,
    "unicodedata.normalize": Rule.NFC,
}

# Each tracked function whose rule is its ``mode`` argument, with that parameter's position (``None``: keyword only).
MODE_PRIMITIVES: dict[str, int | None] = {
    "anonymizer.engine.value_matching.count_values": None,
    "anonymizer.engine.value_matching.matcher": 0,
    "anonymizer.engine.detection.detect_step.values_outside_spans": 3,
    "anonymizer.interface.display._entities_from_map": 3,
}

# Methods matched by attribute name whatever the receiver.
METHODS: dict[str, Rule] = {
    "casefold": Rule.CASEFOLD,
    "container_of": Rule.GEOMETRY,
    "uncovered": Rule.GEOMETRY,
    "overlaps": Rule.GEOMETRY,
    "crossing": Rule.GEOMETRY,
}

REGEX_MODULES = frozenset({"re", "regex"})
REGEX_FUNCTIONS = frozenset({"compile", "search", "match", "fullmatch", "findall", "finditer", "sub", "subn", "split"})
WORD_CLASSES = ("\\w", "\\W", "\\b")

# Public names of the defining modules that are not primitives (test 4).
NOT_PRIMITIVES = frozenset(
    {
        "anonymizer.engine.value_matching.MatchMode",
        "anonymizer.engine.value_matching.MatchKey",
        "anonymizer.engine.value_matching.Leftover",
        "anonymizer.engine.value_matching.Found",
        "anonymizer.engine.value_matching.Matcher",
        "anonymizer.engine.value_matching.format_cause",
        "anonymizer.engine.value_matching.is_short_code",
        "anonymizer.engine.value_matching.word_runs",
        "anonymizer.engine.spans.geometry_problem",
        "anonymizer.engine.spans.within",
        "anonymizer.engine.spans.Spans.merged",
        "anonymizer.engine.spans.Spans.outermost",
    }
)


class Site(NamedTuple):
    path: str
    qualname: str
    primitive: str
    rule: str  # a ``Rule`` member's name, or the raw name when no member matches (a new ``MatchMode``)


def _dotted(rel: str) -> str:
    return "anonymizer." + rel.removesuffix(".py").replace("/", ".").removesuffix(".__init__")


def _modules(src: Path) -> dict[str, ast.Module]:
    return {
        path.relative_to(src).as_posix(): ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for path in sorted(src.rglob("*.py"))
    }


def _bindings(rel: str, tree: ast.Module) -> dict[str, str]:
    """Each name the module binds by import or top-level definition, as the qualified name it refers to."""
    module = _dotted(rel)
    package = module if rel.endswith("__init__.py") else module.rsplit(".", 1)[0]
    names: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names[node.name] = f"{module}.{node.name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                parts = parts[: len(parts) - node.level + 1]
                base = ".".join([*parts, base] if base else parts)
            for alias in node.names:
                names[alias.asname or alias.name] = f"{base}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    names[alias.asname] = alias.name
                else:
                    top = alias.name.split(".")[0]
                    names[top] = top
    return names


def _resolver(modules: dict[str, ast.Module]) -> tuple[dict[str, dict[str, str]], Callable[[str], str]]:
    bindings = {_dotted(rel): _bindings(rel, tree) for rel, tree in modules.items()}

    def canonical(name: str) -> str:
        """Follow re-exports: ``a.b.x`` where module ``a.b`` binds ``x`` by import becomes what it imports."""
        for _ in range(20):
            module, _, attr = name.rpartition(".")
            target = bindings.get(module, {}).get(attr)
            if target is None or target == name:
                return name
            name = target
        return name

    return bindings, canonical


def _literal(node: ast.expr) -> str | None:
    """The literal text of a pattern argument, or ``None`` when no part of it is literal."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = [v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
        return "".join(parts) if parts else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        parts = [p for p in (_literal(node.left), _literal(node.right)) if p is not None]
        return "".join(parts) if parts else None
    return None


def _mode_rule(call: ast.Call, position: int | None) -> str:
    arg = next((kw.value for kw in call.keywords if kw.arg == "mode"), None)
    if arg is None and position is not None and len(call.args) > position:
        arg = call.args[position]
    if isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name) and arg.value.id == "MatchMode":
        return Rule[arg.attr].name if arg.attr in Rule.__members__ else arg.attr
    return Rule.BY_MODE.name


def _params(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> set[str]:
    args = node.args
    every = [*args.posonlyargs, *args.args, *args.kwonlyargs, *(a for a in (args.vararg, args.kwarg) if a)]
    return {a.arg for a in every}


class _Module(NamedTuple):
    rel: str
    names: dict[str, str]
    canonical: Callable[[str], str]


def _qualified(module: _Module, func: ast.expr, local: frozenset[str]) -> str | None:
    """The qualified name a call's function refers to, or ``None`` when it is not a module-level binding."""
    if isinstance(func, ast.Name):
        if func.id in local or func.id not in module.names:
            return None
        return module.canonical(module.names[func.id])
    if isinstance(func, ast.Attribute):
        base = _qualified(module, func.value, local)
        return module.canonical(f"{base}.{func.attr}") if base else None
    return None


def _site(module: _Module, call: ast.Call, qualname: str, local: frozenset[str]) -> Site | None:
    target = _qualified(module, call.func, local)
    if target in MODE_PRIMITIVES:
        return Site(module.rel, qualname, target.rsplit(".", 1)[1], _mode_rule(call, MODE_PRIMITIVES[target]))
    if target == "unicodedata.normalize":
        form = _literal(call.args[0]) if call.args else None
        return Site(module.rel, qualname, target, Rule.NFC.name if form == "NFC" else f"normalize({form})")
    if target in PRIMITIVES:
        return Site(module.rel, qualname, target.rsplit(".", 1)[1], PRIMITIVES[target].name)
    if target and target.rpartition(".")[0] in REGEX_MODULES and target.rpartition(".")[2] in REGEX_FUNCTIONS:
        pattern = call.args[0] if call.args else next((kw.value for kw in call.keywords if kw.arg == "pattern"), None)
        text = _literal(pattern) if pattern is not None else None
        if text is not None and any(word in text for word in WORD_CLASSES):
            return Site(module.rel, qualname, target, Rule.WORD_REGEX.name)
        if pattern is not None and _escapes(module, pattern, local):
            return Site(module.rel, qualname, target, Rule.PLAIN.name)
        return None
    if isinstance(call.func, ast.Attribute) and call.func.attr in METHODS:
        return Site(module.rel, qualname, f".{call.func.attr}", METHODS[call.func.attr].name)
    return None


def _escapes(module: _Module, node: ast.expr, local: frozenset[str]) -> bool:
    """Whether a pattern argument is ``re.escape(...)``, or a ``+`` or f-string holding one: a plain substring."""
    if isinstance(node, ast.Call):
        target = _qualified(module, node.func, local)
        return target is not None and target.rpartition(".")[::2] in {("re", "escape"), ("regex", "escape")}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _escapes(module, node.left, local) or _escapes(module, node.right, local)
    if isinstance(node, ast.JoinedStr):
        return any(isinstance(v, ast.FormattedValue) and _escapes(module, v.value, local) for v in node.values)
    return False


def _visit(module: _Module, node: ast.AST, scope: tuple[str, ...], local: frozenset[str], found: list[Site]) -> None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        scope, local = (*scope, node.name), local | _params(node)
    elif isinstance(node, ast.ClassDef):
        scope = (*scope, node.name)
    elif isinstance(node, ast.Lambda):
        local = local | _params(node)
    if isinstance(node, ast.Call) and (site := _site(module, node, ".".join(scope) or "<module>", local)):
        found.append(site)
    for child in ast.iter_child_nodes(node):
        _visit(module, child, scope, local, found)


def scan(src: Path = SRC) -> list[Site]:
    """Every call of a tracked primitive outside the defining modules, one entry per call."""
    modules = _modules(src)
    bindings, canonical = _resolver(modules)
    found: list[Site] = []
    for rel, tree in modules.items():
        if rel not in DEFINING:
            _visit(_Module(rel, bindings[_dotted(rel)], canonical), tree, (), frozenset(), found)
    return found


def _public(src: Path = SRC) -> Iterator[str]:
    """The public names the defining modules introduce: every top-level name of ``value_matching`` and ``folds``,
    and the top-level functions of ``spans`` and the public methods of its ``Spans``."""
    for rel in ("engine/value_matching.py", "folds.py", "engine/spans.py"):
        tree = ast.parse((src / rel).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = node.name
            elif rel == "engine/spans.py":
                if isinstance(node, ast.ClassDef) and node.name == "Spans":
                    yield from (
                        f"{_dotted(rel)}.Spans.{item.name}"
                        for item in node.body
                        if isinstance(item, ast.FunctionDef) and not item.name.startswith("_")
                    )
                continue
            elif isinstance(node, ast.ClassDef):
                name = node.name
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                name = node.target.id
            else:
                continue
            if not name.startswith("_"):
                yield f"{_dotted(rel)}.{name}"


def _row(site: Site | tuple[str, str, str, str]) -> str:
    path, qualname, primitive, rule = site
    return f"{path}::{qualname}  {primitive}  {rule}"


def test_every_matching_call_site_is_listed() -> None:
    found = {tuple(site) for site in scan()}
    listed = {(path, qualname, primitive, rule.name) for path, qualname, primitive, rule in SITE_RULES}
    added = sorted(found - listed)
    removed = sorted(listed - found)
    assert not added and not removed, "\n".join(
        [
            "Matching call sites differ from engine/match_sites.py SITE_RULES:",
            *(f"  added    {_row(site)}" for site in added),
            *(f"  removed  {_row(site)}" for site in removed),
            "List each call of a matching or identity primitive with the check it serves (MatchSite) and its rule. "
            "If the rule is new for that check, add it to CHECKS[...] and to the table "
            '"Which matching rule each check uses" in docs/concepts/detection.md and .mdx.',
        ]
    )


def test_every_site_uses_a_rule_its_check_allows() -> None:
    wrong = [
        f"{check.name} allows {{{', '.join(sorted(r.name for r in CHECKS[check].rules))}}}; "
        f"{path}::{qualname} declares {rule.name}"
        for (path, qualname, _primitive, rule), check in SITE_RULES.items()
        if rule not in CHECKS[check].rules
    ]
    assert not wrong, "\n".join(wrong)


def test_every_forwarder_is_a_mode_primitive() -> None:
    """A function that forwards its caller's mode is registered, so its callers are listed with their own rules."""
    unregistered = sorted(
        {
            f"{_dotted(path)}.{qualname}"
            for (path, qualname, _primitive, _rule), check in SITE_RULES.items()
            if check is MatchSite.FORWARDER
        }
        - MODE_PRIMITIVES.keys()
    )
    assert not unregistered, f"FORWARDER functions missing from MODE_PRIMITIVES: {', '.join(unregistered)}"


def test_value_matching_casefolds_only_where_it_does_today() -> None:
    """The defining modules are not scanned; ``value_matching`` casefolds in its folded view and its needle only."""
    tree = ast.parse((SRC / "engine" / "value_matching.py").read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "casefold"
    ]
    assert len(calls) == 2, "A new .casefold() in value_matching.py: a fold belongs in anonymizer.folds."


def test_every_match_mode_has_a_rule() -> None:
    missing = sorted(mode.name for mode in MatchMode if mode.name not in Rule.__members__)
    assert not missing, (
        f"MatchMode members without a Rule in engine/match_sites.py: {', '.join(missing)}. "
        "Add a Rule member of the same name and value."
    )
    assert all(Rule[mode.name].value == mode.value for mode in MatchMode)


def test_every_public_matching_name_is_classified() -> None:
    methods = {name for name in _public() if name.rpartition(".")[2] in METHODS and ".Spans." in name}
    unclassified = sorted(set(_public()) - PRIMITIVES.keys() - MODE_PRIMITIVES.keys() - NOT_PRIMITIVES - methods)
    assert not unclassified, (
        f"New public names in value_matching.py, folds.py or spans.py: {', '.join(unclassified)}. "
        "Add a function to PRIMITIVES or MODE_PRIMITIVES in this test, a Spans method to METHODS, with its call sites "
        "in SITE_RULES, or either to NOT_PRIMITIVES."
    )
    assert NOT_PRIMITIVES <= set(_public()), "NOT_PRIMITIVES names something the modules no longer define"


def _docs_rows(page: Path) -> set[tuple[str, ...]]:
    text = page.read_text(encoding="utf-8")
    section = text[text.index(DOCS_HEADING) :].split("\n### ", 1)[0]
    lines = [line for line in section.splitlines() if line.startswith("|")]
    return {tuple(cell.strip() for cell in line.strip("|").split(" | ")) for line in lines[2:]}


@pytest.mark.parametrize("page", [DOCS, DOCS.with_suffix(".mdx")], ids=["md", "mdx"])
def test_docs_table_matches_the_checks(page: Path) -> None:
    expected = {tuple(row) for check in CHECKS.values() for row in check.docs}
    assert _docs_rows(page) == expected
