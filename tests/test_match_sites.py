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
  substring search (rule ``PLAIN``). A flag is part of the rule: a ``flags`` argument by keyword or by position,
  whatever its value (``re.I``, ``FLAGS``, ``0``) except ``re.UNICODE``, the default, or an inline flag group
  (``(?i)``) in the pattern's literal parts makes the rule ``PLAIN+flags(...)`` or ``WORD_REGEX+flags(...)``, which
  no row lists, so adding a flag to a site fails the listing test. A name or other non-literal part beside the
  escape (``PREFIX + re.escape(v)``) could hold a flag the scan cannot read: it makes the rule ``PLAIN+unread(...)``.
  A ``*args`` or ``**kwargs`` splat could pass flags too: it is recorded as a flag (``PLAIN+flags(**opts)``);
- a method called by attribute whatever its receiver: ``.casefold``, ``.container_of``, ``.uncovered``, ``.overlaps``.

The mode-taking primitives take their rule from the ``mode`` argument: ``MatchMode.X`` is rule ``X``, anything else
(``mode``, a variable) is ``BY_MODE``.

What the scan cannot see:

- a flag a ``WORD_REGEX`` pattern takes from a name (``re.escape(v) + INLINE + r"\\b"``: ``unread`` applies to
  ``PLAIN`` only), and an escape inside a conditional expression (``re.escape(v) if a else re.escape(w)``);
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
  ``engine/replace/strategies.py::exact_edits``;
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
import re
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
    "anonymizer.engine.value_matching.exact_spans": Rule.EXACT,
    "anonymizer.engine.spans.first_label": Rule.LABEL_KEY,
    "anonymizer.engine.value_matching.normalized": Rule.FOLDED,
    "anonymizer.engine.value_matching.FoldedValues": Rule.FOLDED,
    "anonymizer.engine.value_matching.TextOccurrences": Rule.FOLDED,
    "anonymizer.engine.value_matching.occurs_outside": Rule.FOLDED,
    "anonymizer.folds.value_key": Rule.VALUE_KEY,
    "anonymizer.folds.label_key": Rule.LABEL_KEY,
    "anonymizer.engine.value_matching.locate": Rule.LOCATE,
    "anonymizer.engine.value_matching.attached_spans": Rule.ATTACHED,
    "anonymizer.engine.value_matching.is_attached_occurrence": Rule.ATTACHED,
    "anonymizer.engine.detection.candidates.reconcile_candidates": Rule.LONGEST_FIRST,
    "anonymizer.engine.detection.candidates._rank_candidates": Rule.LONGEST_FIRST,
    "anonymizer.engine.detection.detect_step.covered_spans": Rule.GEOMETRY,
    "anonymizer.engine.spans.relation": Rule.GEOMETRY,
    "anonymizer.engine.spans.group_overlapping_spans": Rule.GEOMETRY,
    "anonymizer.engine.graph_core.span.straddlers": Rule.GEOMETRY,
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
# An inline flag group, ``(?i)`` or ``(?i:...)``, not a lookaround, named group or comment.
INLINE_FLAGS = re.compile(r"\(\?[-a-zA-Z0-9]+[:)]")
# The position of ``flags`` in each regex function's signature (the same in ``re`` and ``regex``).
FLAGS_POSITION = {"compile": 1, "split": 3, "sub": 4, "subn": 4} | dict.fromkeys(
    ("search", "match", "fullmatch", "findall", "finditer"), 2
)

# Public names of the defining modules that are not primitives (test 4).
NOT_PRIMITIVES = frozenset(
    {
        "anonymizer.engine.value_matching.MatchMode",
        "anonymizer.engine.value_matching.MatchKey",
        "anonymizer.engine.value_matching.Leftover",
        "anonymizer.engine.value_matching.Found",
        "anonymizer.engine.value_matching.Location",
        "anonymizer.engine.value_matching.Matcher",
        "anonymizer.engine.value_matching.format_cause",
        "anonymizer.engine.value_matching.is_short_code",
        "anonymizer.engine.value_matching.word_runs",
        "anonymizer.engine.spans.geometry_problem",
        "anonymizer.engine.spans.within",
        "anonymizer.engine.graph_core.span.Spans.merged",
        "anonymizer.engine.graph_core.span.Spans.outermost",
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
            return Site(module.rel, qualname, target, _flagged(Rule.WORD_REGEX, call, target.rpartition(".")[2], text))
        if pattern is not None and _escapes(module, pattern, local):
            rule = _flagged(Rule.PLAIN, call, target.rpartition(".")[2], text)
            opaque = _opaque(module, pattern, local)
            return Site(module.rel, qualname, target, f"{rule}+unread({', '.join(opaque)})" if opaque else rule)
        return None
    if isinstance(call.func, ast.Attribute) and call.func.attr in METHODS:
        return Site(module.rel, qualname, f".{call.func.attr}", METHODS[call.func.attr].name)
    return None


def _default_flag(node: ast.expr) -> bool:
    """``re.UNICODE`` (or ``re.U``): the default for a ``str`` pattern, so it leaves the rule as it is."""
    return (
        isinstance(node, ast.Attribute)
        and node.attr in {"U", "UNICODE"}
        and isinstance(node.value, ast.Name)
        and node.value.id in {"re", "regex"}
    )


def _flagged(rule: Rule, call: ast.Call, function: str, text: str | None) -> str:
    """``rule``'s name, or ``rule+flags(...)`` when the call passes flags or the pattern sets one inline."""
    position = FLAGS_POSITION[function]
    flags = next((kw.value for kw in call.keywords if kw.arg == "flags"), None)
    if flags is None and len(call.args) > position:
        flags = call.args[position]
    found = [ast.unparse(flags)] if flags is not None and not _default_flag(flags) else []
    found += [ast.unparse(arg) for arg in call.args if isinstance(arg, ast.Starred)]
    found += [f"**{ast.unparse(kw.value)}" for kw in call.keywords if kw.arg is None]
    if text is not None and INLINE_FLAGS.search(text):
        found.append(repr(text))
    return f"{rule.name}+flags({', '.join(found)})" if found else rule.name


def _opaque(module: _Module, node: ast.expr, local: frozenset[str]) -> list[str]:
    """The parts of an escaped pattern that are neither literal nor ``escape(...)``: a name could hold ``(?i)``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return []
    if isinstance(node, ast.Call) and _escapes(module, node, local):
        return []
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _opaque(module, node.left, local) + _opaque(module, node.right, local)
    if isinstance(node, ast.JoinedStr):
        return [p for v in node.values if isinstance(v, ast.FormattedValue) for p in _opaque(module, v.value, local)]
    return [ast.unparse(node)]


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
    and the top-level functions of the span modules and the public methods of ``Spans``."""
    span_modules = ("engine/spans.py", "engine/graph_core/span.py")
    for rel in ("engine/value_matching.py", "folds.py", *span_modules):
        tree = ast.parse((src / rel).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = node.name
            elif rel in span_modules:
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
        f"New public names in value_matching.py, folds.py or the span modules: {', '.join(unclassified)}. "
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


def _scan_snippet(tmp_path: Path, body: str) -> list[Site]:
    (tmp_path / "probe.py").write_text("import re\nimport regex\n\n\ndef f(value, text):\n    " + body + "\n")
    return scan(tmp_path)


@pytest.mark.parametrize(
    ("body", "rule"),
    [
        ("re.finditer(re.escape(value), text)", "PLAIN"),
        ("re.finditer(re.escape(value), text, re.IGNORECASE)", "PLAIN+flags(re.IGNORECASE)"),
        ("re.finditer(re.escape(value), text, flags=re.I)", "PLAIN+flags(re.I)"),
        ("re.finditer('(?i)' + re.escape(value), text)", "PLAIN+flags('(?i)')"),
        ("re.compile(re.escape(value), re.I)", "PLAIN+flags(re.I)"),
        ("re.sub(re.escape(value), '', text, 0, re.I)", "PLAIN+flags(re.I)"),
        ("re.split(re.escape(value), text, 0, re.I)", "PLAIN+flags(re.I)"),
        ("re.sub(re.escape(value), '', text, 1)", "PLAIN"),
        ("re.search(re.escape(value), text, FLAGS)", "PLAIN+flags(FLAGS)"),
        (
            "regex.search(re.escape(value), text, regex.IGNORECASE | regex.FULLCASE)",
            "PLAIN+flags(regex.IGNORECASE | regex.FULLCASE)",
        ),
        ("regex.search('(?iV1)' + regex.escape(value), text)", "PLAIN+flags('(?iV1)')"),
        ("re.findall(r'\\b\\w+\\b', text, re.I)", "WORD_REGEX+flags(re.I)"),
        ("re.findall(r'(?i)\\bx\\b', text)", "WORD_REGEX+flags('(?i)\\\\bx\\\\b')"),
        ("re.compile(r'\\bx\\b', re.UNICODE)", "WORD_REGEX"),
        ("re.compile(r'\\bx\\b', Foo.UNICODE)", "WORD_REGEX+flags(Foo.UNICODE)"),
        ("re.finditer(re.escape(value), text, **opts)", "PLAIN+flags(**opts)"),
        ("re.finditer(re.escape(value), *rest)", "PLAIN+flags(*rest)"),
        ("re.finditer(INLINE + re.escape(value), text)", "PLAIN+unread(INLINE)"),
        ("re.finditer(f'{INLINE}{re.escape(value)}', text)", "PLAIN+unread(INLINE)"),
        ("re.finditer(f'(?:{re.escape(value)})|' + re.escape(text), text)", "PLAIN"),
        ("re.search(r'(?<!\\w)(?P<x>a)(?=b)', text)", "WORD_REGEX"),
    ],
)
def test_a_regex_flag_changes_the_rule(tmp_path: Path, body: str, rule: str) -> None:
    """A flag, by position, keyword, variable or inline group, is part of the rule, so adding one fails the listing."""
    assert [site.rule for site in _scan_snippet(tmp_path, body)] == [rule]
