# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI error messages: one line, named by the flag the user typed, without input values, with the exit codes in
``params``."""

from __future__ import annotations

import difflib
import functools
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cyclopts
from cyclopts.exceptions import (
    ArgumentOrderError,
    CoercionError,
    CombinedShortOptionError,
    UnknownCommandError,
    UnknownOptionError,
    UnusedCliTokensError,
)
from pydantic import ValidationError
from rich.text import Text

from anonymizer.config.validator import VALIDATOR_KINDS
from anonymizer.engine.graph_core.public_kernel import GraphRejection
from anonymizer.interface.cli.params import EXIT_INPUT, EXIT_USAGE
from anonymizer.interface.errors import AnonymizerIOError, InvalidConfigError, InvalidInputError

# A command's top-level cyclopts arguments by parameter name (``data``, ``strategy``, ``detect``, ``options``), as
# ``app`` assembles them. Passed in by the caller, so this module does not import the app.
Arguments = Callable[[], dict[str, Any]]


def _without_validator_tag(loc: tuple[Any, ...]) -> tuple[Any, ...]:
    """``loc`` without the validator's kind tag, which pydantic puts after ``validator``
    (``detect.validator.llm.max_entities_per_call``); no flag or file key spells it."""
    for index, part in enumerate(loc[:-1]):
        if part == "validator" and loc[index + 1] in VALIDATOR_KINDS:
            return loc[: index + 1] + loc[index + 2 :]
    return loc


def _flag_for(argument: Any, loc: tuple[Any, ...]) -> str | None:
    """The flag for a pydantic error location under ``argument``: the child whose field path is the longest prefix
    of ``loc``. A field with no flag (the hash key) is named by its variable."""
    loc = _without_validator_tag(loc)
    best: tuple[int, str] | None = None
    stack = [argument]
    while stack:
        node = stack.pop()
        stack.extend(node.children)
        keys = tuple(node.keys)
        if keys and tuple(str(part) for part in loc[: len(keys)]) == keys and node.name.startswith("--"):
            name = node.name if node.parse else " or ".join(node.parameter.env_var or ()) or node.name
            if best is None or len(keys) > best[0]:
                best = (len(keys), name)
    return best[1] if best else None


def _error_root(mode: str, loc: tuple[Any, ...]) -> tuple[str, tuple[Any, ...]]:
    """The command parameter a post-parse error location falls under, and the location inside it: ``AnonymizerConfig``
    wraps the mode's model in ``replace`` (with its discriminator tag) or ``rewrite``, and ``Detect`` in ``detect``."""
    if loc and loc[0] in ("replace", "rewrite"):
        rest = loc[1:]
        return "strategy", rest[1:] if rest and rest[0] == mode else rest
    if loc and loc[0] == "detect":
        return "detect", loc[1:]
    if loc and loc[0] == "input":
        return "data", loc[1:]
    return "strategy", loc


def _given_at(given: dict[str, Any], loc: tuple[Any, ...]) -> bool:
    """Whether the user gave a flag for the field at ``loc``."""
    value: Any = given
    for part in loc:
        if not isinstance(value, dict) or part not in value:
            return False
        value = value[part]
    return True


def _flag_after_parse(
    arguments: Arguments,
    loc: tuple[Any, ...],
    mode: str,
    given: dict[str, dict[str, Any]] | None = None,
    path: Path | None = None,
) -> str | None:
    """The name for an error raised after parsing, such as from ``AnonymizerConfig``: its flag, or, for a value
    that came from the ``--config`` file at ``path`` rather than from a flag in ``given``, the file and field path."""
    loc = _without_validator_tag(loc)
    parameter, rest = _error_root(mode, loc)
    if path is not None and given is not None and not _given_at(given.get(parameter, {}), rest):
        return f"{path}: {'.'.join(map(str, loc))}"
    return _flag_for(arguments()[parameter], rest)


def _describe(error: ValidationError, name_for: Callable[[tuple[Any, ...]], str | None]) -> str:
    """A validation error by flag, without the input values, which can hold the hash key."""
    parts = []
    for item in error.errors(include_input=False, include_url=False):
        where = name_for(item["loc"]) or ".".join(str(part) for part in _without_validator_tag(item["loc"])) or "value"
        parts.append(f"{where}: {item['msg'].removeprefix('Value error, ')}")
    return "; ".join(parts)


def _unused_tokens(exc: UnusedCliTokensError) -> str:
    """Leftover tokens, by count and the flag before them: they are most often the rest of an unquoted value."""
    unused = list(exc.unused_tokens or ())
    tokens = list(exc.root_input_tokens or ())
    count = f"{len(unused)} unexpected argument{'s' if len(unused) != 1 else ''}"
    starts = [i for i in range(len(tokens) - len(unused) + 1) if tokens[i : i + len(unused)] == unused]
    flags = [token for token in tokens[: starts[-1]] if token.startswith("--")] if unused and starts else []
    if not flags:
        return count
    return f"{count} after {flags[-1].split('=', 1)[0]}; quote values that contain spaces"


def _unknown_command(exc: UnknownCommandError) -> str:
    """An unknown command, with the commands there are and the closest one, but not the token given."""
    commands = [name for name in (exc.app or ()) if not str(name).startswith("-")]
    after = f" after {' '.join(exc.command_chain)}" if exc.command_chain else ""
    close = difflib.get_close_matches((exc.unused_tokens or [""])[0], commands, n=1, cutoff=0.6)
    suggestion = f' Did you mean "{close[0]}"?' if close else ""
    return f"Unknown command{after}.{suggestion} Available commands: {', '.join(commands)}."


def _option_name(token: str) -> str:
    """The option a token names: ``--name`` before any ``=value``, or a short option's first letter."""
    return token.split("=", 1)[0] if token.startswith("--") else token[:2]


def _parse_message(exc: cyclopts.CycloptsError) -> str:
    """cyclopts' own message for ``exc``, without the tokens it quotes. The other cyclopts errors that reach here
    name parameters and counts only: MissingArgumentError, ConsumeMultipleError, RepeatArgumentError,
    RequiresEqualsError and MixedArgumentError. TokenizationError comes only from a command line given as one string
    and quotes nothing."""
    if isinstance(exc, UnusedCliTokensError):
        return _unused_tokens(exc)
    if isinstance(exc, UnknownCommandError):
        return _unknown_command(exc)
    if isinstance(exc, UnknownOptionError):
        return f"Unknown option: {_option_name(exc.token.keyword or exc.token.value)}."
    if isinstance(exc, (CoercionError, cyclopts.ValidationError)):
        argument = exc.argument
        token = getattr(exc, "token", None)
        name = (token.keyword if token is not None else None) or (argument.name if argument is not None else "value")
        target = getattr(exc, "target_type", None)
        expected = f"; expected {target.__name__}" if isinstance(target, type) else ""
        return f"{name}: invalid value{expected}"
    if isinstance(exc, (ArgumentOrderError, CombinedShortOptionError)):
        return "the arguments cannot be combined this way; see --help"  # each quotes a token; none applies today
    return str(exc)


def _format_error(exc: cyclopts.CycloptsError) -> Text:
    """cyclopts' parse errors, one line each, without input values. cyclopts validates the models through a
    ``TypeAdapter``, whose errors print each input value and ignore ``hide_input_in_errors``, so validation errors
    are described here without them; cyclopts' own errors that quote tokens are reworded in ``_parse_message``.
    ``Text`` keeps rich from reading ``[REDACTED_{label}]`` as markup."""
    cause = exc.__cause__
    if isinstance(cause, ValidationError):
        argument = exc.argument
        message = _describe(cause, lambda loc: _flag_for(argument, loc) if argument is not None else None)
    else:
        message = _parse_message(exc)
    return Text(f"Error: {message}")


def _validator_json_kind_error(tokens: list[str]) -> str | None:
    """The error for a ``--validator`` JSON object that sets ``kind``, or None. ``kind`` has no flag
    (``cyclopts.Parameter(parse=False)``), and cyclopts raises a bare ``ValueError`` when a JSON object fills it, so
    the command line is checked before parsing, with the message an unknown key gets."""
    for index, token in enumerate(tokens):
        if token == "--validator" and index + 1 < len(tokens):
            value = tokens[index + 1]
        elif token.startswith("--validator="):
            value = token.split("=", 1)[1]
        else:
            continue
        try:
            parsed = json.loads(value)
        except ValueError:
            continue
        if isinstance(parsed, dict) and "kind" in parsed:
            return "--validator: invalid value; expected LLMValidator"
    return None


def _cli_error_handler(mode: str, fn: Callable[..., None], arguments: Arguments | None = None) -> Callable[..., None]:
    """Errors raised after parsing: one line on stderr, no input values, and the exit codes above."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        try:
            return fn(*args, **kwargs)
        except GraphRejection:
            raise  # a graph wiring fault keeps its traceback
        except ValidationError as exc:
            name_for = (
                (lambda loc: _flag_after_parse(arguments, loc, mode)) if arguments is not None else (lambda loc: None)
            )
            print(f"Error: {_describe(exc, name_for)}", file=sys.stderr)
            raise SystemExit(EXIT_USAGE)
        except InvalidConfigError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            raise SystemExit(EXIT_USAGE)
        except (InvalidInputError, AnonymizerIOError, OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            raise SystemExit(EXIT_INPUT)

    return wrapper
