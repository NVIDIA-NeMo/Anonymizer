# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sentinel privacy test over the library's log lines and raised exception text.

The CHANGELOG promises that library log lines omit entity values and record IDs and give label-level detail as
counts without label names (the duplicate validator alias warning may name the configured aliases). Each case runs a
route with distinctive sentinel strings as record ids, entity values and labels, captures every record of the
``anonymizer`` logger tree at DEBUG, and asserts no sentinel appears in a log line or in ``str``, ``repr`` or
``errors()`` of a raised exception.

DEBUG is in scope: the promise says "library log lines" without a level, and the same entry removes the per-record
failure debug lines, so a debug line is held to the same rule. The ``data_designer`` logger is in scope too where a
case runs DataDesigner: ``configure_logging`` attaches it to the library's own stderr handler at WARNING by default, so
users read its lines in the same stream as the library's.
"""

from __future__ import annotations

import logging
import pickle
import warnings
from collections import defaultdict
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig
from data_designer.engine.models.clients import factory as client_factory
from data_designer.interface.data_designer import DataDesigner
from pydantic import ValidationError

from anonymizer import DetectedSpan, DetectorResult, DetectorRow, InvalidDetectorResultError
from anonymizer import logging as anonymizer_logging
from anonymizer.config.anonymizer_config import (
    AnonymizerConfig,
    Detect,
    EvaluateConfig,
    Rewrite,
    TextRecord,
    TextRecordsInput,
)
from anonymizer.config.models import DetectionModelSelection
from anonymizer.config.replace_strategies import Redact, Substitute
from anonymizer.engine.constants import COL_DETECTED_CLAIMS, COL_TEXT, RECORD_ID_COLUMN
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.ndd.adapter import NddAdapter
from anonymizer.engine.ndd.model_loader import parse_model_configs, parse_model_providers
from anonymizer.interface.anonymizer import Anonymizer
from anonymizer.logging import LoggingConfig, configure_logging
from tests.conftest import detection_context
from tests.parity import harness
from tests.parity.harness import Case, scripted
from tests.scripted_models import PROVIDER, ScriptedClient, model

RECORD_ID = "zqxrid"
VALUE = "Zqxval"
LABEL = "zqxlbl"
SENTINELS = (RECORD_ID, VALUE, LABEL)

RECORDS = [
    (f"{RECORD_ID}a", f"{VALUE}one works at {VALUE}corp."),
    (f"{RECORD_ID}b", f"{VALUE}two lives in {VALUE}town."),
    (f"{RECORD_ID}c", f"{VALUE}three met {VALUE}one."),
    (f"{RECORD_ID}d", "The sky is blue."),
]
LEXICON = {
    f"{VALUE}one": f"{LABEL}person",
    f"{VALUE}two": f"{LABEL}person",
    f"{VALUE}three": f"{LABEL}person",
    f"{VALUE}corp": f"{LABEL}org",
    f"{VALUE}town": f"{LABEL}place",
}
SYNTHETIC = {value: f"Synth{i}" for i, value in enumerate(LEXICON)}


def _data() -> TextRecordsInput:
    return TextRecordsInput(records=[TextRecord(id=i, text=t) for i, t in RECORDS])


@pytest.fixture
def captured(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> Generator[pytest.LogCaptureFixture]:
    """The ``anonymizer`` logger tree at DEBUG, configured the way a user turns debug logging on, with the
    ``data_designer`` logger also captured. Both loggers' handlers, level and propagate flag are restored after."""
    loggers = [logging.getLogger(name) for name in ("anonymizer", "data_designer")]
    saved = [(logger, list(logger.handlers), logger.level, logger.propagate) for logger in loggers]
    for name in ("_configured", "_active_config", "_anonymizer_handler"):
        monkeypatch.setattr(anonymizer_logging, name, getattr(anonymizer_logging, name))
    configure_logging(LoggingConfig.debug())
    caplog.handler.setLevel(logging.DEBUG)
    logging.getLogger("data_designer").addHandler(caplog.handler)
    try:
        yield caplog
    finally:
        for logger, handlers, level, propagate in saved:
            logger.handlers = handlers
            logger.setLevel(level)
            logger.propagate = propagate


def _leaks(text: str, sentinels: tuple[str, ...] = SENTINELS) -> list[str]:
    folded = text.casefold()
    return [s for s in sentinels if s.casefold() in folded]


def _assert_logs_clean(
    caplog: pytest.LogCaptureFixture,
    sentinels: tuple[str, ...] = SENTINELS,
    loggers: tuple[str, ...] = ("anonymizer",),
) -> None:
    formatter = logging.Formatter("%(name)s %(levelname)s %(message)s")
    leaking = [
        f"{r.levelname} {r.name}:{r.lineno}: {r.getMessage()[:200]}"
        for r in caplog.records
        if r.name.split(".")[0] in loggers and _leaks(formatter.format(r), sentinels)
    ]
    assert not leaking, "sentinel in log lines:\n" + "\n".join(leaking)


def _assert_exception_clean(exc: BaseException, sentinels: tuple[str, ...] = SENTINELS) -> None:
    texts: list[str] = []
    seen: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and current not in seen:  # the whole cause/context chain
        seen.append(current)
        texts += [str(current), repr(current)]
        if isinstance(current, ValidationError):
            texts += [repr(current.errors()), current.json(), repr(pickle.loads(pickle.dumps(current)).errors())]
            for item in current.errors():  # a validator's exception, with its own chain and traceback locals
                error = (item.get("ctx") or {}).get("error")
                if isinstance(error, BaseException) and error not in seen:
                    seen.append(error)
                    tb = error.__traceback__
                    while tb is not None:
                        texts.append(repr(tb.tb_frame.f_locals))
                        tb = tb.tb_next
                    texts += [repr(vars(error)), repr(error.__cause__), repr(error.__context__)]
        current = current.__cause__ or current.__context__
    leaking = [t[:200] for t in texts if _leaks(t, sentinels)]
    assert not leaking, f"sentinel in {type(exc).__name__} text: {leaking}"


def _assert_warnings_clean(caught: list[warnings.WarningMessage]) -> None:
    leaking = [str(w.message)[:200] for w in caught if _leaks(str(w.message))]
    assert not leaking, f"sentinel in warnings: {leaking}"


@pytest.fixture
def sentinel_script(monkeypatch: pytest.MonkeyPatch) -> None:
    for value, synthetic in SYNTHETIC.items():
        monkeypatch.setitem(harness.SYNTHETIC, value, synthetic)


ROUTES = [
    Case("redact", lambda: AnonymizerConfig(replace=Redact()), lexicon=LEXICON, drops={"entity-detection": "two"}),
    Case(
        "substitute",
        lambda: AnonymizerConfig(replace=Substitute()),
        EvaluateConfig(compute_detection_validity=True),
        lexicon=LEXICON,
        drops={"replace-map-generation": "two"},
        missed=f"{VALUE}one works",
        missed_entity={"value": "works", "label": f"{LABEL}job", "reasoning": "a job"},
    ),
    Case(
        "rewrite",
        lambda: AnonymizerConfig(rewrite=Rewrite(max_repair_iterations=1)),
        EvaluateConfig(compute_detection_validity=True),
        lexicon=LEXICON,
        drops={"rewrite-pipeline": "three", "latent-entity-detection": "sky"},
        repairs="two",
        heals=False,
        missed=f"{VALUE}one works",
        missed_entity={"value": "works", "label": f"{LABEL}job", "reasoning": "a job"},
    ),
    Case(
        "rewrite_combined",
        lambda: AnonymizerConfig(rewrite=Rewrite(use_combined_graph=True)),
        lexicon=LEXICON,
        drops={"rewrite-combined": "two", "entity-coverage-judge": "three"},
    ),
]


@pytest.mark.parametrize("case", ROUTES, ids=[c.name for c in ROUTES])
def test_route_logs_carry_no_sentinel(
    case: Case, tmp_path: Path, captured: pytest.LogCaptureFixture, sentinel_script: None
) -> None:
    """run(), preview() and evaluate() of a route, with failed records, log no record id, value or label."""
    anonymizer = Anonymizer(artifact_path=tmp_path)
    with warnings.catch_warnings(record=True) as caught, scripted(case):
        warnings.simplefilter("always")
        result = anonymizer.run(config=case.config(), data=_data())
        anonymizer.preview(config=case.config(), data=_data(), num_records=3)
        anonymizer.evaluate(result, config=case.evaluate)

    assert result.failed_records, "the case should exercise a failed record"
    # The detected claims column holds entity values in the trace; none of them reaches a log line.
    assert _leaks(str(list(result.trace_dataframe[COL_DETECTED_CLAIMS])), (VALUE,))
    assert any(r.levelno == logging.DEBUG for r in captured.records)
    _assert_logs_clean(captured)
    _assert_warnings_clean(caught)


# --- a reply that cannot be parsed, through the real DataDesigner run ------------------------------------------------

_DETECTOR, _VALIDATOR, _AUGMENTER = "scripted-detector", "scripted-validator", "scripted-augmenter"
# An entities field that is not a list, so the augmenter's reply model cannot be built from it.
_UNPARSEABLE = f'```json\n{{"entities": "{VALUE}one works as {LABEL}person"}}\n```'
# The #483 fixture: JSON broken at context_after. Repair turns it into an item with a blank label, which makes the
# whole reply malformed.
_BROKEN_AT_CONTEXT_AFTER = (
    f'```json\n{{"entities": [{{"value": "{VALUE}one", "context_before": "", '
    f'"context_after". works", "label": "{LABEL}person"}}]}}\n```'
)
# One good item and one with a blank label: the whole reply is malformed and the good item is not kept.
_GOOD_AND_BLANK_LABEL = (
    f'{{"entities": [{{"value": "{VALUE}one", "label": "first_name"}}, {{"value": "{VALUE}two", "label": " "}}]}}'
)


@pytest.mark.parametrize(
    ("reply", "echoes_input"),
    [
        pytest.param(_UNPARSEABLE, True, id="entities-not-a-list"),
        pytest.param(_BROKEN_AT_CONTEXT_AFTER, False, id="broken-at-context-after"),
        pytest.param(_GOOD_AND_BLANK_LABEL, False, id="good-item-and-blank-label"),
    ],
)
@pytest.mark.parametrize(
    "loggers",
    [
        pytest.param(("anonymizer",), id="anonymizer"),
        pytest.param(("anonymizer", "data_designer"), id="with-data-designer"),
    ],
)
def test_unparseable_reply_logs_carry_no_sentinel(
    loggers: tuple[str, ...],
    reply: str,
    echoes_input: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    captured: pytest.LogCaptureFixture,
) -> None:
    script: dict[str, list[str]] = {
        _DETECTOR: ['{"entities": []}'],
        _AUGMENTER: [reply],
        _VALIDATOR: ['{"decisions": []}'],
    }
    calls: dict[str, int] = defaultdict(int)

    def create_model_client(model_config: ModelConfig, *args: Any, **kwargs: Any) -> ScriptedClient:
        return ScriptedClient(model_config.alias, script, calls)

    monkeypatch.setattr(client_factory, "create_model_client", create_model_client)
    selection = DetectionModelSelection(
        entity_detector=_DETECTOR,
        entity_validator=[_VALIDATOR],
        entity_augmenter=_AUGMENTER,
        latent_detector=_AUGMENTER,
    )
    adapter = NddAdapter(data_designer=DataDesigner(artifact_path=tmp_path, model_providers=[PROVIDER]))
    frame = pd.DataFrame({COL_TEXT: [RECORDS[0][1], "Nothing to see."], RECORD_ID_COLUMN: [RECORDS[0][0], "clean"]})
    result = EntityDetectionWorkflow(adapter=adapter).detect_and_validate_entities(
        frame,
        options=Detect(gliner_threshold=0.3).resolve(),
        context=detection_context([model(_DETECTOR), model(_VALIDATOR), model(_AUGMENTER)], selection),
    )

    assert [r.step for r in result.failed_records] == ["entity-detection"]
    # The augmenter's reply is malformed: one conversation and the default RunConfig's 5 restarts, then the record fails
    # at the augmentation column, and the reason echoes no input.
    assert calls[_AUGMENTER] == 6
    reason = str(result.failed_records[0].reason)
    assert "_augmented_entities" in reason and VALUE not in reason and LABEL not in reason
    _assert_logs_clean(captured, loggers=loggers)
    # DataDesigner's warning for a reply model that cannot be built is kept, with the echoed input replaced by a fixed
    # marker; a blank-label reply fails with a message that echoes nothing.
    marked = [
        r for r in captured.records if r.name.startswith("data_designer") and "input_value=<omitted>" in r.getMessage()
    ]
    assert len(marked) == int(echoes_input) and all(r.levelno == logging.WARNING for r in marked)


# --- a detector result the seam rejects --------------------------------------------------------------------------------


class _BadDetector:
    """A custom detector whose result cannot be placed: ``make`` builds it from the input frame."""

    def __init__(self, make: Callable[[pd.DataFrame], DetectorResult]) -> None:
        self._make = make

    def run(self, dataframe: pd.DataFrame, **_: object) -> DetectorResult:
        return self._make(dataframe)


def _span(**fields: Any) -> DetectedSpan:
    values: dict[str, Any] = {"start": 0, "end": 9, "label": f"{LABEL}person", "value": f"{VALUE}one", **fields}
    return DetectedSpan(**values)


def _first_id(frame: pd.DataFrame) -> str:
    return str(frame[RECORD_ID_COLUMN].iloc[0])


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda f: DetectorResult(rows=(DetectorRow(f"{RECORD_ID}zz"),)), id="unknown-id"),
        pytest.param(
            lambda f: DetectorResult(rows=(DetectorRow(_first_id(f)), DetectorRow(_first_id(f)))),
            id="repeated-id",
        ),
        pytest.param(
            lambda f: DetectorResult(rows=(DetectorRow(_first_id(f), spans=cast(Any, "x")),)),
            id="spans-not-a-sequence",
        ),
        pytest.param(
            lambda f: DetectorResult(rows=(DetectorRow(_first_id(f), spans=cast(Any, ("notaspan",))),)),
            id="span-not-a-detected-span",
        ),
        pytest.param(
            lambda f: DetectorResult(rows=(DetectorRow(_first_id(f), spans=(_span(value=5),)),)),
            id="non-text-value",
        ),
        pytest.param(
            lambda f: DetectorResult(rows=(DetectorRow(_first_id(f), spans=(_span(start=0.0),)),)),
            id="float-offset",
        ),
        pytest.param(
            lambda f: DetectorResult(rows=(DetectorRow(_first_id(f), spans=(_span(source=None),)),)),
            id="null-source",
        ),
        pytest.param(
            lambda f: DetectorResult(rows=(DetectorRow(_first_id(f), extra_values=((f"{VALUE}one", ""),)),)),
            id="unlabelled-extra",
        ),
        pytest.param(
            lambda f: DetectorResult(rows=(DetectorRow(_first_id(f), latent=cast(Any, ({"value": f"{VALUE}one"},))),)),
            id="latent-dict",
        ),
    ],
)
def test_rejected_detector_result_carries_no_sentinel(
    make: Callable[[pd.DataFrame], DetectorResult], tmp_path: Path, captured: pytest.LogCaptureFixture
) -> None:
    anonymizer = Anonymizer(artifact_path=tmp_path, detection_workflow=cast(Any, _BadDetector(make)))
    with pytest.raises(InvalidDetectorResultError) as raised:
        anonymizer.run(config=AnonymizerConfig(replace=Redact()), data=_data())

    _assert_logs_clean(captured)
    _assert_exception_clean(raised.value)


# --- model config YAML errors --------------------------------------------------------------------------------------

SECRET = "zqxsecret"


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(
            f"model_configs:\n  - alias: a\n    provider: p\n    api_key: {SECRET}\n   bad: [",
            id="yaml-error-elsewhere",
        ),
        pytest.param(
            f'model_configs:\n  - alias: a\n    provider: p\n    api_key: "{SECRET}\n',
            id="yaml-error-on-secret-line",
        ),
        pytest.param(
            f"model_configs:\n  - alias: a\n    provider: p\n    api_key: {SECRET}\n",
            id="invalid-model-config",
        ),
        pytest.param(f"model_configs: {SECRET}\n", id="wrong-type"),
    ],
)
def test_model_config_error_carries_no_secret(raw: str, captured: pytest.LogCaptureFixture) -> None:
    with pytest.raises(Exception) as raised:
        parse_model_configs(raw)

    _assert_logs_clean(captured, (SECRET,))
    _assert_exception_clean(raised.value, (SECRET,))


@pytest.mark.parametrize("token", [f"!{SECRET} x", f"*{SECRET}"], ids=["tag", "alias"])
@pytest.mark.parametrize("as_path", [True, False], ids=["path", "str-path"])
def test_model_config_file_error_carries_no_secret(
    token: str, as_path: bool, tmp_path: Path, captured: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(f"model_configs:\n  - alias: {token}\n    provider: p\n")
    with pytest.raises(ValueError) as raised:
        parse_model_configs(path if as_path else str(path))

    assert "models.yaml" in str(raised.value) and "line 2" in str(raised.value)
    _assert_logs_clean(captured, (SECRET,))
    _assert_exception_clean(raised.value, (SECRET,))


PROVIDER_ERRORS = {
    "tag": f"providers:\n  - name: !{SECRET} x\n",
    "alias": f"providers:\n  - name: *{SECRET}\n",
    "unterminated-quote-on-api-key": f'providers:\n  - name: p\n    endpoint: http://x.invalid\n    api_key: "{SECRET}\n',
    "invalid-entry": f"providers:\n  - name: p\n    api_key: {SECRET}\n",
}


@pytest.mark.parametrize("raw", list(PROVIDER_ERRORS.values()), ids=list(PROVIDER_ERRORS))
@pytest.mark.parametrize("route", ["string", "file"])
def test_model_provider_error_carries_no_secret(
    raw: str, route: str, tmp_path: Path, captured: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "providers.yaml"
    path.write_text(raw)
    with pytest.raises(ValueError) as raised:
        parse_model_providers(raw if route == "string" else path)

    _assert_logs_clean(captured, (SECRET,))
    _assert_exception_clean(raised.value, (SECRET,))


def test_duplicate_validator_aliases_are_the_allowed_named_exception(captured: pytest.LogCaptureFixture) -> None:
    """The CHANGELOG lets the duplicate validator alias warning name the configured aliases, and nothing else."""
    alias = f"{LABEL}alias"
    DetectionModelSelection(
        entity_detector=_DETECTOR,
        entity_validator=[alias, alias],
        entity_augmenter=_AUGMENTER,
        latent_detector=_AUGMENTER,
    )

    warning = [r for r in captured.records if r.name == "anonymizer.config.models" and r.levelno == logging.WARNING]
    assert len(warning) == 1 and alias in warning[0].getMessage()
    _assert_logs_clean(captured, (RECORD_ID, VALUE))
