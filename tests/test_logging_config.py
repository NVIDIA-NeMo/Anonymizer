# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import sys
from unittest.mock import Mock

import pytest

from anonymizer.logging import LoggingConfig, _EchoedInputFilter, configure_logging


@pytest.mark.parametrize(
    "preset, expected_anonymizer, expected_dd",
    [
        ("default", "INFO", "WARNING"),
        ("verbose", "INFO", "INFO"),
        ("debug", "DEBUG", "INFO"),
    ],
)
def test_preset_levels(preset: str, expected_anonymizer: str, expected_dd: str) -> None:
    config = getattr(LoggingConfig, preset)()
    assert config.anonymizer_level == expected_anonymizer
    assert config.data_designer_level == expected_dd


@pytest.mark.parametrize(
    "preset, expected_anonymizer, expected_dd",
    [
        ("default", logging.INFO, logging.WARNING),
        ("verbose", logging.INFO, logging.INFO),
        ("debug", logging.DEBUG, logging.INFO),
    ],
)
def test_configure_logging_sets_levels(preset: str, expected_anonymizer: int, expected_dd: int) -> None:
    configure_logging(getattr(LoggingConfig, preset)())
    assert logging.getLogger("anonymizer").level == expected_anonymizer
    assert logging.getLogger("data_designer").level == expected_dd


def test_no_args_uses_default() -> None:
    configure_logging()
    assert logging.getLogger("anonymizer").level == logging.INFO
    assert logging.getLogger("data_designer").level == logging.WARNING


def test_verbose_bool_backward_compat() -> None:
    configure_logging(verbose=True)
    assert logging.getLogger("data_designer").level == logging.INFO


def test_enabled_false_clears_active_config() -> None:
    """configure_logging(enabled=False) must not leave stale config for reapply_log_levels."""
    from anonymizer import logging as _logging_mod

    configure_logging(LoggingConfig.debug())
    assert _logging_mod._active_config is not None

    configure_logging(enabled=False)
    assert _logging_mod._active_config is None


def test_user_config_survives_anonymizer_init() -> None:
    """configure_logging() before Anonymizer() should not be overwritten."""
    from anonymizer.interface.anonymizer import Anonymizer

    configure_logging(LoggingConfig.debug())
    Anonymizer(detection_workflow=Mock(), replace_runner=Mock())
    assert logging.getLogger("anonymizer").level == logging.DEBUG


def test_echoed_input_filter_keeps_the_record_and_replaces_only_the_input() -> None:
    """The filter keys on pydantic's ``input_value=`` field, in any sentence and in a logged traceback."""
    message = "Any wording: 1 validation error [type=missing, input_value={'value': 'secret'}, input_type=dict] tail"
    try:
        raise ValueError("boom [type=x, input_value='secret2', input_type=str]")
    except ValueError:
        exc_info = sys.exc_info()
    record = logging.LogRecord("data_designer.x", logging.WARNING, __file__, 1, "%s", (message,), exc_info)

    assert _EchoedInputFilter().filter(record) is True
    text = logging.Formatter("%(message)s").format(record)
    assert "secret" not in text
    assert "Any wording: 1 validation error [type=missing, input_value=<omitted>, input_type=dict] tail" in text
    assert "input_value=<omitted>, input_type=str" in text


def test_echoed_input_filter_replaces_an_input_that_contains_the_input_type_marker() -> None:
    message = "x [type=missing, input_value={'a': 'SECRET1, input_type=str] SECRETTAIL'}, input_type=dict] tail"
    record = logging.LogRecord("data_designer.x", logging.WARNING, __file__, 1, message, None, None)

    _EchoedInputFilter().filter(record)
    assert record.getMessage() == "x [type=missing, input_value=<omitted>, input_type=dict] tail"
