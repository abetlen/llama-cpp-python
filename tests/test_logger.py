import ctypes
import logging

import pytest

import llama_cpp
from llama_cpp import _logger


@pytest.mark.parametrize(
    "threshold, expected",
    [
        (logging.DEBUG, "debug.\ninfo.\nwarning.\nerror.\n"),
        (logging.INFO, "info.\nwarning.\nerror.\n"),
        (logging.WARNING, "warning.\nerror.\n"),
        (logging.ERROR, "error.\n"),
    ],
)
def test_ggml_log_levels_and_continuations(threshold, expected, monkeypatch, capsys):
    monkeypatch.setattr(_logger, "logger", logging.Logger("test", threshold))
    monkeypatch.setattr(_logger, "_last_log_level", logging.CRITICAL)
    callback = llama_cpp.llama_log_callback()
    data = ctypes.c_void_p()
    llama_cpp.llama_log_get(ctypes.byref(callback), ctypes.byref(data))
    assert callback

    # ggml.h defines DEBUG through ERROR as 1..4 and CONT as 5.
    for level, message in enumerate((b"debug", b"info", b"warning", b"error"), 1):
        callback(level, message, data)
        callback(5, b".", data)
        callback(5, b"\n", data)

    assert capsys.readouterr().err == expected
