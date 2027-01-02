import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llama_cpp._utils import suppress_stdout_stderr


def test_failed_redirect_restores_first_stream():
    scope = suppress_stdout_stderr(disable=False)
    stdout = SimpleNamespace(_original_stdstream_copy=7)
    scope.sys = SimpleNamespace(stdout=stdout, stderr=object())
    scope.os = Mock()
    scope.os.dup.side_effect = [10, OSError("cannot duplicate stderr")]

    with pytest.raises(OSError, match="cannot duplicate stderr"):
        with scope:
            pytest.fail("redirect unexpectedly succeeded")

    assert scope.sys.stdout is stdout
    assert stdout._original_stdstream_copy == 7
    scope.os.dup2.assert_called_with(10, 1)
    scope.os.close.assert_called_once_with(10)


def test_overlapping_output_suppression():
    # A broken restore must not redirect pytest's own file descriptors.
    result = subprocess.run(
        [sys.executable, __file__],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert "hidden" not in result.stdout + result.stderr
    assert "python stdout\nnative stdout\n" in result.stdout
    assert "python stderr\nnative stderr\n" in result.stderr


def _overlap():
    entered = Event()
    first_exited = Event()

    def second():
        with suppress_stdout_stderr(disable=False):
            entered.set()
            assert first_exited.wait(5)
            print("hidden", flush=True)
            os.write(2, b"hidden\n")
            raise ValueError("leave the last scope through an exception")

    with ThreadPoolExecutor(max_workers=1) as pool:
        with suppress_stdout_stderr(disable=False):
            future = pool.submit(second)
            assert entered.wait(5)
        first_exited.set()
        with pytest.raises(ValueError, match="leave the last scope"):
            future.result()

    print("python stdout", flush=True)
    print("python stderr", file=sys.stderr, flush=True)
    os.write(1, b"native stdout\n")
    os.write(2, b"native stderr\n")


if __name__ == "__main__":
    _overlap()
