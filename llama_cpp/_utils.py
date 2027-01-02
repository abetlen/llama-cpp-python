import os
import sys
from contextlib import ExitStack
from threading import RLock

from typing import Any, Dict, TextIO

# Avoid "LookupError: unknown encoding: ascii" when open() called in a destructor
outnull_file = open(os.devnull, "w")
errnull_file = open(os.devnull, "w")

STDOUT_FILENO = 1
STDERR_FILENO = 2


class suppress_stdout_stderr(object):
    # NOTE: these must be "saved" here to avoid exceptions when using
    #       this context manager inside of a __del__ method
    sys = sys
    os = os

    # Both the Python streams and the file descriptors are process-wide.
    # Hold the lock only while entering or leaving, never across user code.
    _lock = RLock()
    _active = 0
    _restore = ExitStack()

    def __init__(self, disable: bool = True):
        self.disable = disable

    def __enter__(self):
        if self.disable:
            return self

        with self._lock:
            __class__._active += 1
            if self._active == 1:
                try:
                    self._redirect("stdout", STDOUT_FILENO, outnull_file)
                    self._redirect("stderr", STDERR_FILENO, errnull_file)
                except BaseException:
                    self.__exit__(None, None, None)
                    raise
        return self

    def _redirect(self, name: str, fd: int, null: TextIO) -> None:
        stream = getattr(self.sys, name)
        saved_fd = self.os.dup(fd)
        self._restore.callback(self.os.close, saved_fd)

        # In Jupyter notebooks, ipykernel replaces sys.stdout/stderr with
        # OutStream objects that hold their own copy of the original fd in
        # _original_stdstream_copy. This bypasses our dup2 redirect, so we
        # need to point that copy at the real fd temporarily.
        # https://github.com/ipython/ipykernel/blob/912923542d55e6c80c0e7c1f94c648b52a225011/ipykernel/iostream.py#L618-L622
        original = getattr(stream, "_original_stdstream_copy", None)
        if original is not None:
            self._restore.callback(
                setattr, stream, "_original_stdstream_copy", original
            )
            stream._original_stdstream_copy = fd

        self.os.dup2(null.fileno(), fd)
        self._restore.callback(self.os.dup2, saved_fd, fd)
        self._restore.callback(setattr, self.sys, name, stream)
        setattr(self.sys, name, null)

    def __exit__(self, *_):
        if self.disable:
            return

        with self._lock:
            try:
                if self._active == 1:
                    self._restore.close()
            finally:
                __class__._active -= 1


class MetaSingleton(type):
    """
    Metaclass for implementing the Singleton pattern.
    """

    _instances: Dict[type, Any] = {}

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        if cls not in cls._instances:
            cls._instances[cls] = super(MetaSingleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]


class Singleton(object, metaclass=MetaSingleton):
    """
    Base class for implementing the Singleton pattern.
    """

    def __init__(self):
        super(Singleton, self).__init__()
