import sys
import ctypes
import logging

import llama_cpp

# enum ggml_log_level in ggml/include/ggml.h
GGML_LOG_LEVEL_TO_LOGGING_LEVEL = {
    0: logging.CRITICAL,
    1: logging.DEBUG,
    2: logging.INFO,
    3: logging.WARNING,
    4: logging.ERROR,
}
GGML_LOG_LEVEL_CONT = 5

logger = logging.getLogger("llama-cpp-python")

_last_log_level = GGML_LOG_LEVEL_TO_LOGGING_LEVEL[0]


# typedef void (*ggml_log_callback)(enum ggml_log_level level, const char * text, void * user_data);
@llama_cpp.llama_log_callback
def llama_log_callback(
    level: int,
    text: bytes,
    user_data: ctypes.c_void_p,
):
    global _last_log_level
    if level != GGML_LOG_LEVEL_CONT:
        _last_log_level = GGML_LOG_LEVEL_TO_LOGGING_LEVEL[level]
    if logger.level <= _last_log_level:
        print(text.decode("utf-8"), end="", flush=True, file=sys.stderr)


llama_cpp.llama_log_set(llama_log_callback, ctypes.c_void_p(0))


def set_verbose(verbose: bool):
    logger.setLevel(logging.DEBUG if verbose else logging.ERROR)
