from unittest.mock import patch

import pytest

pytest.importorskip("pydantic_settings")

from llama_cpp.server.model import LlamaProxy
from llama_cpp.server.settings import ModelSettings


def test_string_override_preserves_delimiters():
    settings = ModelSettings(
        model="test.gguf",
        kv_overrides=["general.name=str:a:b=c", "llama.context_length=int:2048"],
    )
    with patch("llama_cpp.Llama") as load:
        LlamaProxy.load_llama_from_model_settings(settings)
    assert load.call_args.kwargs["kv_overrides"] == {
        "general.name": "a:b=c",
        "llama.context_length": 2048,
    }
