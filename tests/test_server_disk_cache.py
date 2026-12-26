import shutil
from pathlib import Path

import numpy as np
import pytest

import llama_cpp
from llama_cpp.server.model import LlamaProxy
from llama_cpp.server.settings import ModelSettings


def make_state(tokens, data):
    return llama_cpp.LlamaState(
        input_ids=np.array(tokens, dtype=np.intc),
        scores=np.empty((0, 0), dtype=np.single),
        n_tokens=len(tokens),
        llama_state=data,
        llama_state_size=len(data),
        seed=42,
    )


def test_disk_cache_namespace_preserves_legacy_entries(tmp_path):
    legacy = llama_cpp.LlamaDiskCache(str(tmp_path))
    scoped = llama_cpp.LlamaDiskCache(str(tmp_path), namespace="model")
    tokens = (1, 10)
    legacy[tokens] = make_state(tokens, b"legacy")
    assert tokens in legacy.cache
    assert tokens not in scoped
    scoped[tokens] = make_state(tokens, b"scoped")

    assert legacy[tokens].llama_state == b"legacy"
    assert scoped[tokens + (20,)].llama_state == b"scoped"
    assert (2, 10) not in scoped


def test_disk_cache_namespaces_share_the_capacity_limit(tmp_path):
    capacity = 160 * 1024
    first = llama_cpp.LlamaDiskCache(str(tmp_path), capacity, namespace="first")
    second = llama_cpp.LlamaDiskCache(str(tmp_path), capacity, namespace="second")
    tokens = (1, 10)
    state = make_state(tokens, b"x" * (96 * 1024))
    first[tokens] = state
    assert tokens in first
    second[tokens] = state
    assert tokens in second
    assert tokens not in first
    assert second.cache_size <= capacity


def test_disk_cache_isolated_across_model_switches(tmp_path, monkeypatch):
    vocab = Path("vendor/llama.cpp/models/ggml-vocab-llama-spm.gguf")
    for name in ("first", "second"):
        shutil.copyfile(vocab, tmp_path / f"{name}.gguf")
    monkeypatch.chdir(tmp_path)
    proxy = LlamaProxy(
        [
            ModelSettings(
                model=f"{name}.gguf",
                model_alias=name,
                vocab_only=True,
                n_ctx=32,
                cache=True,
                cache_type="disk",
                verbose=False,
            )
            for name in ("first", "second")
        ]
    )
    tokens = [1, 10]
    state = make_state(tokens, b"first model")
    try:
        proxy("first").cache[tokens] = state
        # A shared BOS token alone is enough to select a cached prefix.
        with pytest.raises(KeyError):
            proxy("second").cache[[1, 20]]
        assert proxy("first").cache[tokens].llama_state == state.llama_state
    finally:
        proxy.free()
