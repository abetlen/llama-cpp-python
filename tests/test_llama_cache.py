from unittest.mock import patch

import numpy as np
import pytest

from llama_cpp import Llama, LlamaState
from llama_cpp.llama_cache import LlamaDiskCache, LlamaRAMCache


@pytest.fixture(params=["ram", "disk"])
def cache(request, tmp_path):
    if request.param == "ram":
        yield LlamaRAMCache()
    else:
        instance = LlamaDiskCache(str(tmp_path / "cache"))
        try:
            yield instance
        finally:
            instance.cache.close()


def _state(tokens, seed):
    return LlamaState(
        input_ids=np.array(tokens, dtype=np.intc),
        scores=np.empty((0, 0), dtype=np.single),
        n_tokens=len(tokens),
        llama_state=b"state",
        llama_state_size=5,
        seed=seed,
    )


@pytest.mark.parametrize("request_length", [2, 3])
def test_complete_prefix_avoids_remaining_comparisons(cache, request_length):
    keys = [(1, 2, 0), (1, 2, 1), (1, 2, 2)]
    for seed, key in enumerate(keys):
        cache[key] = _state(key, seed)
    first = next(
        iter(cache.cache_state)
        if isinstance(cache, LlamaRAMCache)
        else cache.cache.iterkeys()
    )
    query = first[:request_length]
    with patch.object(
        Llama, "longest_token_prefix", wraps=Llama.longest_token_prefix
    ) as compare:
        assert cache[query].seed == keys.index(first)
    assert compare.call_count == 1


@pytest.mark.parametrize(
    "query,expected",
    [((1, 2, 9), 1), ((1, 9), 0), ((9,), None), ((), None)],
)
def test_partial_matches_and_misses_preserve_selection(cache, query, expected):
    keys = [(1, 0), (1, 2, 3), (2, 0)]
    for seed, key in enumerate(keys):
        cache[key] = _state(key, seed)
    if expected is None:
        with pytest.raises(KeyError):
            cache[query]
        assert query not in cache
    else:
        assert cache[query].seed == expected
        assert query in cache


def test_ram_complete_prefix_hit_updates_recency():
    cache = LlamaRAMCache(capacity_bytes=10)
    first, second, third = (1, 2, 0), (2, 0), (3, 0)
    for seed, key in enumerate((first, second)):
        cache[key] = _state(key, seed)
    assert cache[(1, 2)].seed == 0
    cache[third] = _state(third, 2)
    assert list(cache.cache_state) == [first, third]
