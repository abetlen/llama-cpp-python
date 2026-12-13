import numpy as np
import pytest

from llama_cpp import LlamaState
from llama_cpp.llama_cache import LlamaRAMCache


def make_state(size):
    return LlamaState(
        input_ids=np.empty(0, dtype=np.intc),
        scores=np.empty((0, 0), dtype=np.single),
        n_tokens=0,
        llama_state=b"x" * size,
        llama_state_size=size,
        seed=42,
    )


@pytest.mark.parametrize("outlier_key", [(3,), (1,)])
def test_oversized_state_preserves_residents_and_lru_order(outlier_key):
    cache = LlamaRAMCache(capacity_bytes=8)
    first, second, third = (make_state(4) for _ in range(3))
    cache[(1,)] = first
    cache[(2,)] = second
    assert cache[(1,)] is first

    cache[outlier_key] = make_state(9)

    assert cache.cache_size == 8
    cache[(3,)] = third
    assert (2,) not in cache
    assert cache[(1,)] is first
    assert cache[(3,)] is third


def test_oversized_state_still_enforces_reduced_capacity():
    cache = LlamaRAMCache(capacity_bytes=8)
    cache[(1,)] = make_state(4)
    newest = make_state(4)
    cache[(2,)] = newest
    cache.capacity_bytes = 4

    cache[(3,)] = make_state(9)

    assert cache.cache_size == 4
    assert (1,) not in cache
    assert cache[(2,)] is newest
    assert (3,) not in cache


def test_exact_capacity_state_replaces_existing_state():
    cache = LlamaRAMCache(capacity_bytes=8)
    cache[(1,)] = make_state(4)
    cache[(2,)] = make_state(4)
    replacement = make_state(8)

    cache[(1,)] = replacement

    assert cache.cache_size == 8
    assert cache[(1,)] is replacement
    assert (2,) not in cache
