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


class MeasuredRAMCache(LlamaRAMCache):
    size_visits = 0

    @property
    def cache_size(self):
        self.size_visits += len(self.cache_state)
        return super().cache_size


@pytest.mark.parametrize("resident_count", [32, 64])
def test_bulk_eviction_inspects_only_linearly_many_states(resident_count):
    cache = MeasuredRAMCache(capacity_bytes=resident_count)
    state = make_state(1)
    for index in range(resident_count):
        cache[(index,)] = state
    cache.capacity_bytes = 1
    cache.size_visits = 0

    cache[(resident_count,)] = state

    assert list(cache.cache_state) == [(resident_count,)]
    assert cache.size_visits <= 3 * (resident_count + 1)


def test_bulk_eviction_preserves_access_and_replacement_order():
    cache = LlamaRAMCache(capacity_bytes=12)
    for index in range(3):
        cache[(index,)] = make_state(4)
    assert cache[(0,)].llama_state_size == 4
    replacement = make_state(8)

    cache[(1,)] = replacement

    assert list(cache.cache_state) == [(0,), (1,)]
    assert cache.cache_size == 12
    assert cache[(1,)] is replacement

    cache.capacity_bytes = 0
    cache[(3,)] = make_state(1)

    assert not cache.cache_state
    assert cache.cache_size == 0
