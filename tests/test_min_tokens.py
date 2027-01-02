from contextlib import closing

import numpy as np
import pytest

import llama_cpp
from llama_cpp.server.app import prepare_request_resources
from llama_cpp.server.types import CreateChatCompletionRequest, CreateCompletionRequest


def test_min_tokens_masks_all_model_end_tokens_until_the_limit():
    path = "./vendor/llama.cpp/models/ggml-vocab-phi-3.gguf"
    with closing(llama_cpp.Llama(path, vocab_only=True, verbose=False)) as model:
        end_tokens = [
            token
            for token in range(model.n_vocab())
            if llama_cpp.llama_vocab_is_eog(model._model.vocab, token)
        ]
        assert len(end_tokens) > 1

        for request in (
            CreateCompletionRequest(prompt="Hello", min_tokens=2),
            CreateChatCompletionRequest(
                messages=[{"role": "user", "content": "Hello"}], min_tokens=2
            ),
        ):
            kwargs = {}
            prepare_request_resources(request, lambda _: model, None, kwargs)
            process = kwargs["logits_processor"]
            for generated in range(3):
                tokens = np.arange(4 + generated, dtype=np.intc)
                scores = process(tokens, np.zeros(model.n_vocab(), dtype=np.single))
                masked = np.flatnonzero(np.isneginf(scores))
                np.testing.assert_array_equal(
                    masked, end_tokens if generated < 2 else []
                )


@pytest.mark.parametrize("eos, expected", [(0, [0]), (-1, [])])
def test_min_tokens_with_single_eos(eos, expected):
    process = llama_cpp.MinTokensLogitsProcessor(min_tokens=1, token_eos=eos)
    scores = process(np.array([1], dtype=np.intc), np.zeros(4, dtype=np.single))
    np.testing.assert_array_equal(np.flatnonzero(np.isneginf(scores)), expected)
