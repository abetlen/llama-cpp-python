from contextlib import closing

import pytest

import llama_cpp


def _capture_prompts(model, monkeypatch):
    prompts = []

    def generate(tokens, **kwargs):
        prompts.append(list(tokens))
        yield model.token_eos()

    monkeypatch.setattr(model, "generate", generate)
    return prompts


@pytest.mark.parametrize("vocab", ["starcoder", "deepseek-coder"])
@pytest.mark.parametrize("spm", [False, True])
def test_infill_uses_vocabulary_markers(vocab, spm, monkeypatch):
    path = f"./vendor/llama.cpp/models/ggml-vocab-{vocab}.gguf"
    with closing(
        llama_cpp.Llama(path, vocab_only=True, verbose=False, spm_infill=spm)
    ) as model:
        prompts = _capture_prompts(model, monkeypatch)
        native = model._model
        bos = [model.token_bos()] if native.add_bos_token() else []
        suffix = "\n    # 结束"
        right = [native.token_suffix()] + model.tokenize(suffix.encode(), add_bos=False)
        for prompt in ("π = ", "", [42]):
            tokens = (
                model.tokenize(prompt.encode(), add_bos=False)
                if isinstance(prompt, str)
                else prompt
            )
            left = [native.token_prefix()] + tokens
            expected = (
                bos + (right + left if spm else left + right) + [native.token_middle()]
            )
            result = model.create_completion(prompt, suffix=suffix)
            assert prompts[-1] == expected
            assert result["choices"][0]["text"] == ""
            assert result["usage"]["completion_tokens"] == 0


@pytest.mark.parametrize("vocab", ["llama-spm", "deepseek-coder"])
def test_suffix_without_a_complete_marker_set_is_output_only(vocab, monkeypatch):
    path = f"./vendor/llama.cpp/models/ggml-vocab-{vocab}.gguf"
    with closing(llama_cpp.Llama(path, vocab_only=True, verbose=False)) as model:
        if vocab == "deepseek-coder":
            monkeypatch.setattr(model._model, "token_middle", lambda: -1)
        prompts = _capture_prompts(model, monkeypatch)
        suffix = " 你好\n"
        for prompt in ("Hello", [42], ""):
            plain = model.create_completion(prompt)
            result = model.create_completion(prompt, suffix=suffix)
            chunks = list(model.create_completion(prompt, suffix=suffix, stream=True))
            assert prompts[-3] == prompts[-2] == prompts[-1]
            assert result["usage"]["prompt_tokens"] == plain["usage"]["prompt_tokens"]
            assert result["usage"]["completion_tokens"] == 0
            assert result["choices"][0]["text"] == suffix
            assert [
                (c["choices"][0]["text"], c["choices"][0]["finish_reason"])
                for c in chunks
            ] == [(suffix, None), ("", "stop")]


def test_suffix_without_infill_needs_a_nonempty_model_input(monkeypatch):
    path = "./vendor/llama.cpp/models/ggml-vocab-qwen2.gguf"
    with closing(llama_cpp.Llama(path, vocab_only=True, verbose=False)) as model:
        prompts = _capture_prompts(model, monkeypatch)
        with pytest.raises(ValueError, match="empty prompt"):
            model.create_completion("", suffix="suffix")
        assert not prompts
