import gc
import subprocess
import sys
import textwrap

import pytest

from llama_cpp import Llama
import llama_cpp.llama_cpp as native
from llama_cpp.llama_tokenizer import LlamaTokenizer


MODEL = "./vendor/llama.cpp/models/ggml-vocab-llama-spm.gguf"


def test_tokenizer_with_caller_owned_model():
    llama = Llama(model_path=MODEL, vocab_only=True, verbose=False)
    try:
        tokenizer = LlamaTokenizer(llama)
        assert tokenizer.encode("Hello World") == [1, 15043, 2787]
        del tokenizer
        gc.collect()
        assert llama.tokenize(b"Hello World") == [1, 15043, 2787]
    finally:
        llama.close()


@pytest.mark.parametrize("subclass", [False, True])
def test_tokenizer_from_file_remains_usable(subclass):
    # A lifetime regression can crash native tokenization, so isolate the process.
    script = textwrap.dedent("""
        import gc
        import sys
        from llama_cpp.llama_tokenizer import LlamaTokenizer

        class DerivedTokenizer(LlamaTokenizer):
            pass

        tokenizer_class = DerivedTokenizer if sys.argv[2] == "True" else LlamaTokenizer
        for _ in range(2):
            tokenizer = tokenizer_class.from_ggml_file(sys.argv[1])
            gc.collect()
            assert type(tokenizer) is tokenizer_class
            assert tokenizer.tokenize(b"Hello World") == [1, 15043, 2787]
            assert tokenizer.encode("Hello World") == [1, 15043, 2787]
            assert tokenizer.encode("Hello World", add_bos=False) == [15043, 2787]
            assert tokenizer.detokenize([1, 15043, 2787]) == b"Hello World"
            assert tokenizer.decode([1, 15043, 2787]) == "Hello World"
            assert tokenizer.tokenize(b"</s>", special=True) == [1, 2]
            assert tokenizer.detokenize([2], special=True) == b"</s>"
            del tokenizer
            gc.collect()
        """)
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, MODEL, str(subclass)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_tokenizer_from_file_releases_its_model(monkeypatch):
    gc.collect()
    free_model = native.llama_model_free
    freed = []

    def record_free(model):
        freed.append(True)
        free_model(model)

    monkeypatch.setattr(native, "llama_model_free", record_free)
    tokenizer = LlamaTokenizer.from_ggml_file(MODEL)
    gc.collect()
    assert not freed
    assert tokenizer.encode("Hello World") == [1, 15043, 2787]
    del tokenizer
    gc.collect()
    assert len(freed) == 1
