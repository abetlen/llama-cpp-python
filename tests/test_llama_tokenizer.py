from llama_cpp.llama_tokenizer import LlamaHFTokenizer


class _ByteLevelTokenizer:
    """One token per UTF-8 byte, decoded like a byte-level Hugging Face tokenizer:
    an incomplete multi-byte character at the end decodes to U+FFFD."""

    def encode(self, text, add_special_tokens=True):
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens=False):
        return bytes(ids).decode("utf-8", errors="replace")


def test_hf_tokenizer_incremental_detokenize_keeps_split_characters():
    tokenizer = LlamaHFTokenizer(_ByteLevelTokenizer())
    text = "مرحبا 👋 world"
    tokens = tokenizer.tokenize(text.encode("utf-8"), add_bos=False)

    streamed = b"".join(
        tokenizer.detokenize([token], prev_tokens=tokens[:i])
        for i, token in enumerate(tokens)
    )

    assert streamed.decode("utf-8") == text
