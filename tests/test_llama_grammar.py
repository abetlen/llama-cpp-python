import llama_cpp
import json
import ctypes
import math

import pytest

from llama_cpp.llama_grammar import JSON_GBNF

tree = """
leaf ::= "."
node ::= leaf | "(" node node ")"
root ::= node
"""


def test_grammar_from_string():
    grammar = llama_cpp.LlamaGrammar.from_string(tree)
    # assert grammar._n_rules == 3
    # assert grammar._start_rule_index == 2
    # assert grammar.grammar is not None


def test_composed_pydantic_grammar():
    """
    from pydantic import BaseModel

    class A(BaseModel):
        a: int

    class B(BaseModel):
        a: A
        b: int
    """

    # This schema corresponds to the grammar in the comment above.
    # We don't use the pydantic models directly to avoid the dependency.
    schema = {
        "$defs": {
            "A": {
                "properties": {"a": {"title": "A", "type": "integer"}},
                "required": ["a"],
                "title": "A",
                "type": "object",
            }
        },
        "properties": {
            "a": {"$ref": "#/$defs/A"},
            "b": {"title": "B", "type": "integer"},
        },
        "required": ["a", "b"],
        "title": "B",
        "type": "object",
    }

    grammar = llama_cpp.LlamaGrammar.from_json_schema(json.dumps(schema))

    # assert grammar.grammar is not None


def test_grammar_anyof():
    sch = {
        "properties": {
            "temperature": {
                "description": "The temperature mentioned",
                "type": "number",
            },
            "unit": {
                "anyOf": [
                    {
                        "description": "Unit for temperature",
                        "enum": ["celsius", "fahrenheit"],
                        "type": "string",
                    },
                    {"type": "null"},
                ],
            },
        },
        "type": "object",
    }

    grammar = llama_cpp.LlamaGrammar.from_json_schema(json.dumps(sch))

    # assert grammar.grammar is not None


@pytest.fixture(scope="module")
def grammar_vocab():
    model = llama_cpp.Llama(
        model_path="vendor/llama.cpp/models/ggml-vocab-llama-spm.gguf",
        vocab_only=True,
        verbose=False,
    )
    try:
        vocab = model._model.vocab
        byte_tokens = {
            llama_cpp.llama_vocab_get_text(vocab, token): token
            for token in range(model.n_vocab())
        }
        yield vocab, byte_tokens, model.token_eos()
    finally:
        model.close()


def grammar_accepts(grammar_vocab, grammar, document):
    vocab, byte_tokens, eos = grammar_vocab
    sampler = llama_cpp.llama_sampler_init_grammar(
        vocab, grammar._grammar.encode(), b"root"
    )
    assert sampler
    try:
        # Byte tokens avoid tokenizer whitespace insertion and token merging.
        tokens = [byte_tokens[f"<0x{byte:02X}>".encode()] for byte in document.encode()]
        for token in tokens + [eos]:
            data = (llama_cpp.llama_token_data * 1)(
                llama_cpp.llama_token_data(token, 0.0, 0.0)
            )
            candidates = llama_cpp.llama_token_data_array(data, 1, -1, False)
            llama_cpp.llama_sampler_apply(sampler, ctypes.byref(candidates))
            if not math.isfinite(data[0].logit):
                return False
            llama_cpp.llama_sampler_accept(sampler, token)
        return True
    finally:
        llama_cpp.llama_sampler_free(sampler)


def number_grammar(kind, number):
    if kind == "json":
        return llama_cpp.LlamaGrammar.from_string(JSON_GBNF), '{"n":' + number + "}"
    schema = {"type": "number"}
    document = number
    if kind == "property":
        schema = {
            "type": "object",
            "properties": {"n": schema},
            "required": ["n"],
            "additionalProperties": False,
        }
        document = '{"n":' + number + "}"
    elif kind == "array":
        schema = {"type": "array"}
        document = "[" + number + "]"
    return llama_cpp.LlamaGrammar.from_json_schema(json.dumps(schema)), document


@pytest.mark.parametrize("kind", ["json", "number", "property", "array"])
@pytest.mark.parametrize(
    "number",
    [
        "1e10",
        "1e100",
        "1E+10",
        "-1.25e-10",
        "1e01",
        "1e00",
        "1e010",
        "0.1e0000000000000000",
        "1e1",
        "1e+12",
        "1e-3",
        "123",
        "-0",
        "1.25",
    ],
)
def test_json_number_exponents(grammar_vocab, kind, number):
    grammar, document = number_grammar(kind, number)
    json.loads(document)
    assert grammar_accepts(grammar_vocab, grammar, document)


@pytest.mark.parametrize("kind", ["json", "number", "property", "array"])
@pytest.mark.parametrize(
    "number", ["1e", "1e+", "1e-", "1e1.0", "1e--1", "01e1", "+1e1", "1e 1"]
)
def test_json_number_rejects_invalid_exponents(grammar_vocab, kind, number):
    grammar, document = number_grammar(kind, number)
    with pytest.raises(json.JSONDecodeError):
        json.loads(document)
    assert not grammar_accepts(grammar_vocab, grammar, document)


@pytest.mark.parametrize("kind", ["json", "number", "property", "array"])
@pytest.mark.parametrize("exponent", ["0" * 17, "1" * 17])
def test_json_number_preserves_exponent_length_limit(grammar_vocab, kind, exponent):
    grammar, document = number_grammar(kind, "1e" + exponent)
    json.loads(document)
    assert not grammar_accepts(grammar_vocab, grammar, document)
