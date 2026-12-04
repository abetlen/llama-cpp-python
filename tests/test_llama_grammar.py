import llama_cpp
import json
import ctypes
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def grammar_accepts():
    # Reuse the vocabulary-only model used by the tokenization tests.
    model_path = (
        Path(__file__).resolve().parents[1]
        / "vendor/llama.cpp/models/ggml-vocab-llama-spm.gguf"
    )
    params = llama_cpp.llama_model_default_params()
    params.vocab_only = True
    model = llama_cpp.llama_model_load_from_file(str(model_path).encode(), params)
    assert model
    try:
        vocab = llama_cpp.llama_model_get_vocab(model)
        pieces = {}
        buf = ctypes.create_string_buffer(128)
        for token in range(llama_cpp.llama_vocab_n_tokens(vocab)):
            size = llama_cpp.llama_token_to_piece(vocab, token, buf, len(buf), 0, True)
            if size == 1:
                pieces[buf.raw[:1]] = token

        def accepts(schema, text):
            grammar = llama_cpp.LlamaGrammar.from_json_schema(json.dumps(schema))
            sampler = llama_cpp.llama_sampler_init_grammar(
                vocab, grammar._grammar.encode(), b"root"
            )
            assert sampler
            try:
                tokens = [pieces[bytes([byte])] for byte in text.encode()]
                tokens.append(llama_cpp.llama_vocab_eos(vocab))
                for token in tokens:
                    data = (llama_cpp.llama_token_data * 1)(
                        llama_cpp.llama_token_data(token, 0.0, 0.0)
                    )
                    candidates = llama_cpp.llama_token_data_array(data, 1, -1, False)
                    llama_cpp.llama_sampler_apply(sampler, ctypes.byref(candidates))
                    if data[0].logit == float("-inf"):
                        return False
                    llama_cpp.llama_sampler_accept(sampler, token)
                return True
            finally:
                llama_cpp.llama_sampler_free(sampler)

        yield accepts
    finally:
        llama_cpp.llama_model_free(model)


@pytest.mark.parametrize("property_name", ["*", "fixed"])
@pytest.mark.parametrize("additional", [False, True, {}, {"type": "boolean"}])
def test_required_property_with_additional_properties(
    grammar_accepts, property_name, additional
):
    schema = {
        "type": "object",
        "properties": {property_name: {"type": "integer"}},
        "required": [property_name],
        "additionalProperties": additional,
    }
    extra_value = True if additional == {"type": "boolean"} else {}
    assert not grammar_accepts(schema, json.dumps({"other": extra_value}))
    assert grammar_accepts(schema, json.dumps({property_name: 1}))
    assert not grammar_accepts(schema, "{}")
    assert not grammar_accepts(schema, json.dumps({property_name: {}}))

    assert grammar_accepts(
        schema,
        json.dumps({property_name: 1, "other": extra_value, "more": extra_value}),
    ) == (additional is not False)
    if additional == {"type": "boolean"}:
        assert not grammar_accepts(schema, json.dumps({property_name: 1, "other": 42}))


@pytest.mark.parametrize("property_name", ["*", "fixed"])
def test_optional_property_without_additional_properties(
    grammar_accepts, property_name
):
    schema = {
        "type": "object",
        "properties": {property_name: {"type": "integer"}, "tail": {"type": "boolean"}},
        "additionalProperties": False,
    }
    assert grammar_accepts(schema, "{}")
    assert grammar_accepts(schema, json.dumps({property_name: 1}))
    assert grammar_accepts(schema, '{"tail":true}')
    assert grammar_accepts(schema, json.dumps({property_name: 1, "tail": True}))
    assert not grammar_accepts(schema, json.dumps({property_name: "wrong"}))

    assert not grammar_accepts(schema, '{"other":true}')
    key = json.dumps(property_name)
    assert not grammar_accepts(schema, f"{{{key}:1,{key}:2}}")


def test_optional_literal_star_property_in_allof(grammar_accepts):
    schema = {"allOf": [{"anyOf": [{"properties": {"*": {"type": "integer"}}}]}]}
    assert grammar_accepts(schema, "{}")
    assert grammar_accepts(schema, '{"*":1}')
    assert not grammar_accepts(schema, '{"*":1,"*":2}')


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
