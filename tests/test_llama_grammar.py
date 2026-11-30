import llama_cpp
import json
import ctypes
import math

import pytest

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
        token_ids = {
            llama_cpp.llama_vocab_get_text(vocab, i): i
            for i in range(llama_cpp.llama_vocab_n_tokens(vocab))
        }
        byte_tokens = [token_ids[f"<0x{i:02X}>".encode()] for i in range(256)]
        yield model, byte_tokens
    finally:
        model.close()


def _grammar_accepts(grammar_vocab, schema, text):
    model, byte_tokens = grammar_vocab
    grammar = llama_cpp.LlamaGrammar.from_json_schema(json.dumps(schema))
    sampler = llama_cpp.llama_sampler_init_grammar(
        model._model.vocab, grammar._grammar.encode(), b"root"
    )
    assert sampler
    try:
        tokens = [byte_tokens[b] for b in text.encode()] + [model.token_eos()]
        for token in tokens:
            data = (llama_cpp.llama_token_data * 1)(
                llama_cpp.llama_token_data(token, 0.0, 0.0)
            )
            candidates = llama_cpp.llama_token_data_array(
                data=data, size=1, selected=-1, sorted=False
            )
            llama_cpp.llama_sampler_apply(sampler, ctypes.byref(candidates))
            if not math.isfinite(data[0].logit):
                return False
            llama_cpp.llama_sampler_accept(sampler, token)
        return True
    finally:
        llama_cpp.llama_sampler_free(sampler)


@pytest.mark.parametrize("schema_format", ["time", "date-time"])
@pytest.mark.parametrize(
    "fraction",
    ["", ".0", ".12", ".123", ".1234", ".123456", ".123456789", "." + "0" * 32 + "1"],
)
@pytest.mark.parametrize("offset", ["Z", "+05:30", "-00:00"])
def test_schema_time_fractional_seconds(grammar_vocab, schema_format, fraction, offset):
    value = "12:34:56" + fraction + offset
    if schema_format == "date-time":
        value = "2026-11-30T" + value
    schema = {"type": "string", "format": schema_format}
    assert _grammar_accepts(grammar_vocab, schema, json.dumps(value))


@pytest.mark.parametrize("schema_format", ["time", "date-time"])
@pytest.mark.parametrize(
    "value",
    [
        "12:34:56.Z",
        "12:34:56.aZ",
        "12:34:56.12aZ",
        "12:34:56.1.2Z",
        "12:34:56.-1Z",
        "12:34:56,1Z",
        "12:34:56.1",
        "24:34:56.1Z",
        "12:60:56.1Z",
        "12:34:61.1Z",
        "12:34:56.1+24:00",
        "12:34:56.1+00:60",
    ],
)
def test_schema_time_rejects_invalid_fractions_and_times(
    grammar_vocab, schema_format, value
):
    if schema_format == "date-time":
        value = "2026-11-30T" + value
    schema = {"type": "string", "format": schema_format}
    assert not _grammar_accepts(grammar_vocab, schema, json.dumps(value))


@pytest.mark.parametrize("schema_format", ["time", "date-time"])
def test_schema_time_fraction_in_nested_values(grammar_vocab, schema_format):
    item = {"type": "string", "format": schema_format}
    schema = {
        "type": "object",
        "properties": {"values": {"type": "array", "items": item}},
        "required": ["values"],
        "additionalProperties": False,
    }
    prefix = "2026-11-30T" if schema_format == "date-time" else ""
    values = [prefix + "12:34:56.12Z", prefix + "12:34:56.123456-05:30"]
    assert _grammar_accepts(grammar_vocab, schema, json.dumps({"values": values}))
    assert not _grammar_accepts(
        grammar_vocab, schema, json.dumps({"values": [prefix + "12:34:56.Z"]})
    )
    assert _grammar_accepts(
        grammar_vocab, {"format": schema_format}, json.dumps(values[0])
    )


def test_schema_date_format_is_unchanged(grammar_vocab):
    schema = {"type": "string", "format": "date"}
    assert _grammar_accepts(grammar_vocab, schema, '"2026-11-30"')
    assert not _grammar_accepts(grammar_vocab, schema, '"2026-11-30.1"')
