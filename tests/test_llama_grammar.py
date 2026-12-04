import llama_cpp
import json
import ctypes
import math

import pytest

from llama_cpp.llama_grammar import json_schema_to_gbnf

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
def grammar_accepts():
    """Check exact UTF-8 bytes and end-of-input with the native grammar sampler."""
    params = llama_cpp.llama_model_default_params()
    params.vocab_only = True
    model = llama_cpp.llama_model_load_from_file(
        b"./vendor/llama.cpp/models/ggml-vocab-llama-spm.gguf", params
    )
    assert model
    try:
        vocab = llama_cpp.llama_model_get_vocab(model)
        byte_tokens = {}
        for token in range(llama_cpp.llama_vocab_n_tokens(vocab)):
            text = llama_cpp.llama_vocab_get_text(vocab, token)
            if text.startswith(b"<0x") and text.endswith(b">"):
                byte_tokens[int(text[3:-1], 16)] = token

        def accepts(schema, document):
            sampler = llama_cpp.llama_sampler_init_grammar(
                vocab, json_schema_to_gbnf(json.dumps(schema)).encode(), b"root"
            )
            assert sampler
            try:
                tokens = [byte_tokens[b] for b in document.encode()]
                tokens.append(llama_cpp.llama_vocab_eos(vocab))
                for token in tokens:
                    candidates = (llama_cpp.llama_token_data * 1)(
                        llama_cpp.llama_token_data(id=token, logit=0.0, p=0.0)
                    )
                    data = llama_cpp.llama_token_data_array(
                        data=candidates, size=1, selected=-1, sorted=False
                    )
                    llama_cpp.llama_sampler_apply(sampler, ctypes.byref(data))
                    if not math.isfinite(candidates[0].logit):
                        return False
                    llama_cpp.llama_sampler_accept(sampler, token)
                return True
            finally:
                llama_cpp.llama_sampler_free(sampler)

        yield accepts
    finally:
        llama_cpp.llama_model_free(model)


@pytest.mark.parametrize(
    ("limits", "document", "allowed"),
    [
        ({"maxItems": 0}, "[]", True),
        ({"maxItems": 0}, "[null]", False),
        ({"minItems": 1}, "[]", False),
        ({"minItems": 1}, "[1,2,3]", True),
        ({"maxItems": 2}, "[]", True),
        ({"maxItems": 2}, "[1,2]", True),
        ({"maxItems": 2}, "[1,2,3]", False),
        ({"maxItems": 2.0}, "[1,2]", True),
        ({"maxItems": 2.0}, "[1,2,3]", False),
        ({"minItems": 1.0, "maxItems": 2.0}, "[]", False),
        ({"minItems": 1.0}, "[1]", True),
        ({"minItems": 1.0, "maxItems": 1.0}, "[1]", True),
        ({"minItems": 2, "maxItems": 3}, "[1]", False),
        ({"minItems": 2, "maxItems": 3}, "[1,2]", True),
        ({"minItems": 2, "maxItems": 3}, "[1,2,3]", True),
        ({"minItems": 2, "maxItems": 3}, "[1,2,3,4]", False),
        ({"minItems": 1, "maxItems": 1}, "[]", False),
        ({"minItems": 1, "maxItems": 1}, "[1,2]", False),
        ({"minItems": 1, "maxItems": 1}, "1", False),
        ({"minItems": 1, "maxItems": 1}, "[1,]", False),
        ({"minItems": 1, "maxItems": 1}, "[", False),
    ],
)
def test_array_without_items_length_boundaries(
    grammar_accepts, limits, document, allowed
):
    assert grammar_accepts({"type": "array", **limits}, document) is allowed


@pytest.mark.parametrize(
    ("minimum", "maximum", "count", "allowed"),
    [
        (0, 257, 257, True),
        (0, 257, 258, False),
        (0, 1000, 0, True),
        (257, 1000, 256, False),
        (257, 1000, 257, True),
        (0, 2002, 2002, True),
        (0, 2002, 2003, False),
    ],
)
def test_array_without_items_grammar_loads_for_large_bounds(
    grammar_accepts, minimum, maximum, count, allowed
):
    schema = {"type": "array", "minItems": minimum, "maxItems": maximum}
    document = json.dumps([0] * count, separators=(",", ":"))
    assert grammar_accepts(schema, document) is allowed


@pytest.mark.parametrize("bound", ["minItems", "maxItems"])
def test_array_without_items_rejects_fractional_lengths(bound):
    schema = {"type": "array", bound: 2.5}
    with pytest.raises(ValueError, match="bounds must be integers"):
        json_schema_to_gbnf(json.dumps(schema))


@pytest.mark.parametrize(
    "value",
    [
        "42",
        "-1.5",
        '"text"',
        "true",
        "false",
        "null",
        "{}",
        "[]",
        '"中文"',
        '{"nested":[1,null]}',
    ],
)
def test_array_without_items_keeps_all_json_item_types(grammar_accepts, value):
    assert grammar_accepts(
        {"type": "array", "minItems": 1, "maxItems": 1}, f"[{value}]"
    )


@pytest.mark.parametrize(
    ("schema", "document", "allowed"),
    [
        ({"type": "array"}, "[]", True),
        ({"type": "array"}, "[1,true,null,[]]", True),
        (
            {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 1,
                "maxItems": 2,
            },
            "[1,2]",
            True,
        ),
        (
            {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 1,
                "maxItems": 2,
            },
            '["text"]',
            False,
        ),
        (
            {
                "type": "array",
                "prefixItems": [{"type": "integer"}, {"type": "string"}],
                "items": False,
            },
            '[1,"text"]',
            True,
        ),
        (
            {
                "type": "array",
                "prefixItems": [{"type": "integer"}, {"type": "string"}],
                "items": False,
            },
            '["text",1]',
            False,
        ),
        (
            {
                "type": "object",
                "properties": {
                    "values": {"type": "array", "minItems": 1, "maxItems": 1}
                },
                "required": ["values"],
                "additionalProperties": False,
            },
            '{"values":[true]}',
            True,
        ),
        (
            {
                "type": "object",
                "properties": {
                    "values": {"type": "array", "minItems": 1, "maxItems": 1}
                },
                "required": ["values"],
                "additionalProperties": False,
            },
            '{"values":[]}',
            False,
        ),
    ],
)
def test_array_length_compatibility(grammar_accepts, schema, document, allowed):
    assert grammar_accepts(schema, document) is allowed


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "array", "minItems": 2, "maxItems": 1},
        {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 1},
        {"type": "string", "minLength": 2, "maxLength": 1},
    ],
)
def test_grammar_rejects_unsatisfiable_length_bounds(schema):
    with pytest.raises(ValueError, match="maximum.*minimum"):
        llama_cpp.LlamaGrammar.from_json_schema(json.dumps(schema))


@pytest.mark.parametrize(
    ("schema", "document", "allowed"),
    [
        ({"type": "string", "minLength": 1, "maxLength": 2}, '"a"', True),
        ({"type": "string", "minLength": 1, "maxLength": 2}, '""', False),
        ({"type": "string", "minLength": 1, "maxLength": 2}, '"abc"', False),
        ({"type": "string", "pattern": "^[a-z]{1,2}$"}, '"ab"', True),
        ({"type": "string", "pattern": "^[a-z]{1,2}$"}, '"abc"', False),
        ({"type": "string", "pattern": "^a{1,2}$"}, '"aa"', True),
    ],
)
def test_valid_string_repetition_bounds(grammar_accepts, schema, document, allowed):
    assert grammar_accepts(schema, document) is allowed
