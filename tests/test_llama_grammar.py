import llama_cpp
import ctypes
import json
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
def grammar_accepts():
    model = llama_cpp.Llama(
        model_path="./vendor/llama.cpp/models/ggml-vocab-llama-spm.gguf",
        vocab_only=True,
        verbose=False,
    )
    vocab = model._model.vocab
    characters = b"-+0123456789.eE"
    tokens = {
        piece.decode(): token
        for token in range(model.n_vocab())
        if (piece := llama_cpp.llama_vocab_get_text(vocab, token))
        and len(piece) == 1
        and piece[0] in characters
    }

    samplers = {}

    def accepts(grammar, text):
        if grammar._grammar not in samplers:
            sampler = llama_cpp.llama_sampler_init_grammar(
                vocab, grammar._grammar.encode(), b"root"
            )
            assert sampler, grammar._grammar
            samplers[grammar._grammar] = sampler
        sampler = samplers[grammar._grammar]
        llama_cpp.llama_sampler_reset(sampler)
        for token in [tokens[c] for c in text] + [model.token_eos()]:
            data = (llama_cpp.llama_token_data * 1)(
                llama_cpp.llama_token_data(token, 0.0, 0.0)
            )
            candidates = llama_cpp.llama_token_data_array(data, 1, -1, False)
            llama_cpp.llama_sampler_apply(sampler, ctypes.byref(candidates))
            if not math.isfinite(data[0].logit):
                return False
            llama_cpp.llama_sampler_accept(sampler, token)
        return True

    try:
        yield accepts
    finally:
        for sampler in samplers.values():
            llama_cpp.llama_sampler_free(sampler)
        model.close()


@pytest.mark.parametrize(
    "bounds,valid,invalid",
    [
        ({"minimum": 8, "maximum": 12}, ["8", "9", "10", "12"], ["7", "13", "99"]),
        ({"minimum": -12, "maximum": -8}, ["-12", "-10", "-8"], ["-13", "-7", "0"]),
        ({"minimum": -2, "maximum": 2}, ["-2", "-0", "0", "2"], ["-3", "3", "01"]),
        (
            {"exclusiveMinimum": -1.5, "exclusiveMaximum": 2.5},
            ["-1", "0", "2"],
            ["-2", "3", "1.5"],
        ),
        (
            {"minimum": 1.5, "maximum": 4.5},
            ["2", "4"],
            ["1", "5"],
        ),
        (
            {"minimum": 0, "exclusiveMinimum": 1, "maximum": 5, "exclusiveMaximum": 4},
            ["2", "3"],
            ["0", "1", "4", "5"],
        ),
        (
            {"minimum": 98},
            ["98", "99", "100", "123456789012345678901"],
            ["97", "-98"],
        ),
        (
            {"maximum": -98},
            ["-98", "-100", "-123456789012345678901"],
            ["-97", "0"],
        ),
        (
            {"minimum": -2},
            ["-2", "-0", "0", "123456789012345678901"],
            ["-3", "01", "1.5"],
        ),
        (
            {"maximum": 2},
            ["-123456789012345678901", "-0", "0", "2"],
            ["3", "00", "--1"],
        ),
        ({"minimum": 0, "maximum": 0}, ["0", "-0"], ["1", "-1", "00"]),
    ],
)
def test_grammar_integer_bounds(grammar_accepts, bounds, valid, invalid):
    grammar = llama_cpp.LlamaGrammar.from_json_schema(
        json.dumps({"type": "integer", **bounds})
    )
    for text in valid:
        assert grammar_accepts(grammar, text), (bounds, text)
    for text in invalid:
        assert not grammar_accepts(grammar, text), (bounds, text)


@pytest.mark.parametrize(
    "bounds",
    [
        {"minimum": 2, "maximum": 1},
        {"exclusiveMinimum": 1, "exclusiveMaximum": 2},
        {"minimum": 1.2, "maximum": 1.8},
    ],
)
def test_grammar_empty_integer_range(bounds):
    with pytest.raises(ValueError, match="empty integer range"):
        llama_cpp.LlamaGrammar.from_json_schema(
            json.dumps({"type": "integer", **bounds})
        )
