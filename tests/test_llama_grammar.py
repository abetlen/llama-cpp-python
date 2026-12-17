import json

import pytest

import llama_cpp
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


@pytest.mark.parametrize(
    ("schema", "expected_rule"),
    [
        (
            {"type": "integer", "minimum": 0},
            "root ::= ([0] | [1-9] [0-9]{0,15}) space",
        ),
        (
            {"type": "integer", "minimum": 1},
            "root ::= ([1-9] [0-9]{0,15}) space",
        ),
        (
            {"type": "integer", "minimum": 10},
            "root ::= ([1] ([0-9]{1,15}) | [2-9] [0-9]{1,15}) space",
        ),
        (
            {"type": "integer", "minimum": 25},
            "root ::= ([1] [0-9]{2,15} | [2] ([0-4] [0-9]{1,14} | [5-9] [0-9]{0,14}) | [3-9] [0-9]{1,15}) space",
        ),
        (
            {"type": "integer", "maximum": 30},
            'root ::= ("-" [1-9] [0-9]{0,15} | [0-9] | ([1-2] [0-9] | [3] "0")) space',
        ),
        (
            {"type": "integer", "minimum": -5},
            'root ::= ("-" ([0-5]) | [0] | [1-9] [0-9]{0,15}) space',
        ),
        (
            {"type": "integer", "maximum": -5},
            'root ::= ("-" ([0-4] [0-9]{1,15} | [5-9] [0-9]{0,15})) space',
        ),
        (
            {"type": "integer", "minimum": 0, "maximum": 23},
            "root ::= ([0-9] | ([1] [0-9] | [2] [0-3])) space",
        ),
        (
            {"type": "integer", "minimum": 15, "maximum": 300},
            'root ::= (([1] ([5-9]) | [2-9] [0-9]) | ([1-2] [0-9]{2} | [3] "00")) space',
        ),
        (
            {"type": "integer", "minimum": -123, "maximum": 42},
            'root ::= ("-" ([0-9] | ([1-8] [0-9] | [9] [0-9]) | "1" ([0-1] [0-9] | [2] [0-3])) | [0-9] | ([1-3] [0-9] | [4] [0-2])) space',
        ),
    ],
)
def test_json_schema_integer_bounds(schema, expected_rule):
    gbnf = json_schema_to_gbnf(json.dumps(schema))

    assert expected_rule in gbnf.splitlines()


def test_json_schema_bounded_integer_in_object():
    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer", "minimum": 0, "maximum": 10}},
        "required": ["n"],
        "additionalProperties": False,
    }

    gbnf = json_schema_to_gbnf(json.dumps(schema))

    assert 'n ::= ([0-9] | "10") space' in gbnf.splitlines()


def test_json_schema_integer_exclusive_and_fractional_bounds():
    cases = [
        (
            {"type": "integer", "exclusiveMinimum": 0, "exclusiveMaximum": 10},
            "root ::= ([1-9]) space",
        ),
        (
            {"type": "integer", "exclusiveMinimum": 0.5, "exclusiveMaximum": 10.5},
            'root ::= ([1-9] | "10") space',
        ),
        (
            {"type": "integer", "minimum": 0.5, "maximum": 2.5},
            "root ::= ([1-2]) space",
        ),
    ]
    for schema, expected_rule in cases:
        gbnf = json_schema_to_gbnf(json.dumps(schema))
        assert expected_rule in gbnf.splitlines()


def test_json_schema_integer_without_bounds_is_unchanged():
    gbnf = json_schema_to_gbnf(json.dumps({"type": "integer"}))

    assert 'root ::= ("-"? integral-part) space' in gbnf.splitlines()


def test_json_schema_integer_non_numeric_bound():
    with pytest.raises(ValueError, match="minimum must be a number"):
        json_schema_to_gbnf(json.dumps({"type": "integer", "minimum": "0"}))
