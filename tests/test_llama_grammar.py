import llama_cpp
import json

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


def test_grammar_escapes_backslashes_in_literals():
    # https://github.com/abetlen/llama-cpp-python/issues/2469
    # _format_literal used to leave backslashes bare, so a value that
    # json.dumps had already escaped produced a literal llama.cpp rejects.
    from llama_cpp import llama_grammar

    # enum value containing a double quote
    gbnf = llama_grammar.json_schema_to_gbnf(json.dumps({"enum": ['a"b']}))
    assert gbnf.splitlines()[0] == r'root ::= "\"a\\\"b\""'

    # const containing a backslash and a quote
    gbnf = llama_grammar.json_schema_to_gbnf(json.dumps({"const": 'q"\\'}))
    assert gbnf.splitlines()[0] == r'root ::= "\"q\\\"\\\\\""'

    # property name containing a double quote
    gbnf = llama_grammar.json_schema_to_gbnf(
        json.dumps({"type": "object", "properties": {'a"b': {"type": "string"}}})
    )
    assert r'a-b-kv ::= "\"a\\\"b\"" space ":" space string' in gbnf

    # plain and control-character values keep their existing escaping
    gbnf = llama_grammar.json_schema_to_gbnf(json.dumps({"enum": ["ab"]}))
    assert gbnf.splitlines()[0] == r'root ::= "\"ab\""'
    gbnf = llama_grammar.json_schema_to_gbnf(json.dumps({"enum": ["a\r\nb"]}))
    assert gbnf.splitlines()[0] == r'root ::= "\"a\\r\\nb\""'
