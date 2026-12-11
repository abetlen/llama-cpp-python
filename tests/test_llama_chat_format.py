import json

import jinja2

from llama_cpp import (
    ChatCompletionRequestUserMessage,
)
import llama_cpp.llama_types as llama_types
import llama_cpp.llama_chat_format as llama_chat_format

from llama_cpp.llama_chat_format import hf_tokenizer_config_to_chat_formatter


def test_mistral_instruct():
    chat_template = "{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token}}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}"
    chat_formatter = jinja2.Template(chat_template)
    messages = [
        llama_types.ChatCompletionRequestUserMessage(
            role="user", content="Instruction"
        ),
        llama_types.ChatCompletionRequestAssistantMessage(
            role="assistant", content="Model answer"
        ),
        llama_types.ChatCompletionRequestUserMessage(
            role="user", content="Follow-up instruction"
        ),
    ]
    response = llama_chat_format.format_mistral_instruct(
        messages=messages,
    )
    prompt = ("" if response.added_special else "<s>") + response.prompt
    reference = chat_formatter.render(
        messages=messages,
        bos_token="<s>",
        eos_token="</s>",
    )
    assert prompt == reference


mistral_7b_tokenizer_config = """{
  "add_bos_token": true,
  "add_eos_token": false,
  "added_tokens_decoder": {
    "0": {
      "content": "<unk>",
      "lstrip": false,
      "normalized": false,
      "rstrip": false,
      "single_word": false,
      "special": true
    },
    "1": {
      "content": "<s>",
      "lstrip": false,
      "normalized": false,
      "rstrip": false,
      "single_word": false,
      "special": true
    },
    "2": {
      "content": "</s>",
      "lstrip": false,
      "normalized": false,
      "rstrip": false,
      "single_word": false,
      "special": true
    }
  },
  "additional_special_tokens": [],
  "bos_token": "<s>",
  "clean_up_tokenization_spaces": false,
  "eos_token": "</s>",
  "legacy": true,
  "model_max_length": 1000000000000000019884624838656,
  "pad_token": null,
  "sp_model_kwargs": {},
  "spaces_between_special_tokens": false,
  "tokenizer_class": "LlamaTokenizer",
  "unk_token": "<unk>",
  "use_default_system_prompt": false,
  "chat_template": "{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token}}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}"
}"""


def test_hf_tokenizer_config_str_to_chat_formatter():
    tokenizer_config = json.loads(mistral_7b_tokenizer_config)
    chat_formatter = hf_tokenizer_config_to_chat_formatter(tokenizer_config)
    chat_formatter_respoonse = chat_formatter(
        messages=[
            ChatCompletionRequestUserMessage(role="user", content="Hello, world!"),
        ]
    )

    assert chat_formatter_respoonse.prompt == ("<s>[INST] Hello, world! [/INST]</s>")


def _tool_call_messages(arguments: str):
    return [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": arguments},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "18C"},
    ]


def test_jinja2_chat_formatter_parses_arguments_for_mapping_templates():
    # Qwen3.6, Qwen3-Coder, GLM and MiniMax templates iterate the arguments.
    chat_formatter = llama_chat_format.Jinja2ChatFormatter(
        template="{% for message in messages %}{% for tool_call in message.tool_calls or [] %}{{ tool_call.function.name }}({% for key, value in tool_call.function.arguments|items %}{{ key }}={{ value }}{% endfor %}){% endfor %}{% endfor %}",
        eos_token="</s>",
        bos_token="<s>",
    )
    messages = _tool_call_messages('{"city": "Paris"}')

    assert chat_formatter(messages=messages).prompt == "get_weather(city=Paris)"
    assert messages == _tool_call_messages('{"city": "Paris"}')


def test_jinja2_chat_formatter_keeps_arguments_for_string_templates():
    # DeepSeek-V3 concatenates the arguments, which fails on a dict.
    chat_formatter = llama_chat_format.Jinja2ChatFormatter(
        template="{% for message in messages %}{% for tool_call in message.tool_calls or [] %}{{ tool_call.function.name + ' ' + tool_call.function.arguments }}{% endfor %}{% endfor %}",
        eos_token="</s>",
        bos_token="<s>",
    )
    messages = _tool_call_messages('{"city": "Paris"}')

    assert chat_formatter(messages=messages).prompt == 'get_weather {"city": "Paris"}'


def test_jinja2_chat_formatter_round_trips_tool_call_arguments():
    # DeepSeek-V4.1 renders string arguments as one parameter instead of failing.
    chat_formatter = llama_chat_format.Jinja2ChatFormatter(
        template="{% for message in messages %}{% for tool_call in message.tool_calls or [] %}{% set fn = tool_call.function %}{% set args = fn.arguments if fn.arguments is mapping else {'arguments': fn.arguments} %}{% for key, value in args.items() %}<{{ key }}>{{ value }}</{{ key }}>{% endfor %}{% endfor %}{% endfor %}",
        eos_token="</s>",
        bos_token="<s>",
    )

    prompt = chat_formatter(messages=_tool_call_messages('{"city": "Paris"}')).prompt
    assert prompt == "<city>Paris</city>"

    prompt = chat_formatter(messages=_tool_call_messages("not json")).prompt
    assert prompt == "<arguments>not json</arguments>"
