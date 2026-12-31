import json

import pytest

from fastapi.testclient import TestClient

import llama_cpp

from llama_cpp.server.app import create_app
from llama_cpp.server.settings import ModelSettings, ServerSettings


MODEL = "./vendor/llama.cpp/models/ggml-vocab-llama-spm.gguf"


@pytest.fixture(scope="module")
def client():
    app = create_app(
        server_settings=ServerSettings(),
        model_settings=[
            ModelSettings(model=MODEL, vocab_only=True, n_ctx=32, verbose=False),
            ModelSettings(model="./missing.gguf", model_alias="missing"),
        ],
    )
    with TestClient(app) as client:
        yield client


def get_events(response):
    return [
        line[len("data: ") :]
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


@pytest.mark.parametrize(
    ("path", "body", "code"),
    [
        (
            "/v1/completions",
            {"prompt": "Hello " * 1000},
            "context_length_exceeded",
        ),
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "Hello " * 1000}]},
            "context_length_exceeded",
        ),
        (
            "/v1/completions",
            {"prompt": "Hello", "model": "missing"},
            "model_not_found",
        ),
    ],
)
def test_streaming_request_reports_errors(client, path, body, code):
    response = client.post(path, json=body)
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == code

    # The client must get the same error when it asks for a stream.
    response = client.post(path, json={**body, "stream": True})
    events = get_events(response)
    assert len(events) == 2
    assert json.loads(events[0]) == {"error": error}
    assert events[1] == "[DONE]"


def test_streaming_request_reports_errors_after_first_chunk(client, monkeypatch):
    chunk = {"choices": [{"index": 0, "delta": {"content": "Hello"}}]}

    def create_chat_completion(self, **kwargs):
        yield chunk
        raise ValueError("decode failed")

    monkeypatch.setattr(
        llama_cpp.Llama, "create_chat_completion", create_chat_completion
    )
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}], "stream": True},
    )
    events = get_events(response)
    assert len(events) == 3
    assert json.loads(events[0]) == chunk
    assert json.loads(events[1])["error"]["message"] == "decode failed"
    assert events[2] == "[DONE]"
