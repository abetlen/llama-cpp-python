import json

import pytest

from fastapi.testclient import TestClient

from llama_cpp.server.app import create_app
from llama_cpp.server.settings import ModelSettings, ServerSettings


MODEL = "./vendor/llama.cpp/models/ggml-vocab-llama-spm.gguf"


@pytest.fixture(scope="module")
def client():
    app = create_app(
        server_settings=ServerSettings(),
        model_settings=[
            ModelSettings(model=MODEL, vocab_only=True, n_ctx=32, verbose=False)
        ],
    )
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/completions", {"prompt": "Hello " * 1000}),
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "Hello " * 1000}]},
        ),
    ],
)
def test_streaming_request_reports_errors(client, path, body):
    response = client.post(path, json=body)
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "context_length_exceeded"

    # The client must get the same error when it asks for a stream.
    response = client.post(path, json={**body, "stream": True})
    events = [
        line[len("data: ") :]
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert len(events) == 2
    assert json.loads(events[0]) == {"error": error}
    assert events[1] == "[DONE]"
