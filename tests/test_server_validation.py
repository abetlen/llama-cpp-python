import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llama_cpp.server import app as server


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    app.include_router(server.router)
    app.dependency_overrides[server.authenticate] = lambda: True

    def fail_completion(**kwargs):
        raise ValueError("Requested tokens (64) exceed context window of 32")

    monkeypatch.setattr(server, "_llama_proxy", lambda model: fail_completion)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_malformed_json(client):
    response = client.post(
        "/v1/completions",
        content=b'{"prompt":',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "json_invalid"


@pytest.mark.parametrize("endpoint", ["/v1/completions", "/v1/chat/completions"])
def test_invalid_sampling_parameter(client, endpoint):
    response = client.post(endpoint, json={"top_p": 2})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "top_p"]


def test_context_limit_still_returns_completion_error(client):
    response = client.post("/v1/completions", json={"prompt": "Hello"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "context_length_exceeded"
