import asyncio
import importlib.util
import json
import logging
from pathlib import Path

import pytest


# These ASGI unit tests do not require loading a native model or shared library.
spec = importlib.util.spec_from_file_location(
    "server_metrics",
    Path(__file__).parents[1] / "llama_cpp" / "server" / "metrics.py",
)
assert spec is not None and spec.loader is not None
metrics_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics_module)


def run_request(app, *, path="/v1/completions", method="POST"):
    scope = {"type": "http", "path": path, "method": method}
    messages = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        messages.append(message)

    asyncio.run(metrics_module.InferenceMetricsMiddleware(app)(scope, receive, send))
    return messages


def test_completed_request_preserves_response_and_logs_only_metadata(
    caplog, monkeypatch
):
    ticks = iter([10.0, 10.5])
    monkeypatch.setattr(metrics_module.time, "perf_counter", lambda: next(ticks))
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    response = [
        {"type": "http.response.start", "status": 200},
        {"type": "http.response.body", "body": b"private output"},
    ]

    async def app(scope, receive, send):
        metrics = scope["state"]["inference_metrics"]
        metrics.record["model"] = "actual.gguf"
        metrics.observe(
            {
                "model": "requested-alias",
                "choices": [{"text": "private output"}],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 0,
                    "total_tokens": 3,
                },
                "prompt": "private prompt",
                "api_key": "private credential",
            }
        )
        for message in response:
            await send(message)

    assert run_request(app) == response
    record = json.loads(caplog.records[-1].message)
    assert record["model"] == "actual.gguf"
    assert record["duration_ms"] == 500
    assert record["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 0,
        "total_tokens": 3,
    }
    assert record["status"] == "completed"
    assert record["first_content_chunk_ms"] is None
    assert record["operation_id"]
    assert record["timestamp"].endswith("+00:00")
    assert caplog.records[-1].name == "uvicorn.error.inference_metrics"
    assert "private" not in caplog.text


@pytest.mark.parametrize(
    "content_choice", [{"delta": {"content": "secret"}}, {"text": "secret"}]
)
def test_first_content_chunk_ignores_role_and_empty_chunks(monkeypatch, content_choice):
    ticks = iter([10.0, 10.25])
    monkeypatch.setattr(metrics_module.time, "perf_counter", lambda: next(ticks))
    metrics = metrics_module.InferenceMetrics("chat_completion")
    metrics.observe({"choices": [{"delta": {"role": "assistant"}}]}, streaming=True)
    metrics.observe({"choices": [{"delta": None}]}, streaming=True)
    metrics.observe({"choices": [{"delta": {"content": ""}}]}, streaming=True)
    assert metrics.record["first_content_chunk_ms"] is None
    metrics.observe({"choices": [content_choice]}, streaming=True)
    metrics.observe({"choices": [{"delta": {"content": "next"}}]}, streaming=True)
    assert metrics.record["first_content_chunk_ms"] == 250
    assert metrics.record["usage"] is None
    assert "secret" not in json.dumps(metrics.record)


def test_usage_missing_and_invalid_counts_are_unknown_not_zero():
    metrics = metrics_module.InferenceMetrics("embedding")
    metrics.observe({"usage": {"prompt_tokens": 0, "total_tokens": True}})
    assert metrics.record["usage"] == {
        "prompt_tokens": 0,
        "completion_tokens": None,
        "total_tokens": None,
    }


@pytest.mark.parametrize(
    "failure,expected", [(ValueError, "failed"), (asyncio.CancelledError, "cancelled")]
)
def test_exception_and_cancellation_are_logged_and_reraised(caplog, failure, expected):
    caplog.set_level(logging.INFO, logger="uvicorn.error")

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200})
        raise failure("secret exception detail")

    with pytest.raises(failure):
        run_request(app)
    record = json.loads(caplog.records[-1].message)
    assert record["status"] == expected
    assert record["error_type"] == failure.__name__
    assert record["usage"] is None
    assert record["model"] is None
    assert "secret" not in caplog.text


@pytest.mark.parametrize(
    "http_status,complete,expected",
    [(401, True, "failed"), (422, True, "failed"), (200, False, "cancelled")],
)
def test_http_errors_and_incomplete_streams(caplog, http_status, complete, expected):
    caplog.set_level(logging.INFO, logger="uvicorn.error")

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": http_status})
        await send(
            {"type": "http.response.body", "body": b"", "more_body": not complete}
        )

    run_request(app)
    assert json.loads(caplog.records[-1].message)["status"] == expected


def test_interrupted_stream_retains_cancelled_status(caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")

    async def app(scope, receive, send):
        scope["state"]["inference_metrics"].record["status"] = "cancelled"
        await send({"type": "http.response.start", "status": 200})
        await send({"type": "http.response.body", "body": b"[DONE]"})

    run_request(app)
    record = json.loads(caplog.records[-1].message)
    assert record["status"] == "cancelled"
    assert record["http_status"] == 200


@pytest.mark.parametrize(
    "path,method", [("/v1/models", "GET"), ("/v1/completions", "GET")]
)
def test_non_inference_requests_are_not_logged(caplog, path, method):
    caplog.set_level(logging.INFO, logger="uvicorn.error")

    async def app(scope, receive, send):
        assert "inference_metrics" not in scope.get("state", {})
        await send({"type": "http.response.body", "body": b""})

    run_request(app, path=path, method=method)
    assert not caplog.records


@pytest.mark.parametrize("enabled", [False, True])
def test_fastapi_httpx_request_metrics_are_opt_in_and_content_free(caplog, enabled):
    fastapi = pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    app = fastapi.FastAPI()
    if enabled:
        app.add_middleware(metrics_module.InferenceMetricsMiddleware)

    @app.post("/v1/completions")
    async def completion(request: fastapi.Request):
        body = await request.json()
        assert body["prompt"] == "private prompt"
        assert request.headers["authorization"] == "Bearer private credential"
        result = {
            "choices": [{"text": "private output"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 0, "total_tokens": 2},
        }
        metrics = getattr(request.state, "inference_metrics", None)
        if metrics is not None:
            metrics.record["model"] = "selected.gguf"
            metrics.observe(result)
        return result

    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.post(
                "/v1/completions",
                json={"prompt": "private prompt"},
                headers={"authorization": "Bearer private credential"},
            )

    response = asyncio.run(request())
    assert response.status_code == 200
    assert response.json()["choices"] == [{"text": "private output"}]
    records = [
        item
        for item in caplog.records
        if item.name == "uvicorn.error.inference_metrics"
    ]
    assert len(records) == int(enabled)
    if enabled:
        record = json.loads(records[0].message)
        assert record["status"] == "completed"
        assert record["http_status"] == 200
        assert record["model"] == "selected.gguf"
        assert record["usage"]["completion_tokens"] == 0
        assert record["duration_ms"] >= 0
        assert "private" not in records[0].message


def test_fastapi_httpx_stream_metrics_cover_response_lifecycle(caplog):
    fastapi = pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from starlette.responses import StreamingResponse

    caplog.set_level(logging.INFO, logger="uvicorn.error")
    app = fastapi.FastAPI()
    app.add_middleware(metrics_module.InferenceMetricsMiddleware)

    @app.post("/v1/chat/completions")
    async def completion(request: fastapi.Request):
        async def chunks():
            metrics = request.state.inference_metrics
            metrics.observe(
                {"choices": [{"delta": {"role": "assistant"}}]}, streaming=True
            )
            assert metrics.record["first_content_chunk_ms"] is None
            metrics.observe(
                {"choices": [{"delta": {"content": "private output"}}]},
                streaming=True,
            )
            yield b"data: private output\n\n"
            yield b"data: [DONE]\n\n"

        return StreamingResponse(chunks(), media_type="text/event-stream")

    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.post("/v1/chat/completions", json={})

    response = asyncio.run(request())
    assert response.status_code == 200
    assert response.text == "data: private output\n\ndata: [DONE]\n\n"
    records = [
        item
        for item in caplog.records
        if item.name == "uvicorn.error.inference_metrics"
    ]
    assert len(records) == 1
    record = json.loads(records[0].message)
    assert record["status"] == "completed"
    assert 0 <= record["first_content_chunk_ms"] <= record["duration_ms"]
    assert record["usage"] is None
    assert "private" not in records[0].message


def test_fastapi_httpx_failure_does_not_log_exception_content(caplog):
    fastapi = pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    app = fastapi.FastAPI()
    app.add_middleware(metrics_module.InferenceMetricsMiddleware)

    @app.post("/v1/completions")
    async def completion():
        raise ValueError("private exception detail")

    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            return await client.post("/v1/completions", json={})

    response = asyncio.run(request())
    assert response.status_code == 500
    record = json.loads(
        next(
            item.message
            for item in caplog.records
            if item.name == "uvicorn.error.inference_metrics"
        )
    )
    assert record["status"] == "failed"
    assert record["error_type"] == "ValueError"
    assert record["usage"] is None
    assert "private" not in json.dumps(record)
