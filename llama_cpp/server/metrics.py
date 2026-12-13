"""Opt-in, content-free server request metrics."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Mapping


logger = logging.getLogger("uvicorn.error.inference_metrics")

OPERATIONS = {
    "/v1/completions": "completion",
    "/v1/engines/copilot-codex/completions": "completion",
    "/v1/chat/completions": "chat_completion",
    "/v1/embeddings": "embedding",
}


class InferenceMetrics:
    def __init__(self, operation: str):
        self.started = time.perf_counter()
        self.record: dict[str, Any] = {
            "event": "inference_metrics",
            "operation_id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": "llama.cpp",
            "operation": operation,
            "model": None,
            "first_content_chunk_ms": None,
            "usage": None,
            "status": None,
            "error_type": None,
        }

    def observe(self, response: Mapping[str, Any], *, streaming: bool = False):
        usage = response.get("usage")
        if isinstance(usage, dict):
            counts = {}
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = usage.get(key)
                counts[key] = value if type(value) is int and value >= 0 else None
            self.record["usage"] = counts
        if streaming and self.record["first_content_chunk_ms"] is None:
            if any(
                choice.get("text") or (choice.get("delta") or {}).get("content")
                for choice in response.get("choices", [])
            ):
                self.record["first_content_chunk_ms"] = (
                    time.perf_counter() - self.started
                ) * 1000


class InferenceMetricsMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        operation = OPERATIONS.get(scope.get("path"))
        if scope["type"] != "http" or scope.get("method") != "POST" or not operation:
            return await self.app(scope, receive, send)

        metrics = InferenceMetrics(operation)
        scope.setdefault("state", {})["inference_metrics"] = metrics
        status_code = None
        complete = False

        async def metrics_send(message):
            nonlocal status_code, complete
            await send(message)
            if message["type"] == "http.response.start":
                status_code = message["status"]
            elif message["type"] == "http.response.body":
                complete = not message.get("more_body", False)

        try:
            await self.app(scope, receive, metrics_send)
        finally:
            exception_type = sys.exc_info()[0]
            if exception_type is not None and metrics.record["status"] is None:
                metrics.record["status"] = (
                    "cancelled"
                    if issubclass(exception_type, asyncio.CancelledError)
                    else "failed"
                )
                metrics.record["error_type"] = exception_type.__name__
            metrics.record["duration_ms"] = (
                time.perf_counter() - metrics.started
            ) * 1000
            metrics.record["http_status"] = status_code
            if metrics.record["status"] is None:
                if status_code is not None and status_code >= 400:
                    metrics.record["status"] = "failed"
                else:
                    metrics.record["status"] = "completed" if complete else "cancelled"
            logger.info(json.dumps(metrics.record))
