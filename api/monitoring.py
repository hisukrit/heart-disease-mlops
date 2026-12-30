"""Prometheus metrics and HTTP request logging."""

from __future__ import annotations

import logging
import time
from typing import Callable

from prometheus_client import Counter, Histogram, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger("heart_api.access")

REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests",
    labelnames=("method", "endpoint", "status"),
)

REQUEST_LATENCY_SECONDS = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    labelnames=("method", "endpoint"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

PREDICTIONS_TOTAL = Counter(
    "heart_predictions_total",
    "Total /predict calls by predicted class",
    labelnames=("prediction",),
)


def metrics_payload() -> bytes:
    return generate_latest()


def _route_template(request: Request) -> str:
    route = request.scope.get("route")
    if route is not None and getattr(route, "path", None):
        return route.path
    return request.url.path


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        except Exception:
            status_code = 500
            raise
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            endpoint = _route_template(request)
            if endpoint != "/metrics":
                logger.info(
                    "method=%s path=%s status=%s latency_ms=%.2f",
                    request.method,
                    endpoint,
                    status_code,
                    elapsed_ms,
                )


class PrometheusMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if request.url.path == "/metrics":
            return await call_next(request)

        endpoint = _route_template(request)
        method = request.method
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - start

        REQUESTS_TOTAL.labels(
            method=method,
            endpoint=endpoint,
            status=str(response.status_code),
        ).inc()
        REQUEST_LATENCY_SECONDS.labels(method=method, endpoint=endpoint).observe(elapsed)
        return response


def record_prediction(prediction: int) -> None:
    PREDICTIONS_TOTAL.labels(prediction=str(prediction)).inc()
