"""FastAPI service for heart disease risk prediction."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.features import input_feature_names
from src.inference import load_pipeline, predict
from starlette.responses import Response

from api.monitoring import (
    PrometheusMiddleware,
    RequestLoggingMiddleware,
    metrics_payload,
    record_prediction,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("heart_api")

_pipeline: Any = None


class PredictRequest(BaseModel):
    features: dict[str, float] = Field(
        ...,
        description="Patient feature values keyed by column name",
    )


class PredictResponse(BaseModel):
    prediction: int
    confidence: float
    risk_probability: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    _pipeline = load_pipeline()
    logger.info("Model loaded successfully")
    yield
    _pipeline = None


app = FastAPI(
    title="Heart Disease Risk API",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(PrometheusMiddleware)
app.add_middleware(RequestLoggingMiddleware)


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=metrics_payload(), media_type="text/plain; charset=utf-8")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/schema")
def schema() -> dict[str, list[str]]:
    return {"features": input_feature_names()}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(body: PredictRequest) -> PredictResponse:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    start = time.perf_counter()
    try:
        results = predict(_pipeline, body.features)
    except ValueError as exc:
        logger.warning("predict status=422 error=%s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    elapsed_ms = (time.perf_counter() - start) * 1000
    result = results[0]
    record_prediction(int(result["prediction"]))
    logger.info(
        "predict status=200 latency_ms=%.2f prediction=%s confidence=%.4f",
        elapsed_ms,
        result["prediction"],
        result["confidence"],
    )
    return PredictResponse(**result)
