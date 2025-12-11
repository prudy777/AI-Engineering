# src/api/app.py
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.utils.paths import cfg_get
from src.utils.io import read_image, encode_image_to_base64
from src.runtime.infer_classifier import classify_rgb, load_classifier
from src.runtime.infer_detector import detect_rgb, _load_yolo_and_names  # using internal loader for warmup
from src.runtime.preprocess import resize_center_crop
from src.explain.gradcam import compute_gradcam_heatmap, overlay_heatmap_on_rgb
from src.monitor.metrics import metrics, timed


# ------------------------------------------------------
# Pydantic schemas (response models)
# ------------------------------------------------------

class ClassifyResponse(BaseModel):
    label: str
    prob: float


class DetectBox(BaseModel):
    box: List[float]      # [x1, y1, x2, y2]
    label: str
    cls: int
    score: float


class DetectResponse(BaseModel):
    boxes: List[DetectBox]


class ExplainResponse(BaseModel):
    label: str
    prob: float
    heatmap_b64: str      # base64-encoded PNG/JPEG of overlay image


class HealthResponse(BaseModel):
    status: str
    classifier_loaded: bool
    detector_loaded: bool
    classifier_img_size: int
    detector_img_size: int


class MetricsResponse(BaseModel):
    total_requests: int
    by_endpoint: Dict[str, int]
    avg_latency_ms: float
    avg_latency_by_endpoint_ms: Dict[str, float]


# ------------------------------------------------------
# Simple in-memory metrics (phase 6-level)
# ------------------------------------------------------

class Metrics:
    def __init__(self) -> None:
        self.total_requests = 0
        self.total_latency = 0.0
        self.by_endpoint: Dict[str, int] = {}
        self.latency_by_endpoint: Dict[str, float] = {}

    def record(self, endpoint: str, latency_ms: float) -> None:
        self.total_requests += 1
        self.total_latency += latency_ms

        self.by_endpoint[endpoint] = self.by_endpoint.get(endpoint, 0) + 1
        self.latency_by_endpoint[endpoint] = (
            self.latency_by_endpoint.get(endpoint, 0.0) + latency_ms
        )

    def snapshot(self) -> Dict[str, Any]:
        avg_latency = (
            self.total_latency / self.total_requests
            if self.total_requests > 0
            else 0.0
        )
        avg_by_ep: Dict[str, float] = {}
        for ep, count in self.by_endpoint.items():
            total_lat = self.latency_by_endpoint.get(ep, 0.0)
            avg_by_ep[ep] = total_lat / count if count > 0 else 0.0

        return {
            "total_requests": self.total_requests,
            "by_endpoint": dict(self.by_endpoint),
            "avg_latency_ms": avg_latency,
            "avg_latency_by_endpoint_ms": avg_by_ep,
        }


metrics = Metrics()

app = FastAPI(title="AI Image Insights API", version="0.1.0")


# ------------------------------------------------------
# Startup: warm up models
# ------------------------------------------------------

@app.on_event("startup")
def startup_event() -> None:
    # Warm up classifier
    try:
        model, labels
