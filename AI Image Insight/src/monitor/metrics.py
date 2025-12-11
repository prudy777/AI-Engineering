# src/monitor/metrics.py
from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.paths import cfg_get, ensure_dir


@dataclass
class _Counters:
    total_requests: int = 0
    total_latency_ms: float = 0.0
    by_endpoint: Dict[str, int] = field(default_factory=dict)
    latency_by_endpoint_ms: Dict[str, float] = field(default_factory=dict)


class MetricsStore:
    """
    Thread-safe in-memory metrics + optional CSV logging.

    CSV schema:
      timestamp_iso, endpoint, latency_ms, status_code, extra_json
    """

    def __init__(self, csv_path: Optional[Path] = None) -> None:
        self._counters = _Counters()
        self._lock = threading.Lock()
        self._csv_path = csv_path
        if csv_path is not None:
            ensure_dir(csv_path)
            # create file with header if not exists
            if not csv_path.exists():
                with csv_path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        ["timestamp_iso", "endpoint", "latency_ms", "status_code", "extra"]
                    )

    # ---------------- core API ----------------

    def record(
        self,
        endpoint: str,
        latency_ms: float,
        status_code: int = 200,
        extra: str = "",
    ) -> None:
        """
        Record a single API call.

        - endpoint: e.g., "classify"
        - latency_ms: float
        - status_code: HTTP status code
        - extra: optional short text (e.g., predicted label) for later analysis
        """
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())

        with self._lock:
            self._counters.total_requests += 1
            self._counters.total_latency_ms += latency_ms

            self._counters.by_endpoint[endpoint] = (
                self._counters.by_endpoint.get(endpoint, 0) + 1
            )
            self._counters.latency_by_endpoint_ms[endpoint] = (
                self._counters.latency_by_endpoint_ms.get(endpoint, 0.0) + latency_ms
            )

            if self._csv_path is not None:
                with self._csv_path.open("a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        [now_iso, endpoint, f"{latency_ms:.4f}", status_code, extra]
                    )

    def snapshot(self) -> Dict[str, Any]:
        """
        Return a snapshot of current metrics, suitable for JSON / API.
        """
        with self._lock:
            c = self._counters

            avg_latency = (
                c.total_latency_ms / c.total_requests if c.total_requests > 0 else 0.0
            )

            avg_by_ep: Dict[str, float] = {}
            for ep, count in c.by_endpoint.items():
                total_lat = c.latency_by_endpoint_ms.get(ep, 0.0)
                avg_by_ep[ep] = total_lat / count if count > 0 else 0.0

            return {
                "total_requests": c.total_requests,
                "by_endpoint": dict(c.by_endpoint),
                "avg_latency_ms": avg_latency,
                "avg_latency_by_endpoint_ms": avg_by_ep,
            }


# Global metrics instance for the app to import
def _get_default_csv_path() -> Optional[Path]:
    path_str = cfg_get("monitoring.metrics_db_path", None)
    if path_str is None:
        return None
    return Path(path_str)


metrics = MetricsStore(csv_path=_get_default_csv_path())


def timed(endpoint_name: str):
    """
    Decorator for FastAPI endpoints: records latency and status code.
    Use like:

    @app.post("/classify")
    @timed("classify")
    async def classify(...):
        ...
    """

    def decorator(func):
        async def wrapper(*args, **kwargs):
            import fastapi

            start = time.perf_counter()
            status_code = 200
            try:
                response = await func(*args, **kwargs)
                # detect HTTPException or Response to get status_code if needed
                if isinstance(response, fastapi.responses.Response):
                    status_code = response.status_code
                return response
            except fastapi.HTTPException as exc:
                status_code = exc.status_code
                raise
            finally:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                metrics.record(endpoint_name, elapsed_ms, status_code=status_code)

        return wrapper

    return decorator
