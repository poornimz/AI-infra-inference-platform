"""High-throughput FastAPI Ingestion Gateway for LEO Satellite CCSDS Burst Telemetry.

Endpoints:
  - POST /ingest/burst  : Accepts raw binary CCSDS 133.0-B-2 packets (application/octet-stream)
                          or JSON {"packet_b64": "..."}, validates primary/secondary headers,
                          enqueues into Redis list `leo_burst_queue`.
  - GET  /health        : Readiness & Redis connectivity health check.
  - GET  /metrics       : Prometheus exposition endpoint (`bursts_ingested_total`, `redis_queue_depth`, ...).
  - GET  /api/status    : Live infrastructure telemetry snapshot for the Streamlit dashboard.
  - GET  /api/results   : Fetch latest processed RF inference results from `leo_processed_results`.
  - DELETE /api/clear   : Clear queued and processed telemetry lists.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import redis
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.ccsds import CCSDSValidationError, parse_ccsds_burst_packet

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
BURST_QUEUE_KEY = os.getenv("BURST_QUEUE_KEY", "leo_burst_queue")
RESULTS_LIST_KEY = os.getenv("RESULTS_LIST_KEY", "leo_processed_results")
WORKER_HEARTBEAT_PREFIX = os.getenv("WORKER_HEARTBEAT_PREFIX", "leo_worker_hb:")
MAX_RESULTS_RETURN = 250

# Prometheus metrics
BURSTS_INGESTED_TOTAL = Counter(
    "bursts_ingested_total",
    "Total number of validated CCSDS burst packets ingested into Redis",
)
BURSTS_REJECTED_TOTAL = Counter(
    "bursts_rejected_total",
    "Total number of burst packets rejected due to CCSDS validation errors",
)
PACKETS_BY_APID_TOTAL = Counter(
    "ccsds_packets_by_apid_total",
    "Validated CCSDS packets ingested partitioned by APID hex label",
    ["apid"],
)
REDIS_QUEUE_DEPTH = Gauge(
    "redis_queue_depth",
    "Current number of queued CCSDS burst packets waiting in leo_burst_queue",
)
ACTIVE_WORKERS_GAUGE = Gauge(
    "active_worker_replicas",
    "Number of active inference workers reporting heartbeats in Redis",
)
INGEST_LATENCY_MS = Histogram(
    "gateway_ingest_latency_ms",
    "FastAPI CCSDS parse, validate, and enqueue latency in milliseconds",
    buckets=(0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0),
)

_START_TIME = time.time()
_redis_client: Optional[redis.Redis] = None


def get_redis() -> redis.Redis:
    """Return active Redis client, reconnecting lazily if needed."""
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.Redis.from_url(REDIS_URL, decode_responses=False, socket_connect_timeout=2.0)
    return _redis_client


def _set_redis_client(client: Optional[redis.Redis]) -> None:
    """Hook used by unit/e2e tests to inject an in-memory Redis implementation."""
    global _redis_client
    _redis_client = client


def _safe_redis_ping(r: redis.Redis) -> bool:
    try:
        return bool(r.ping())
    except Exception:
        return False


def _refresh_gauges(r: redis.Redis) -> Tuple[int, int, List[Dict[str, Any]]]:
    """Read queue depth and live worker heartbeats from Redis and update Prometheus gauges."""
    q_depth = int(r.llen(BURST_QUEUE_KEY))
    REDIS_QUEUE_DEPTH.set(q_depth)

    workers: List[Dict[str, Any]] = []
    try:
        for key in r.scan_iter(match=f"{WORKER_HEARTBEAT_PREFIX}*"):
            raw = r.get(key)
            if raw:
                try:
                    info = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
                    workers.append(info)
                except Exception:
                    workers.append({"worker_id": str(key)})
    except Exception:
        pass
    ACTIVE_WORKERS_GAUGE.set(len(workers))
    return q_depth, len(workers), workers


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        r = get_redis()
        if _safe_redis_ping(r):
            _refresh_gauges(r)
    except Exception:
        pass
    yield


app = FastAPI(
    title="LEO Satellite Burst RF Ingestion Gateway",
    description="CCSDS 133.0-B-2 packet validator and Redis event-driven ingestion gateway",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/ingest/burst", status_code=202)
async def ingest_burst(request: Request) -> Dict[str, Any]:
    """Validate an incoming CCSDS 133.0-B-2 burst packet and enqueue to Redis."""
    t0 = time.perf_counter()
    content_type = request.headers.get("content-type", "")

    if "application/json" in content_type:
        try:
            body = await request.json()
            raw_bytes = base64.b64decode(body["packet_b64"])
        except Exception as exc:
            BURSTS_REJECTED_TOTAL.inc()
            raise HTTPException(status_code=400, detail=f"Invalid JSON base64 payload: {exc}") from exc
    else:
        raw_bytes = await request.body()

    try:
        pkt = parse_ccsds_burst_packet(raw_bytes)
    except CCSDSValidationError as exc:
        BURSTS_REJECTED_TOTAL.inc()
        raise HTTPException(status_code=422, detail=f"CCSDS validation failed: {exc}") from exc

    request_id = str(uuid.uuid4())[:12]
    ingest_ts_ms = time.time() * 1000.0
    envelope = {
        "request_id": request_id,
        "ingest_ts_ms": ingest_ts_ms,
        "packet_b64": base64.b64encode(raw_bytes).decode("ascii"),
    }

    try:
        r = get_redis()
        queue_depth = int(r.rpush(BURST_QUEUE_KEY, json.dumps(envelope).encode("utf-8")))
        REDIS_QUEUE_DEPTH.set(queue_depth)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Redis unavailable: {exc}") from exc

    apid_hex = f"0x{pkt.primary.apid:03X}"
    BURSTS_INGESTED_TOTAL.inc()
    PACKETS_BY_APID_TOTAL.labels(apid=apid_hex).inc()
    ingest_ms = (time.perf_counter() - t0) * 1000.0
    INGEST_LATENCY_MS.observe(ingest_ms)

    return {
        "status": "queued",
        "request_id": request_id,
        "queue_key": BURST_QUEUE_KEY,
        "queue_depth": queue_depth,
        "apid": apid_hex,
        "seq_count": pkt.primary.seq_count,
        "packet_bytes": len(raw_bytes),
        "ingest_latency_ms": round(ingest_ms, 3),
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    r = get_redis()
    redis_ok = _safe_redis_ping(r)
    q_depth = int(r.llen(BURST_QUEUE_KEY)) if redis_ok else -1
    if redis_ok:
        REDIS_QUEUE_DEPTH.set(q_depth)
    return {
        "status": "ok" if redis_ok else "degraded",
        "redis_connected": redis_ok,
        "queue_depth": q_depth,
        "uptime_s": round(time.time() - _START_TIME, 1),
    }


@app.get("/metrics")
def metrics() -> Response:
    r = get_redis()
    if _safe_redis_ping(r):
        _refresh_gauges(r)
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/results")
def get_results(limit: int = Query(default=50, ge=1, le=MAX_RESULTS_RETURN)) -> Dict[str, Any]:
    r = get_redis()
    try:
        raw_items = r.lrange(RESULTS_LIST_KEY, 0, limit - 1)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Redis unavailable: {exc}") from exc

    results: List[Dict[str, Any]] = []
    for item in raw_items:
        try:
            text = item.decode("utf-8") if isinstance(item, (bytes, bytearray)) else item
            results.append(json.loads(text))
        except Exception:
            continue
    return {"count": len(results), "results": results}


@app.get("/api/status")
def get_status() -> Dict[str, Any]:
    r = get_redis()
    try:
        if not _safe_redis_ping(r):
            raise RuntimeError("Redis ping failed")
        q_depth, worker_count, workers = _refresh_gauges(r)
        processed_count = int(r.llen(RESULTS_LIST_KEY))
        recent_raw = r.lrange(RESULTS_LIST_KEY, 0, 199)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Redis unavailable: {exc}") from exc

    e2e_lats: List[float] = []
    inf_lats: List[float] = []
    cold_starts: List[float] = [float(w["cold_start_s"]) for w in workers if "cold_start_s" in w]
    for item in recent_raw:
        try:
            obj = json.loads(item.decode("utf-8") if isinstance(item, (bytes, bytearray)) else item)
            if "e2e_latency_ms" in obj:
                e2e_lats.append(float(obj["e2e_latency_ms"]))
            if "inference_latency_ms" in obj:
                inf_lats.append(float(obj["inference_latency_ms"]))
            if not cold_starts and "worker_cold_start_s" in obj:
                cold_starts.append(float(obj["worker_cold_start_s"]))
        except Exception:
            continue

    def _pct(arr: List[float], q: float) -> float:
        return round(float(np.percentile(arr, q)), 3) if arr else 0.0

    return {
        "redis_connected": True,
        "queue_depth": q_depth,
        "processed_count": processed_count,
        "active_workers": worker_count,
        "workers": workers,
        "worker_cold_start_s": round(float(np.mean(cold_starts)), 3) if cold_starts else 0.0,
        "e2e_latency_ms": {
            "p50": _pct(e2e_lats, 50),
            "p95": _pct(e2e_lats, 95),
            "p99": _pct(e2e_lats, 99),
        },
        "inference_latency_ms": {
            "p50": _pct(inf_lats, 50),
            "p95": _pct(inf_lats, 95),
            "p99": _pct(inf_lats, 99),
        },
        "uptime_s": round(time.time() - _START_TIME, 1),
    }


@app.delete("/api/clear")
def clear_state() -> Dict[str, Any]:
    r = get_redis()
    try:
        r.delete(BURST_QUEUE_KEY, RESULTS_LIST_KEY)
        REDIS_QUEUE_DEPTH.set(0)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Redis unavailable: {exc}") from exc
    return {"status": "cleared"}
