"""Event-Driven RF Burst Inference Worker powered by ONNX Runtime & Redis BLPOP.

Stateless worker designed for Kubernetes KEDA Redis Lists scale-to-zero (`0 -> N -> 0`).
Also exposes `RFInferenceEngine` so Streamlit standalone fallback mode can execute the
exact same ONNX Runtime inference pipeline in-process.
"""

from __future__ import annotations

import base64
import json
import os
import signal
import socket
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import redis
from prometheus_client import Counter, Gauge, Histogram, start_http_server

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.ccsds import MODULATION_CLASSES, format_hex_dump, parse_ccsds_burst_packet
from common.signal_gen import (
    DEFAULT_SAMPLE_RATE_HZ,
    estimate_cfo_hz,
    estimate_snr_db,
    iq_to_model_tensor,
)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
BURST_QUEUE_KEY = os.getenv("BURST_QUEUE_KEY", "leo_burst_queue")
RESULTS_LIST_KEY = os.getenv("RESULTS_LIST_KEY", "leo_processed_results")
WORKER_HEARTBEAT_PREFIX = os.getenv("WORKER_HEARTBEAT_PREFIX", "leo_worker_hb:")
MODEL_PATH = Path(os.getenv("ONNX_MODEL_PATH", str(Path(__file__).resolve().parent / "rf_classifier.onnx")))
WORKER_METRICS_PORT = int(os.getenv("WORKER_METRICS_PORT", "9100"))
MAX_RESULTS_RETAINED = int(os.getenv("MAX_RESULTS_RETAINED", "500"))
WORKER_ID = os.getenv("WORKER_ID", f"{socket.gethostname()}-{str(uuid.uuid4())[:6]}")

# Prometheus metrics
WORKER_COLD_START_SECONDS = Gauge(
    "worker_cold_start_seconds",
    "Elapsed time in seconds from worker process boot until ONNX Runtime model warmup finished",
)
INFERENCE_LATENCY_MS = Histogram(
    "inference_latency_ms",
    "Single-burst ONNX Runtime inference + DSP estimation latency in milliseconds",
    buckets=(0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0),
)
E2E_LATENCY_MS = Histogram(
    "e2e_latency_ms",
    "End-to-end burst latency from FastAPI ingestion to Redis result commit in milliseconds",
    buckets=(1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0),
)
BURSTS_PROCESSED_TOTAL = Counter(
    "bursts_processed_total",
    "Total number of LEO RF bursts processed by this worker",
)
PREDICTED_MOD_TOTAL = Counter(
    "predicted_modulation_total",
    "Predicted modulation classification counts",
    ["modulation"],
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x)


class RFInferenceEngine:
    """Reusable ONNX Runtime inference + blind SNR/CFO estimator engine."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        t0 = time.perf_counter()
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found at {self.model_path}. Run `python worker/export_dummy_onnx.py` first."
            )
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = int(os.getenv("ORT_INTRA_THREADS", "1"))
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        # Warm up session so first real burst does not pay JIT/allocation penalty
        dummy = np.zeros((1, 2, 256), dtype=np.float32)
        self.session.run([self.output_name], {self.input_name: dummy})
        self.cold_start_s = float(time.perf_counter() - t0)

    def infer_packet(
        self,
        raw_packet_bytes: bytes,
        ingest_ts_ms: Optional[float] = None,
        request_id: Optional[str] = None,
        worker_id: str = "standalone",
        sample_rate_hz: float = DEFAULT_SAMPLE_RATE_HZ,
    ) -> Dict[str, Any]:
        """Parse CCSDS burst, run ONNX modulation classifier + SNR/CFO estimators."""
        t0 = time.perf_counter()
        pkt = parse_ccsds_burst_packet(raw_packet_bytes)
        tensor = iq_to_model_tensor(pkt.iq_samples)

        t_ort = time.perf_counter()
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0][0]
        ort_ms = (time.perf_counter() - t_ort) * 1000.0

        probs = _softmax(np.asarray(logits, dtype=np.float64))
        pred_idx = int(np.argmax(probs))
        pred_mod = MODULATION_CLASSES[pred_idx]
        confidences = {MODULATION_CLASSES[i]: round(float(probs[i]), 4) for i in range(len(MODULATION_CLASSES))}

        est_snr = estimate_snr_db(pkt.iq_samples, modulation_hint=pred_mod)
        est_cfo = estimate_cfo_hz(pkt.iq_samples, modulation_hint=pred_mod, sample_rate_hz=sample_rate_hz)

        total_inf_ms = (time.perf_counter() - t0) * 1000.0
        now_ms = time.time() * 1000.0
        e2e_ms = max(total_inf_ms, now_ms - ingest_ts_ms) if ingest_ts_ms is not None else total_inf_ms

        sec_dict = pkt.secondary.to_dict() if pkt.secondary is not None else {}
        iq_preview_i = [round(float(v), 4) for v in pkt.iq_samples.real[:256]]
        iq_preview_q = [round(float(v), 4) for v in pkt.iq_samples.imag[:256]]

        return {
            "request_id": request_id or str(uuid.uuid4())[:12],
            "worker_id": worker_id,
            "worker_cold_start_s": round(self.cold_start_s, 4),
            "processed_ts_ms": now_ms,
            "ingest_ts_ms": ingest_ts_ms if ingest_ts_ms is not None else now_ms - total_inf_ms,
            "primary_header": pkt.primary.to_dict(),
            "secondary_header": sec_dict,
            "hex_dump": format_hex_dump(raw_packet_bytes, max_bytes=96),
            "raw_packet_b64": base64.b64encode(raw_packet_bytes).decode("ascii"),
            "predicted_modulation": pred_mod,
            "confidence": round(float(probs[pred_idx]), 4),
            "confidences": confidences,
            "estimated_snr_db": round(est_snr, 2),
            "estimated_cfo_hz": round(est_cfo, 1),
            "ort_latency_ms": round(ort_ms, 3),
            "inference_latency_ms": round(total_inf_ms, 3),
            "e2e_latency_ms": round(e2e_ms, 3),
            "iq_i": iq_preview_i,
            "iq_q": iq_preview_q,
        }


def _decode_queue_item(raw_item: bytes) -> Tuple[bytes, Optional[float], Optional[str]]:
    """Decode either JSON envelope (`{packet_b64, ingest_ts_ms, request_id}`) or raw CCSDS bytes."""
    if raw_item.startswith(b"{"):
        env = json.loads(raw_item.decode("utf-8"))
        pkt_bytes = base64.b64decode(env["packet_b64"])
        return pkt_bytes, env.get("ingest_ts_ms"), env.get("request_id")
    return raw_item, None, None


def process_single_burst(
    r: redis.Redis,
    engine: RFInferenceEngine,
    raw_item: bytes,
    worker_id: str = WORKER_ID,
) -> Dict[str, Any]:
    """Process one dequeued item and commit the result to `leo_processed_results`."""
    pkt_bytes, ingest_ts_ms, request_id = _decode_queue_item(raw_item)
    result = engine.infer_packet(
        raw_packet_bytes=pkt_bytes,
        ingest_ts_ms=ingest_ts_ms,
        request_id=request_id,
        worker_id=worker_id,
    )
    payload = json.dumps(result).encode("utf-8")
    pipe = r.pipeline()
    pipe.lpush(RESULTS_LIST_KEY, payload)
    pipe.ltrim(RESULTS_LIST_KEY, 0, MAX_RESULTS_RETAINED - 1)
    pipe.execute()

    BURSTS_PROCESSED_TOTAL.inc()
    PREDICTED_MOD_TOTAL.labels(modulation=result["predicted_modulation"]).inc()
    INFERENCE_LATENCY_MS.observe(result["inference_latency_ms"])
    E2E_LATENCY_MS.observe(result["e2e_latency_ms"])
    return result


def _publish_heartbeat(r: redis.Redis, engine: RFInferenceEngine, processed_local: int) -> None:
    hb = {
        "worker_id": WORKER_ID,
        "cold_start_s": round(engine.cold_start_s, 4),
        "processed_local": processed_local,
        "last_seen_s": time.time(),
    }
    r.setex(f"{WORKER_HEARTBEAT_PREFIX}{WORKER_ID}", 10, json.dumps(hb).encode("utf-8"))


def run_worker() -> None:
    boot_t0 = time.perf_counter()
    print(f"[worker:{WORKER_ID}] Booting ONNX Runtime engine from {MODEL_PATH}...")
    engine = RFInferenceEngine(MODEL_PATH)

    r = redis.Redis.from_url(REDIS_URL, decode_responses=False, socket_connect_timeout=5.0)
    while True:
        try:
            r.ping()
            break
        except Exception as exc:
            print(f"[worker:{WORKER_ID}] Waiting for Redis ({REDIS_URL}): {exc}")
            time.sleep(1.0)

    total_cold_start = float(time.perf_counter() - boot_t0)
    engine.cold_start_s = total_cold_start
    WORKER_COLD_START_SECONDS.set(total_cold_start)
    print(f"[worker:{WORKER_ID}] Ready in {total_cold_start:.3f}s. Listening on {BURST_QUEUE_KEY}...")

    try:
        start_http_server(WORKER_METRICS_PORT)
        print(f"[worker:{WORKER_ID}] Prometheus metrics exposed on :{WORKER_METRICS_PORT}/metrics")
    except OSError as exc:
        print(f"[worker:{WORKER_ID}] Could not bind metrics port {WORKER_METRICS_PORT}: {exc}")

    stop_requested = False

    def _handle_signal(_sig, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"[worker:{WORKER_ID}] Shutdown signal received; exiting after current burst.")

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    processed_local = 0
    last_hb = 0.0

    while not stop_requested:
        now = time.time()
        if now - last_hb >= 3.0:
            try:
                _publish_heartbeat(r, engine, processed_local)
                last_hb = now
            except Exception as exc:
                print(f"[worker:{WORKER_ID}] Heartbeat error: {exc}")

        try:
            item = r.blpop(BURST_QUEUE_KEY, timeout=2)
        except Exception as exc:
            print(f"[worker:{WORKER_ID}] Redis BLPOP error: {exc}")
            time.sleep(1.0)
            continue

        if item is None:
            continue

        _, raw_payload = item
        try:
            res = process_single_burst(r, engine, raw_payload, worker_id=WORKER_ID)
            processed_local += 1
            if processed_local == 1 or processed_local % 10 == 0:
                print(
                    f"[worker:{WORKER_ID}] seq={res['primary_header']['seq_count']:03d} "
                    f"pred={res['predicted_modulation']} ({res['confidence']*100:.1f}%) "
                    f"SNR={res['estimated_snr_db']:+.1f}dB "
                    f"inf={res['inference_latency_ms']:.2f}ms "
                    f"e2e={res['e2e_latency_ms']:.2f}ms"
                )
        except Exception as exc:
            print(f"[worker:{WORKER_ID}] Failed processing burst: {exc}")

    try:
        r.delete(f"{WORKER_HEARTBEAT_PREFIX}{WORKER_ID}")
    except Exception:
        pass
    print(f"[worker:{WORKER_ID}] Stopped cleanly (processed={processed_local}).")


if __name__ == "__main__":
    run_worker()
