"""Comprehensive unit and end-to-end dry-run verification suite."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pytest
from fastapi.testclient import TestClient

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.ccsds import (
    CCSDSValidationError,
    MODULATION_CLASSES,
    build_ccsds_burst_packet,
    format_hex_dump,
    parse_ccsds_burst_packet,
)
from common.orbital import GROUND_STATIONS, get_best_pass_window
from common.signal_gen import generate_iq_burst, select_acm_modulation
from gateway import main as gw_main
from simulator.pass_ccsds_bridge import create_burst_packet_from_sample, stream_pass_to_gateway
from worker.inference_worker import MODEL_PATH, RFInferenceEngine, process_single_burst


class InMemoryRedis:
    """Minimal synchronous Redis-compatible stub for deterministic E2E dry-run testing."""

    def __init__(self) -> None:
        self.lists: Dict[str, List[bytes]] = {}
        self.kv: Dict[str, bytes] = {}

    def ping(self) -> bool:
        return True

    def rpush(self, key: str, value: bytes) -> int:
        self.lists.setdefault(key, []).append(bytes(value))
        return len(self.lists[key])

    def lpush(self, key: str, value: bytes) -> int:
        self.lists.setdefault(key, []).insert(0, bytes(value))
        return len(self.lists[key])

    def ltrim(self, key: str, start: int, end: int) -> bool:
        arr = self.lists.get(key, [])
        if end < 0:
            end = len(arr) + end
        self.lists[key] = arr[start : end + 1]
        return True

    def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    def lrange(self, key: str, start: int, end: int) -> List[bytes]:
        arr = self.lists.get(key, [])
        if end < 0:
            end = len(arr) + end
        return list(arr[start : end + 1])

    def blpop(self, key: str, timeout: int = 1) -> Optional[Tuple[str, bytes]]:
        arr = self.lists.get(key, [])
        if not arr:
            return None
        return key, arr.pop(0)

    def setex(self, key: str, _ttl: int, value: bytes) -> bool:
        self.kv[key] = bytes(value)
        return True

    def get(self, key: str) -> Optional[bytes]:
        return self.kv.get(key)

    def scan_iter(self, match: str = "*"):
        prefix = match.rstrip("*")
        for k in list(self.kv.keys()):
            if k.startswith(prefix):
                yield k

    def delete(self, *keys: str) -> int:
        removed = 0
        for k in keys:
            if k in self.lists:
                del self.lists[k]
                removed += 1
            if k in self.kv:
                del self.kv[k]
                removed += 1
        return removed

    def pipeline(self):
        return _InMemoryPipeline(self)


class _InMemoryPipeline:
    def __init__(self, backend: InMemoryRedis) -> None:
        self.backend = backend
        self.ops = []

    def lpush(self, key: str, value: bytes):
        self.ops.append(("lpush", key, value))
        return self

    def ltrim(self, key: str, start: int, end: int):
        self.ops.append(("ltrim", key, start, end))
        return self

    def execute(self):
        out = []
        for op in self.ops:
            if op[0] == "lpush":
                out.append(self.backend.lpush(op[1], op[2]))
            elif op[0] == "ltrim":
                out.append(self.backend.ltrim(op[1], op[2], op[3]))
        self.ops.clear()
        return out


def test_ccsds_roundtrip_and_validation() -> None:
    rng = np.random.default_rng(7)
    iq, _ = generate_iq_burst("8PSK", snr_db=14.0, cfo_hz=420.0, rng=rng)
    raw = build_ccsds_burst_packet(
        iq_samples=iq,
        satellite_name="NOAA-19",
        seq_count=42,
        timestamp_s=time.time(),
        elevation_deg=52.5,
        azimuth_deg=187.3,
        doppler_hz=-1450.2,
        slant_range_km=1120.4,
        nominal_modulation="8PSK",
        seq_flags=3,
    )
    assert len(raw) == 6 + 28 + 256 * 8
    pkt = parse_ccsds_burst_packet(raw)
    assert pkt.primary.version == 0
    assert pkt.primary.pkt_type == 0
    assert pkt.primary.sec_hdr_flag == 1
    assert pkt.primary.apid == 0x101
    assert pkt.primary.seq_count == 42
    assert pkt.primary.seq_flags == 3
    assert pkt.primary.pkt_data_len == 28 + 256 * 8 - 1
    assert pkt.secondary is not None
    assert pkt.secondary.nominal_modulation == "8PSK"
    assert np.allclose(pkt.iq_samples, iq, atol=1e-6)
    assert "PRI+SEC" in format_hex_dump(raw)

    # Corrupted version field must fail validation
    bad = bytearray(raw)
    bad[0] = (bad[0] & 0x1F) | (0x3 << 5)
    with pytest.raises(CCSDSValidationError):
        parse_ccsds_burst_packet(bytes(bad))

    # Truncated packet must fail validation
    with pytest.raises(CCSDSValidationError):
        parse_ccsds_burst_packet(raw[:-4])


def test_orbital_passes_and_bridge_dry_run() -> None:
    st = GROUND_STATIONS["Bengaluru / ISTRAC"]
    best, all_passes = get_best_pass_window(
        satellite_name="NOAA-19",
        lat_deg=st["lat"],
        lon_deg=st["lon"],
        elev_m=st["elev_m"],
        elev_mask_deg=10.0,
        station_name="Bengaluru / ISTRAC",
    )
    assert len(best.samples) >= 25
    assert best.max_elevation_deg >= 10.0
    assert len(all_passes) >= 1
    assert select_acm_modulation(8.0) == "BPSK"
    assert select_acm_modulation(20.0) == "QPSK"
    assert select_acm_modulation(40.0) == "8PSK"
    assert select_acm_modulation(70.0) == "16-APSK"

    summary = stream_pass_to_gateway(
        satellite_name="ISS",
        station_name="Svalbard (SvalSat)",
        elev_mask_deg=10.0,
        gateway_url="http://unused",
        burst_rate_hz=100.0,
        max_bursts=6,
        dry_run=True,
    )
    assert summary["sent"] == 6
    assert summary["errors"] == 0


def test_end_to_end_gateway_redis_worker_flow() -> None:
    assert MODEL_PATH.exists(), f"Missing ONNX model at {MODEL_PATH}"
    fake_redis = InMemoryRedis()
    gw_main._set_redis_client(fake_redis)  # type: ignore[arg-type]
    client = TestClient(gw_main.app)

    # Health check
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["redis_connected"] is True

    # Invalid packet rejected with 422
    bad_resp = client.post("/ingest/burst", content=b"\xFF\x00\x00\x00", headers={"Content-Type": "application/octet-stream"})
    assert bad_resp.status_code == 422

    # Generate 8 bursts across a NOAA-19 pass and POST to FastAPI gateway
    st = GROUND_STATIONS["Bengaluru / ISTRAC"]
    best_pass, _ = get_best_pass_window("NOAA-19", st["lat"], st["lon"], st["elev_m"], 10.0, "Bengaluru / ISTRAC")
    idxs = np.linspace(0, len(best_pass.samples) - 1, 8, dtype=int)
    rng = np.random.default_rng(123)

    for seq_i, s_idx in enumerate(idxs):
        burst = create_burst_packet_from_sample(
            sample=best_pass.samples[int(s_idx)],
            satellite_name="NOAA-19",
            seq_count=seq_i,
            snr_db_override=15.0,
            cfo_hz_override=250.0,
            rng=rng,
        )
        r = client.post(
            "/ingest/burst",
            content=burst["packet_bytes"],
            headers={"Content-Type": "application/octet-stream"},
        )
        assert r.status_code == 202
        body = r.json()
        assert body["status"] == "queued"
        assert body["queue_depth"] == seq_i + 1

    # Simulate active worker consuming all queued frames via ONNX Runtime
    engine = RFInferenceEngine(MODEL_PATH)
    fake_redis.setex(
        "leo_worker_hb:test-worker-0",
        10,
        json.dumps({"worker_id": "test-worker-0", "cold_start_s": engine.cold_start_s}).encode("utf-8"),
    )

    processed = 0
    while fake_redis.llen(gw_main.BURST_QUEUE_KEY) > 0:
        item = fake_redis.blpop(gw_main.BURST_QUEUE_KEY, timeout=1)
        assert item is not None
        res = process_single_burst(fake_redis, engine, item[1], worker_id="test-worker-0")  # type: ignore[arg-type]
        assert res["predicted_modulation"] in MODULATION_CLASSES
        assert 0.0 <= res["confidence"] <= 1.0
        assert res["inference_latency_ms"] > 0.0
        processed += 1

    assert processed == 8
    assert fake_redis.llen(gw_main.BURST_QUEUE_KEY) == 0

    status = client.get("/api/status").json()
    assert status["queue_depth"] == 0
    assert status["processed_count"] == 8
    assert status["active_workers"] == 1
    assert status["e2e_latency_ms"]["p50"] > 0

    results = client.get("/api/results?limit=10").json()
    assert results["count"] == 8

    # Prometheus metrics endpoint check
    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "bursts_ingested_total" in metrics_resp.text
    assert "redis_queue_depth" in metrics_resp.text

    # Clear endpoint check
    clr = client.delete("/api/clear")
    assert clr.status_code == 200
    assert fake_redis.llen(gw_main.RESULTS_LIST_KEY) == 0
    gw_main._set_redis_client(None)
