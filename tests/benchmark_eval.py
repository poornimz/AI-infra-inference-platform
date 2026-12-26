"""Reproducible physical-layer ML & runtime latency benchmark for IEEE-style README tables."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.ccsds import MODULATION_CLASSES, build_ccsds_burst_packet
from common.signal_gen import DEFAULT_SAMPLE_RATE_HZ, estimate_cfo_hz, estimate_snr_db, generate_iq_burst
from worker.export_dummy_onnx import RFResNet1D
from worker.inference_worker import MODEL_PATH, RFInferenceEngine


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> float:
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s))


def run_benchmark() -> None:
    rng = np.random.default_rng(2026)
    engine = RFInferenceEngine(MODEL_PATH)
    snr_grid = np.arange(-6, 19, 3, dtype=float)
    trials_per_snr = 40

    print("=== Physical-Layer & ML Metrics (SNR sweep: -6 dB to +18 dB, residual CFO ±1500 Hz) ===")
    summary_rows = {}
    all_true, all_pred = [], []

    for ci, mod in enumerate(MODULATION_CLASSES):
        y_true_m, y_pred_m = [], []
        snr_errs, cfo_errs = [], []
        for snr_db in snr_grid:
            for _ in range(trials_per_snr):
                cfo_true = float(rng.uniform(-1500.0, 1500.0))
                iq, _ = generate_iq_burst(mod, snr_db, cfo_hz=cfo_true, rng=rng)
                x = np.stack([iq.real, iq.imag], axis=0).astype(np.float32)[None]
                logits = engine.session.run([engine.output_name], {engine.input_name: x})[0][0]
                pred_idx = int(np.argmax(logits))
                y_true_m.append(ci)
                y_pred_m.append(pred_idx)
                all_true.append(ci)
                all_pred.append(pred_idx)

                est_snr = estimate_snr_db(iq, modulation_hint=mod)
                est_cfo = estimate_cfo_hz(iq, modulation_hint=mod, sample_rate_hz=DEFAULT_SAMPLE_RATE_HZ)
                snr_errs.append(est_snr - snr_db)
                cfo_errs.append(abs(est_cfo - cfo_true))

        acc = float(np.mean(np.array(y_true_m) == np.array(y_pred_m))) * 100.0
        rmse_snr = float(np.sqrt(np.mean(np.square(snr_errs))))
        mae_cfo = float(np.mean(cfo_errs))
        summary_rows[mod] = {
            "acc_pct": round(acc, 2),
            "snr_rmse_db": round(rmse_snr, 2),
            "cfo_mae_hz": round(mae_cfo, 1),
        }
        print(f"  {mod:8s} | Top-1 Acc={acc:6.2f}% | SNR RMSE={rmse_snr:.2f} dB | CFO MAE={mae_cfo:6.1f} Hz")

    overall_acc = float(np.mean(np.array(all_true) == np.array(all_pred))) * 100.0
    overall_f1 = macro_f1(np.array(all_true), np.array(all_pred)) * 100.0
    print(f"  OVERALL  | Top-1 Acc={overall_acc:6.2f}% | Macro F1={overall_f1:6.2f}%")

    # Runtime ablation: PyTorch eager vs ONNX Runtime FP32 (CPU batch=1)
    print("\n=== Runtime Latency Benchmark (CPU, batch=1, 300 runs after 30 warmup) ===")
    dummy_np = np.random.randn(1, 2, 256).astype(np.float32)
    dummy_pt = torch.from_numpy(dummy_np)

    pt_model = RFResNet1D(num_classes=4).eval()
    with torch.no_grad():
        for _ in range(30):
            pt_model(dummy_pt)
        pt_lats = []
        for _ in range(300):
            t0 = time.perf_counter()
            pt_model(dummy_pt)
            pt_lats.append((time.perf_counter() - t0) * 1000.0)

    for _ in range(30):
        engine.session.run([engine.output_name], {engine.input_name: dummy_np})
    ort_lats = []
    for _ in range(300):
        t0 = time.perf_counter()
        engine.session.run([engine.output_name], {engine.input_name: dummy_np})
        ort_lats.append((time.perf_counter() - t0) * 1000.0)

    # Full packet parse + ONNX + SNR + CFO pipeline latency
    iq, _ = generate_iq_burst("QPSK", 12.0, 300.0, rng=rng)
    pkt = build_ccsds_burst_packet(iq, "NOAA-19", 1, time.time(), 45.0, 180.0, 1200.0, 950.0, "QPSK")
    for _ in range(20):
        engine.infer_packet(pkt)
    pipe_lats = []
    t_all0 = time.perf_counter()
    for _ in range(300):
        t0 = time.perf_counter()
        engine.infer_packet(pkt)
        pipe_lats.append((time.perf_counter() - t0) * 1000.0)
    throughput = 300.0 / (time.perf_counter() - t_all0)

    out = {
        "overall_acc_pct": round(overall_acc, 2),
        "macro_f1_pct": round(overall_f1, 2),
        "per_mod": summary_rows,
        "ort_cold_start_s": round(engine.cold_start_s, 4),
        "pytorch_eager_ms": {
            "p50": round(float(np.percentile(pt_lats, 50)), 3),
            "p95": round(float(np.percentile(pt_lats, 95)), 3),
            "p99": round(float(np.percentile(pt_lats, 99)), 3),
        },
        "onnx_fp32_ms": {
            "p50": round(float(np.percentile(ort_lats, 50)), 3),
            "p95": round(float(np.percentile(ort_lats, 95)), 3),
            "p99": round(float(np.percentile(ort_lats, 99)), 3),
        },
        "full_worker_packet_ms": {
            "p50": round(float(np.percentile(pipe_lats, 50)), 3),
            "p95": round(float(np.percentile(pipe_lats, 95)), 3),
            "p99": round(float(np.percentile(pipe_lats, 99)), 3),
        },
        "single_worker_throughput_bps": round(throughput, 1),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run_benchmark()
