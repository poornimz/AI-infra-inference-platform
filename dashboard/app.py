"""Streamlit Mission Control & AI Infrastructure Dashboard.

Single pane of glass for the LEO Satellite Pass & Burst RF Inference Platform:
  - Tab 1: Live Pass & Skyplot Mission Control (Polar Skyplot, Doppler curve, Launch/Inject controls)
  - Tab 2: CCSDS Packet & RF Signal Inspector (6-byte CCSDS 133.0-B-2 header, hex dump, I/Q constellation, ONNX probs)
  - Tab 3: AI Infrastructure & Autoscaling Telemetry (Redis queue depth, 0->N->0 replicas, cold-start, p50/p95/p99)

Runs seamlessly against a live FastAPI + Redis + Worker stack, or automatically falls back
to Standalone Mode (in-process Skyfield + CCSDS + ONNX Runtime inference) when offline.
"""

from __future__ import annotations

import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.ccsds import MODULATION_CLASSES
from common.orbital import GROUND_STATIONS, TLE_CATALOG, PassSample, PassWindow, get_best_pass_window
from simulator.pass_ccsds_bridge import create_burst_packet_from_sample
from worker.inference_worker import MODEL_PATH, RFInferenceEngine

DEFAULT_GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000")

# Aerospace dark palette
BG_DARK = "#0B1120"
PANEL_DARK = "#111A2E"
GRID_COLOR = "#22304D"
TEXT_MAIN = "#E2E8F0"
TEXT_MUTED = "#94A3B8"
ACCENT_CYAN = "#38BDF8"
ACCENT_EMERALD = "#10B981"
ACCENT_AMBER = "#F59E0B"
ACCENT_ROSE = "#F43F5E"
MOD_COLORS = {
    "BPSK": "#F43F5E",
    "QPSK": "#F59E0B",
    "8PSK": "#38BDF8",
    "16-APSK": "#10B981",
}

st.set_page_config(
    page_title="LEO Burst RF Mission Control",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {BG_DARK};
        color: {TEXT_MAIN};
    }}
    div[data-testid="stMetric"] {{
        background-color: {PANEL_DARK};
        border: 1px solid {GRID_COLOR};
        border-radius: 10px;
        padding: 12px 16px;
    }}
    div[data-testid="stMetricLabel"] {{
        color: {TEXT_MUTED};
        font-size: 0.80rem;
    }}
    div[data-testid="stMetricValue"] {{
        color: {TEXT_MAIN};
        font-size: 1.35rem;
        font-weight: 600;
    }}
    .hex-box {{
        background-color: #070C17;
        border: 1px solid {GRID_COLOR};
        border-radius: 8px;
        padding: 12px;
        font-family: 'Cascadia Code', 'Fira Code', 'Consolas', monospace;
        font-size: 0.78rem;
        color: #7DD3FC;
        white-space: pre;
        overflow-x: auto;
        line-height: 1.45;
    }}
    .mode-badge-live {{
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid {ACCENT_EMERALD};
        color: #6EE7B7;
        padding: 6px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.82rem;
    }}
    .mode-badge-standalone {{
        background: rgba(245, 158, 11, 0.16);
        border: 1px solid {ACCENT_AMBER};
        color: #FCD34D;
        padding: 6px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.82rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading ONNX Runtime RF classifier...")
def load_standalone_engine() -> Optional[RFInferenceEngine]:
    try:
        return RFInferenceEngine(MODEL_PATH)
    except Exception:
        return None


def check_backend_live(gateway_url: str) -> Tuple[bool, Optional[Dict[str, Any]]]:
    try:
        with httpx.Client(timeout=1.2) as client:
            resp = client.get(f"{gateway_url.rstrip('/')}/health")
            if resp.status_code == 200:
                data = resp.json()
                return bool(data.get("redis_connected", False)), data
    except Exception:
        pass
    return False, None


def init_state() -> None:
    defaults = {
        "results": [],
        "seq_counter": 0,
        "cursor_idx": 0,
        "infra_history": [],
        "sim_keda_replicas": 0,
        "last_queue_depth": 0,
        "last_cold_start_s": 0.0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def record_infra_sample(queue_depth: int, active_workers: int, p50: float, p95: float, p99: float, cold_start_s: float) -> None:
    hist: List[Dict[str, Any]] = st.session_state["infra_history"]
    hist.append(
        {
            "ts": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "queue_depth": int(queue_depth),
            "active_workers": int(active_workers),
            "p50_ms": float(p50),
            "p95_ms": float(p95),
            "p99_ms": float(p99),
            "cold_start_s": float(cold_start_s),
        }
    )
    if len(hist) > 120:
        st.session_state["infra_history"] = hist[-120:]


def compute_latency_percentiles(results: List[Dict[str, Any]]) -> Tuple[float, float, float]:
    lats = [float(r["e2e_latency_ms"]) for r in results if "e2e_latency_ms" in r]
    if not lats:
        return 0.0, 0.0, 0.0
    return (
        float(np.percentile(lats, 50)),
        float(np.percentile(lats, 95)),
        float(np.percentile(lats, 99)),
    )


def submit_single_burst(
    live_mode: bool,
    gateway_url: str,
    sample: PassSample,
    satellite_name: str,
    mod_override: Optional[str] = None,
    snr_override: Optional[float] = None,
    cfo_override: Optional[float] = None,
    seq_flags: int = 3,
    rng: Optional[np.random.Generator] = None,
) -> Optional[Dict[str, Any]]:
    seq = int(st.session_state["seq_counter"])
    st.session_state["seq_counter"] = (seq + 1) % 16384
    burst = create_burst_packet_from_sample(
        sample=sample,
        satellite_name=satellite_name,
        seq_count=seq,
        seq_flags=seq_flags,
        modulation_override=mod_override,
        snr_db_override=snr_override,
        cfo_hz_override=cfo_override,
        rng=rng,
    )
    pkt_bytes: bytes = burst["packet_bytes"]  # type: ignore[assignment]

    if live_mode:
        try:
            with httpx.Client(timeout=5.0) as client:
                r = client.post(
                    f"{gateway_url.rstrip('/')}/ingest/burst",
                    content=pkt_bytes,
                    headers={"Content-Type": "application/octet-stream"},
                )
                r.raise_for_status()
                return r.json()
        except Exception as exc:
            st.error(f"Gateway ingest failed: {exc}")
            return None

    # Standalone in-process ONNX inference fallback
    engine = load_standalone_engine()
    if engine is None:
        st.error("Standalone ONNX model not found. Run `python worker/export_dummy_onnx.py` first.")
        return None

    t_ingest = time.time() * 1000.0
    result = engine.infer_packet(
        raw_packet_bytes=pkt_bytes,
        ingest_ts_ms=t_ingest,
        worker_id="standalone-onnx-0",
    )
    st.session_state["results"].insert(0, result)
    st.session_state["results"] = st.session_state["results"][:250]
    st.session_state["last_cold_start_s"] = engine.cold_start_s
    return result


def fetch_live_telemetry(gateway_url: str) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    status_data: Optional[Dict[str, Any]] = None
    results: List[Dict[str, Any]] = []
    try:
        with httpx.Client(timeout=2.5) as client:
            rs = client.get(f"{gateway_url.rstrip('/')}/api/status")
            if rs.status_code == 200:
                status_data = rs.json()
            rr = client.get(f"{gateway_url.rstrip('/')}/api/results", params={"limit": 120})
            if rr.status_code == 200:
                results = rr.json().get("results", [])
    except Exception:
        pass
    return status_data, results


# --- Plotting helpers (dark aerospace theme) ---
def make_skyplot(pass_win: PassWindow, active_idx: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.6, 5.2), subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor(PANEL_DARK)
    ax.set_facecolor(BG_DARK)

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 90)
    ax.set_yticks([0, 30, 60, 90])
    ax.set_yticklabels(["90°", "60°", "30°", "0°"], color=TEXT_MUTED, fontsize=8)
    ax.tick_params(axis="x", colors=TEXT_MUTED, labelsize=8)
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.7)
    ax.spines["polar"].set_color(GRID_COLOR)

    # AOS elevation mask ring (radius = 90 - mask_deg)
    mask_r = 90.0 - pass_win.elev_mask_deg
    theta_ring = np.linspace(0, 2 * math.pi, 180)
    ax.plot(theta_ring, np.full_like(theta_ring, mask_r), color=ACCENT_AMBER, linestyle=":", linewidth=1.6, label=f"AOS Mask ({pass_win.elev_mask_deg:.0f}°)")

    az_rad = np.deg2rad([s.azimuth_deg for s in pass_win.samples])
    radii = np.array([90.0 - s.elevation_deg for s in pass_win.samples])

    # Color trajectory segments by ACM modulation
    for i in range(len(pass_win.samples) - 1):
        c = MOD_COLORS.get(pass_win.samples[i].acm_modulation, ACCENT_CYAN)
        ax.plot(az_rad[i : i + 2], radii[i : i + 2], color=c, linewidth=2.6, alpha=0.9)

    tca_idx = int(np.argmax([s.elevation_deg for s in pass_win.samples]))
    ax.scatter(az_rad[0], radii[0], color=ACCENT_EMERALD, s=65, zorder=5, label="AOS")
    ax.scatter(az_rad[tca_idx], radii[tca_idx], color=ACCENT_AMBER, marker="*", s=160, zorder=6, label=f"TCA ({pass_win.max_elevation_deg:.1f}°)")
    ax.scatter(az_rad[-1], radii[-1], color=ACCENT_ROSE, s=65, zorder=5, label="LOS")

    cur_idx = max(0, min(active_idx, len(pass_win.samples) - 1))
    ax.scatter(az_rad[cur_idx], radii[cur_idx], color="#FFFFFF", edgecolor=ACCENT_CYAN, linewidth=2.0, s=110, zorder=7, label="Satellite")

    ax.set_title(f"{pass_win.satellite_name} Polar Skyplot — {pass_win.station_name}", color=TEXT_MAIN, fontsize=11, pad=14)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.18, -0.18), ncol=3, frameon=False, fontsize=7.5, labelcolor=TEXT_MAIN)
    fig.tight_layout()
    return fig


def make_doppler_elev_chart(pass_win: PassWindow, active_idx: int) -> plt.Figure:
    fig, ax1 = plt.subplots(figsize=(6.0, 5.2))
    fig.patch.set_facecolor(PANEL_DARK)
    ax1.set_facecolor(BG_DARK)

    t_s = np.array([s.elapsed_s for s in pass_win.samples])
    elev = np.array([s.elevation_deg for s in pass_win.samples])
    dop_khz = np.array([s.doppler_hz / 1000.0 for s in pass_win.samples])

    l1 = ax1.plot(t_s, elev, color=ACCENT_EMERALD, linewidth=2.2, label="Elevation (°)")
    ax1.fill_between(t_s, pass_win.elev_mask_deg, elev, where=(elev >= pass_win.elev_mask_deg), color=ACCENT_EMERALD, alpha=0.12)
    ax1.axhline(pass_win.elev_mask_deg, color=ACCENT_AMBER, linestyle=":", linewidth=1.2)
    ax1.set_xlabel("Time Since AOS (s)", color=TEXT_MUTED, fontsize=9)
    ax1.set_ylabel("Elevation (°)", color=ACCENT_EMERALD, fontsize=9)
    ax1.tick_params(axis="x", colors=TEXT_MUTED)
    ax1.tick_params(axis="y", colors=ACCENT_EMERALD)
    ax1.grid(color=GRID_COLOR, linestyle="--", linewidth=0.6)
    for sp in ax1.spines.values():
        sp.set_color(GRID_COLOR)

    ax2 = ax1.twinx()
    l2 = ax2.plot(t_s, dop_khz, color=ACCENT_CYAN, linewidth=2.2, linestyle="-", label="Doppler (kHz)")
    ax2.axhline(0.0, color=TEXT_MUTED, linestyle="--", linewidth=0.8, alpha=0.5)
    ax2.set_ylabel(f"Doppler Shift @ {pass_win.carrier_mhz:.1f} MHz (kHz)", color=ACCENT_CYAN, fontsize=9)
    ax2.tick_params(axis="y", colors=ACCENT_CYAN)
    for sp in ax2.spines.values():
        sp.set_color(GRID_COLOR)

    cur_idx = max(0, min(active_idx, len(pass_win.samples) - 1))
    ax1.axvline(t_s[cur_idx], color="#FFFFFF", linestyle="-.", linewidth=1.1, alpha=0.7)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right", frameon=True, facecolor=PANEL_DARK, edgecolor=GRID_COLOR, fontsize=8, labelcolor=TEXT_MAIN)
    ax1.set_title("Pass Elevation Profile & S-Curve Doppler Shift", color=TEXT_MAIN, fontsize=11, pad=10)
    fig.tight_layout()
    return fig


def make_constellation_plot(iq_i: List[float], iq_q: List[float], pred_mod: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    fig.patch.set_facecolor(PANEL_DARK)
    ax.set_facecolor(BG_DARK)

    theta = np.linspace(0, 2 * math.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), color=GRID_COLOR, linestyle="--", linewidth=1.0, label="Unit Circle")
    color = MOD_COLORS.get(pred_mod, ACCENT_CYAN)
    ax.scatter(iq_i, iq_q, s=22, color=color, alpha=0.78, edgecolors="none", label=f"Rx Burst ({len(iq_i)} syms)")
    ax.axhline(0, color=GRID_COLOR, linewidth=0.8)
    ax.axvline(0, color=GRID_COLOR, linewidth=0.8)
    lim = max(1.6, float(np.max(np.abs(np.concatenate([iq_i, iq_q])))) * 1.1) if iq_i else 1.6
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", "box")
    ax.set_xlabel("In-Phase (I)", color=TEXT_MUTED, fontsize=9)
    ax.set_ylabel("Quadrature (Q)", color=TEXT_MUTED, fontsize=9)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    ax.grid(color=GRID_COLOR, linestyle=":", linewidth=0.6)
    for sp in ax.spines.values():
        sp.set_color(GRID_COLOR)
    ax.set_title(f"Baseband I/Q Constellation — {pred_mod}", color=TEXT_MAIN, fontsize=10.5)
    ax.legend(loc="upper right", frameon=True, facecolor=PANEL_DARK, edgecolor=GRID_COLOR, fontsize=7.5, labelcolor=TEXT_MAIN)
    fig.tight_layout()
    return fig


def make_confidence_plot(confidences: Dict[str, float]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    fig.patch.set_facecolor(PANEL_DARK)
    ax.set_facecolor(BG_DARK)

    classes = list(MODULATION_CLASSES)
    vals = [float(confidences.get(c, 0.0)) * 100.0 for c in classes]
    colors = [MOD_COLORS.get(c, ACCENT_CYAN) for c in classes]
    bars = ax.barh(classes, vals, color=colors, height=0.58)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Softmax Confidence (%)", color=TEXT_MUTED, fontsize=9)
    ax.tick_params(colors=TEXT_MAIN, labelsize=9)
    ax.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.6)
    for sp in ax.spines.values():
        sp.set_color(GRID_COLOR)
    for bar, v in zip(bars, vals):
        ax.text(min(v + 1.5, 100), bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")
    ax.set_title("ONNX 1D-ResNet Modulation Confidence", color=TEXT_MAIN, fontsize=10.5)
    fig.tight_layout()
    return fig


def make_scaling_chart(hist_df: pd.DataFrame, is_standalone: bool) -> plt.Figure:
    fig, ax1 = plt.subplots(figsize=(6.2, 3.6))
    fig.patch.set_facecolor(PANEL_DARK)
    ax1.set_facecolor(BG_DARK)

    x = np.arange(len(hist_df))
    ax1.fill_between(x, 0, hist_df["queue_depth"], color=ACCENT_CYAN, alpha=0.25, label="leo_burst_queue depth")
    ax1.plot(x, hist_df["queue_depth"], color=ACCENT_CYAN, linewidth=2.0)
    ax1.axhline(10, color=ACCENT_AMBER, linestyle=":", linewidth=1.2, label="KEDA Target (listLength=10)")
    ax1.set_ylabel("Redis Queue Depth", color=ACCENT_CYAN, fontsize=9)
    ax1.tick_params(axis="y", colors=ACCENT_CYAN)
    ax1.tick_params(axis="x", colors=TEXT_MUTED, labelsize=7.5)
    step = max(1, len(hist_df) // 6)
    ax1.set_xticks(x[::step])
    ax1.set_xticklabels(hist_df["ts"].iloc[::step], rotation=20)
    ax1.grid(color=GRID_COLOR, linestyle="--", linewidth=0.6)
    for sp in ax1.spines.values():
        sp.set_color(GRID_COLOR)

    ax2 = ax1.twinx()
    ax2.step(x, hist_df["active_workers"], where="post", color=ACCENT_EMERALD, linewidth=2.4, label="Worker Replicas (0->N->0)")
    ax2.set_ylim(-0.2, 5.5)
    ax2.set_yticks([0, 1, 2, 3, 4, 5])
    ax2.set_ylabel("Active Worker Replicas", color=ACCENT_EMERALD, fontsize=9)
    ax2.tick_params(axis="y", colors=ACCENT_EMERALD)
    for sp in ax2.spines.values():
        sp.set_color(GRID_COLOR)

    suffix = " (Simulated KEDA)" if is_standalone else " (Live Redis)"
    ax1.set_title(f"Queue Depth & Event-Driven Autoscaling{suffix}", color=TEXT_MAIN, fontsize=10.5)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, facecolor=PANEL_DARK, edgecolor=GRID_COLOR, fontsize=7.5, labelcolor=TEXT_MAIN)
    fig.tight_layout()
    return fig


def make_latency_chart(hist_df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    fig.patch.set_facecolor(PANEL_DARK)
    ax.set_facecolor(BG_DARK)

    x = np.arange(len(hist_df))
    ax.plot(x, hist_df["p50_ms"], color=ACCENT_EMERALD, linewidth=2.0, label="p50 (ms)")
    ax.plot(x, hist_df["p95_ms"], color=ACCENT_AMBER, linewidth=2.0, label="p95 (ms)")
    ax.plot(x, hist_df["p99_ms"], color=ACCENT_ROSE, linewidth=2.0, label="p99 (ms)")
    ax.set_ylabel("E2E Latency (ms)", color=TEXT_MUTED, fontsize=9)
    ax.tick_params(colors=TEXT_MUTED, labelsize=7.5)
    step = max(1, len(hist_df) // 6)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(hist_df["ts"].iloc[::step], rotation=20)
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.6)
    for sp in ax.spines.values():
        sp.set_color(GRID_COLOR)
    ax.set_title("End-to-End Burst Inference Latency (p50 / p95 / p99)", color=TEXT_MAIN, fontsize=10.5)
    ax.legend(loc="upper left", frameon=True, facecolor=PANEL_DARK, edgecolor=GRID_COLOR, fontsize=7.5, labelcolor=TEXT_MAIN)
    fig.tight_layout()
    return fig


# --- Main App ---
def main() -> None:
    init_state()

    with st.sidebar:
        st.markdown("## 🛰️ Mission Control")
        gateway_url = st.text_input("FastAPI Gateway URL", value=DEFAULT_GATEWAY_URL)
        backend_live, health_info = check_backend_live(gateway_url)

        force_standalone = st.toggle("Force Standalone Mode", value=False)
        live_mode = backend_live and not force_standalone

        if live_mode:
            st.markdown('<div class="mode-badge-live">● LIVE: FastAPI + Redis + ONNX Worker</div>', unsafe_allow_html=True)
        else:
            reason = "Manual override" if force_standalone else "Backend offline — auto fallback"
            st.markdown(f'<div class="mode-badge-standalone">● STANDALONE: In-Process ONNX ({reason})</div>', unsafe_allow_html=True)

        st.divider()
        st.markdown("### Ground Station")
        station_choice = st.selectbox(
            "Preset Station",
            list(GROUND_STATIONS.keys()) + ["Custom Lat/Lon"],
            index=0,
        )
        if station_choice == "Custom Lat/Lon":
            lat_deg = st.number_input("Latitude (°N)", value=28.6139, min_value=-90.0, max_value=90.0, format="%.4f")
            lon_deg = st.number_input("Longitude (°E)", value=77.2090, min_value=-180.0, max_value=180.0, format="%.4f")
            elev_m = st.number_input("Elevation (m)", value=216.0, min_value=0.0, max_value=9000.0)
            station_label = f"Custom ({lat_deg:.2f}, {lon_deg:.2f})"
        else:
            gs = GROUND_STATIONS[station_choice]
            lat_deg, lon_deg, elev_m = gs["lat"], gs["lon"], gs["elev_m"]
            station_label = station_choice
            st.caption(f"Lat: `{lat_deg:.4f}°` | Lon: `{lon_deg:.4f}°` | Alt: `{elev_m:.0f} m`")

        st.markdown("### Target Satellite & Pass")
        satellite_name = st.selectbox("TLE Target", list(TLE_CATALOG.keys()), index=0)
        elev_mask_deg = st.slider("AOS Elevation Mask (°)", min_value=0, max_value=45, value=10, step=1)
        sim_burst_count = st.slider("Bursts per Pass Simulation", min_value=5, max_value=40, value=16, step=1)

        if st.button("🔄 Refresh Telemetry", use_container_width=True):
            st.rerun()

    # Compute orbital pass window via Skyfield
    best_pass, all_passes = get_best_pass_window(
        satellite_name=satellite_name,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        elev_m=elev_m,
        elev_mask_deg=float(elev_mask_deg),
        station_name=station_label,
    )

    # Fetch live state or read standalone session state
    if live_mode:
        status_data, results = fetch_live_telemetry(gateway_url)
        queue_depth = int(status_data.get("queue_depth", 0)) if status_data else 0
        active_workers = int(status_data.get("active_workers", 0)) if status_data else 0
        processed_count = int(status_data.get("processed_count", len(results))) if status_data else len(results)
        cold_start_s = float(status_data.get("worker_cold_start_s", 0.0)) if status_data else 0.0
        p50_ms = float(status_data["e2e_latency_ms"]["p50"]) if status_data else 0.0
        p95_ms = float(status_data["e2e_latency_ms"]["p95"]) if status_data else 0.0
        p99_ms = float(status_data["e2e_latency_ms"]["p99"]) if status_data else 0.0
    else:
        results = st.session_state["results"]
        queue_depth = int(st.session_state["last_queue_depth"])
        active_workers = int(st.session_state["sim_keda_replicas"])
        processed_count = len(results)
        cold_start_s = float(st.session_state["last_cold_start_s"])
        p50_ms, p95_ms, p99_ms = compute_latency_percentiles(results)

    record_infra_sample(queue_depth, active_workers, p50_ms, p95_ms, p99_ms, cold_start_s)

    st.markdown("# LEO Satellite Pass & Burst RF Inference Platform")
    st.caption(
        "Event-driven aerospace telemetry pipeline: **Skyfield** → **CCSDS 133.0-B-2** → "
        "**FastAPI** → **Redis (`leo_burst_queue`)** → **KEDA (`0 → N → 0`)** → **ONNX Runtime 1D-ResNet**"
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "📡 Live Pass & Skyplot Mission Control",
            "🔬 CCSDS Packet & RF Signal Inspector",
            "📊 AI Infrastructure & Autoscaling Telemetry",
        ]
    )

    # =====================================================================
    # TAB 1: Live Pass & Skyplot Mission Control
    # =====================================================================
    with tab1:
        active_idx = int(st.session_state["cursor_idx"]) % max(1, len(best_pass.samples))
        cur_sample = best_pass.samples[active_idx]

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("AOS (UTC)", best_pass.aos_utc[11:19])
        m2.metric("TCA (UTC)", best_pass.tca_utc[11:19])
        m3.metric("Max Elevation", f"{best_pass.max_elevation_deg:.1f}°")
        m4.metric("Current Az / El", f"{cur_sample.azimuth_deg:.0f}° / {cur_sample.elevation_deg:.1f}°")
        m5.metric("Doppler Shift", f"{cur_sample.doppler_hz / 1000.0:+.2f} kHz")
        m6.metric("Active ACM Mod", cur_sample.acm_modulation)

        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 2, 1])
        with ctrl_col1:
            launch_clicked = st.button("🚀 Launch Pass Simulation", type="primary", use_container_width=True)
        with ctrl_col2:
            inject_clicked = st.button("⚡ Inject Burst", use_container_width=True)
        with ctrl_col3:
            clear_clicked = st.button("🧹 Clear", use_container_width=True)

        with st.expander("Optional Manual Burst Injection Overrides", expanded=False):
            oc1, oc2, oc3 = st.columns(3)
            use_override = oc1.checkbox("Enable Manual Overrides", value=False)
            ov_mod = oc1.selectbox("Modulation Override", MODULATION_CLASSES, index=1, disabled=not use_override)
            ov_snr = oc2.slider("SNR (dB)", min_value=-6.0, max_value=20.0, value=12.0, step=0.5, disabled=not use_override)
            ov_cfo = oc3.slider("Residual CFO (Hz)", min_value=-2500.0, max_value=2500.0, value=350.0, step=50.0, disabled=not use_override)

        if clear_clicked:
            if live_mode:
                try:
                    with httpx.Client(timeout=3.0) as client:
                        client.delete(f"{gateway_url.rstrip('/')}/api/clear")
                except Exception as exc:
                    st.warning(f"Failed clearing live queue: {exc}")
            st.session_state["results"] = []
            st.session_state["infra_history"] = []
            st.session_state["cursor_idx"] = 0
            st.session_state["last_queue_depth"] = 0
            st.session_state["sim_keda_replicas"] = 0
            st.rerun()

        if inject_clicked:
            res = submit_single_burst(
                live_mode=live_mode,
                gateway_url=gateway_url,
                sample=cur_sample,
                satellite_name=satellite_name,
                mod_override=ov_mod if use_override else None,
                snr_override=ov_snr if use_override else None,
                cfo_override=ov_cfo if use_override else None,
                seq_flags=3,
            )
            st.session_state["cursor_idx"] = (active_idx + 1) % len(best_pass.samples)
            if not live_mode and res is not None:
                st.session_state["last_queue_depth"] = 1
                st.session_state["sim_keda_replicas"] = 1
                p50, p95, p99 = compute_latency_percentiles(st.session_state["results"])
                record_infra_sample(1, 1, p50, p95, p99, st.session_state["last_cold_start_s"])
                # Return to idle after burst drains
                st.session_state["last_queue_depth"] = 0
                st.session_state["sim_keda_replicas"] = 0
                record_infra_sample(0, 0, p50, p95, p99, st.session_state["last_cold_start_s"])
            if res is not None:
                st.success(f"Burst injected at Az={cur_sample.azimuth_deg:.1f}°, El={cur_sample.elevation_deg:.1f}° (seq #{st.session_state['seq_counter'] - 1})")
                st.rerun()

        if launch_clicked:
            idxs = np.linspace(0, len(best_pass.samples) - 1, sim_burst_count, dtype=int)
            prog = st.progress(0, text="Streaming CCSDS 133.0-B-2 bursts from AOS to LOS...")
            rng = np.random.default_rng()
            for step_i, s_idx in enumerate(idxs):
                sf = 1 if step_i == 0 else (2 if step_i == len(idxs) - 1 else 0)
                s = best_pass.samples[int(s_idx)]
                submit_single_burst(
                    live_mode=live_mode,
                    gateway_url=gateway_url,
                    sample=s,
                    satellite_name=satellite_name,
                    seq_flags=sf,
                    rng=rng,
                )
                st.session_state["cursor_idx"] = int(s_idx)

                if not live_mode:
                    # Simulate KEDA Redis Lists scaling curve (0 -> N -> 0) driven by burst wave
                    frac = step_i / max(1, len(idxs) - 1)
                    wave_q = int(round(28 * math.sin(math.pi * frac) + 4))
                    replicas = min(5, max(1, math.ceil(wave_q / 10)))
                    st.session_state["last_queue_depth"] = wave_q
                    st.session_state["sim_keda_replicas"] = replicas
                    p50, p95, p99 = compute_latency_percentiles(st.session_state["results"])
                    record_infra_sample(wave_q, replicas, p50, p95, p99, st.session_state["last_cold_start_s"])

                prog.progress((step_i + 1) / len(idxs), text=f"AOS Burst {step_i + 1}/{len(idxs)} — El={s.elevation_deg:.1f}° | {s.acm_modulation}")
                time.sleep(0.05)

            if not live_mode:
                # LOS cooldown back to zero
                p50, p95, p99 = compute_latency_percentiles(st.session_state["results"])
                st.session_state["last_queue_depth"] = 0
                st.session_state["sim_keda_replicas"] = 0
                record_infra_sample(0, 0, p50, p95, p99, st.session_state["last_cold_start_s"])
            prog.empty()
            st.success(f"LOS reached! Streamed {len(idxs)} CCSDS bursts ({satellite_name} over {station_label}).")
            st.rerun()

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            fig_sky = make_skyplot(best_pass, int(st.session_state["cursor_idx"]))
            st.pyplot(fig_sky, use_container_width=True)
            plt.close(fig_sky)
        with chart_col2:
            fig_dop = make_doppler_elev_chart(best_pass, int(st.session_state["cursor_idx"]))
            st.pyplot(fig_dop, use_container_width=True)
            plt.close(fig_dop)

        st.markdown("#### Upcoming Pass Windows (48h Horizon)")
        st.dataframe(
            pd.DataFrame([w.to_summary_dict() for w in all_passes]),
            use_container_width=True,
            hide_index=True,
        )

    # =====================================================================
    # TAB 2: CCSDS Packet & RF Signal Inspector
    # =====================================================================
    with tab2:
        if not results:
            st.info("No bursts processed yet. Go to **Tab 1** and click **Launch Pass Simulation** or **Inject Burst** to inspect CCSDS frames and RF constellations.")
        else:
            options = [
                f"Seq #{r['primary_header']['seq_count']:03d} | {r['primary_header']['apid_hex']} "
                f"({r['primary_header']['satellite']}) | Pred: {r['predicted_modulation']} ({r['confidence']*100:.1f}%) "
                f"| SNR: {r['estimated_snr_db']:+.1f} dB"
                for r in results[:50]
            ]
            selected_label = st.selectbox("Select Captured Burst", options, index=0)
            sel = results[options.index(selected_label)]
            pri = sel["primary_header"]
            sec = sel.get("secondary_header", {})

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Predicted Mod", sel["predicted_modulation"], delta=f"Nominal: {sec.get('nominal_modulation', 'N/A')}")
            k2.metric("Confidence", f"{sel['confidence'] * 100:.1f}%")
            k3.metric("Estimated SNR", f"{sel['estimated_snr_db']:+.2f} dB")
            k4.metric("Estimated CFO", f"{sel['estimated_cfo_hz']:+.1f} Hz")
            k5.metric("ONNX + DSP Time", f"{sel['inference_latency_ms']:.2f} ms")

            left, right = st.columns([1.08, 1.0])
            with left:
                st.markdown("#### CCSDS 133.0-B-2 Primary Header (6 Bytes)")
                pri_rows = [
                    {"Field": "Packet Version Number", "Bits": "3 (0–2)", "Value": pri["version_label"]},
                    {"Field": "Packet Type", "Bits": "1 (3)", "Value": pri["pkt_type_label"]},
                    {"Field": "Secondary Header Flag", "Bits": "1 (4)", "Value": f"{pri['sec_hdr_flag']} (Present)" if pri["sec_hdr_flag"] else "0 (Absent)"},
                    {"Field": "APID", "Bits": "11 (5–15)", "Value": f"{pri['apid_hex']} ({pri['satellite']})"},
                    {"Field": "Sequence Flags", "Bits": "2 (16–17)", "Value": pri["seq_flags_label"]},
                    {"Field": "Sequence Count", "Bits": "14 (18–31)", "Value": str(pri["seq_count"])},
                    {"Field": "Packet Data Length (N-1)", "Bits": "16 (32–47)", "Value": f"{pri['pkt_data_len']} ({pri['data_field_bytes']} B data / {pri['total_bytes']} B total)"},
                ]
                st.dataframe(pd.DataFrame(pri_rows), use_container_width=True, hide_index=True)

                if sec:
                    st.markdown("#### Secondary Header (Orbital Metadata, 28 Bytes)")
                    sec_df = pd.DataFrame(
                        [
                            {"Field": "Elevation", "Value": f"{sec['elevation_deg']:.2f}°"},
                            {"Field": "Azimuth", "Value": f"{sec['azimuth_deg']:.2f}°"},
                            {"Field": "Ephemeris Doppler", "Value": f"{sec['doppler_hz']:+.1f} Hz"},
                            {"Field": "Slant Range", "Value": f"{sec['slant_range_km']:.1f} km"},
                            {"Field": "I/Q Samples", "Value": str(sec["num_iq_samples"])},
                            {"Field": "Scheduled ACM Mod", "Value": sec["nominal_modulation"]},
                        ]
                    )
                    st.dataframe(sec_df, use_container_width=True, hide_index=True)

                st.markdown("#### Raw Binary / Hex Frame Dump")
                st.markdown(f'<div class="hex-box">{sel.get("hex_dump", "")}</div>', unsafe_allow_html=True)

            with right:
                fig_iq = make_constellation_plot(sel.get("iq_i", []), sel.get("iq_q", []), sel["predicted_modulation"])
                st.pyplot(fig_iq, use_container_width=True)
                plt.close(fig_iq)

                fig_conf = make_confidence_plot(sel.get("confidences", {}))
                st.pyplot(fig_conf, use_container_width=True)
                plt.close(fig_conf)

    # =====================================================================
    # TAB 3: AI Infrastructure & Autoscaling Telemetry
    # =====================================================================
    with tab3:
        g1, g2, g3, g4, g5 = st.columns(5)
        g1.metric("Queue Depth (leo_burst_queue)", str(queue_depth))
        g2.metric("Active Worker Replicas", f"{active_workers} / 5")
        g3.metric("Worker Cold-Start", f"{cold_start_s:.3f} s")
        g4.metric("p50 / p95 E2E Latency", f"{p50_ms:.1f} / {p95_ms:.1f} ms")
        g5.metric("p99 E2E / Processed", f"{p99_ms:.1f} ms | {processed_count}")

        if not live_mode:
            st.caption("ℹ️ Standalone mode uses real in-process ONNX Runtime latencies and simulates the KEDA Redis Lists Scaler (`min=0, max=5, listLength=10, cooldown=30s`). Connect Docker Compose or k3d for live multi-pod telemetry.")

        hist_df = pd.DataFrame(st.session_state["infra_history"])
        if not hist_df.empty:
            ic1, ic2 = st.columns(2)
            with ic1:
                fig_scale = make_scaling_chart(hist_df, is_standalone=not live_mode)
                st.pyplot(fig_scale, use_container_width=True)
                plt.close(fig_scale)
            with ic2:
                fig_lat = make_latency_chart(hist_df)
                st.pyplot(fig_lat, use_container_width=True)
                plt.close(fig_lat)

        st.markdown("#### Recent Inference Telemetry Log")
        if results:
            rows = []
            for r in results[:40]:
                pri = r["primary_header"]
                sec = r.get("secondary_header", {})
                rows.append(
                    {
                        "Seq": pri["seq_count"],
                        "APID": pri["apid_hex"],
                        "Satellite": pri["satellite"],
                        "Elev (°)": sec.get("elevation_deg", 0.0),
                        "Nominal Mod": sec.get("nominal_modulation", "-"),
                        "Predicted Mod": r["predicted_modulation"],
                        "Conf (%)": round(r["confidence"] * 100.0, 1),
                        "Est SNR (dB)": r["estimated_snr_db"],
                        "Est CFO (Hz)": r["estimated_cfo_hz"],
                        "ONNX (ms)": r["ort_latency_ms"],
                        "E2E (ms)": r["e2e_latency_ms"],
                        "Worker": r["worker_id"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("Launch a pass simulation or inject bursts to populate live latency and worker telemetry.")


if __name__ == "__main__":
    main()
