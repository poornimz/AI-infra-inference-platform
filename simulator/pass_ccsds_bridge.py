"""Orbital Pass & CCSDS 133.0-B-2 Telemetry Bridge.

Propagates LEO TLEs with Skyfield, computes Azimuth/Elevation/Slant Range/Doppler Shift,
generates synthetic ACM-modulated complex I/Q bursts (BPSK/QPSK/8PSK/16-APSK), frames
them into binary CCSDS 133.0-B-2 Space Packets, and streams them to the FastAPI gateway
during AOS windows (halting at LOS to trigger KEDA scale-to-zero).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.ccsds import build_ccsds_burst_packet, parse_ccsds_burst_packet
from common.orbital import GROUND_STATIONS, TLE_CATALOG, PassSample, PassWindow, get_best_pass_window
from common.signal_gen import (
    DEFAULT_SAMPLE_COUNT,
    DEFAULT_SAMPLE_RATE_HZ,
    generate_iq_burst,
    nominal_snr_from_elevation,
)


def create_burst_packet_from_sample(
    sample: PassSample,
    satellite_name: str,
    seq_count: int,
    seq_flags: int = 3,
    modulation_override: Optional[str] = None,
    snr_db_override: Optional[float] = None,
    cfo_hz_override: Optional[float] = None,
    num_samples: int = DEFAULT_SAMPLE_COUNT,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, object]:
    """Generate an impaired complex I/Q burst and frame it into a binary CCSDS packet."""
    gen = rng if rng is not None else np.random.default_rng()
    mod = modulation_override or sample.acm_modulation
    snr_db = float(snr_db_override) if snr_db_override is not None else nominal_snr_from_elevation(sample.elevation_deg, gen)
    # Residual CFO after coarse ephemeris Doppler pre-compensation (typically +/- 2.5 kHz)
    if cfo_hz_override is not None:
        residual_cfo_hz = float(cfo_hz_override)
    else:
        residual_cfo_hz = float(np.clip(sample.doppler_hz * 0.08 + gen.normal(0.0, 220.0), -2500.0, 2500.0))

    iq, sig_meta = generate_iq_burst(
        modulation=mod,
        snr_db=snr_db,
        cfo_hz=residual_cfo_hz,
        num_samples=num_samples,
        sample_rate_hz=DEFAULT_SAMPLE_RATE_HZ,
        rng=gen,
    )

    packet_bytes = build_ccsds_burst_packet(
        iq_samples=iq,
        satellite_name=satellite_name,
        seq_count=seq_count,
        timestamp_s=time.time(),
        elevation_deg=sample.elevation_deg,
        azimuth_deg=sample.azimuth_deg,
        doppler_hz=sample.doppler_hz,
        slant_range_km=sample.slant_range_km,
        nominal_modulation=mod,
        seq_flags=seq_flags,
    )
    return {
        "packet_bytes": packet_bytes,
        "modulation": mod,
        "snr_db": snr_db,
        "residual_cfo_hz": residual_cfo_hz,
        "doppler_hz": sample.doppler_hz,
        "elevation_deg": sample.elevation_deg,
        "azimuth_deg": sample.azimuth_deg,
        "slant_range_km": sample.slant_range_km,
        "iq_samples": iq,
        "sig_meta": sig_meta,
    }


def stream_pass_to_gateway(
    satellite_name: str,
    station_name: str,
    elev_mask_deg: float,
    gateway_url: str,
    burst_rate_hz: float = 5.0,
    max_bursts: Optional[int] = None,
    dry_run: bool = False,
    lat_override: Optional[float] = None,
    lon_override: Optional[float] = None,
) -> Dict[str, object]:
    """Propagate the best upcoming pass and stream CCSDS burst frames from AOS to LOS."""
    if lat_override is not None and lon_override is not None:
        lat, lon, elev_m = float(lat_override), float(lon_override), 0.0
    else:
        st = GROUND_STATIONS[station_name]
        lat, lon, elev_m = st["lat"], st["lon"], st["elev_m"]

    pass_window, _ = get_best_pass_window(
        satellite_name=satellite_name,
        lat_deg=lat,
        lon_deg=lon,
        elev_m=elev_m,
        elev_mask_deg=elev_mask_deg,
        station_name=station_name,
    )

    samples: List[PassSample] = pass_window.samples
    if max_bursts is not None and max_bursts > 0:
        if len(samples) > max_bursts:
            indices = np.linspace(0, len(samples) - 1, max_bursts, dtype=int)
            samples = [samples[i] for i in indices]

    print(
        f"[AOS] {satellite_name} over {station_name} | "
        f"AOS={pass_window.aos_utc} | MaxEl={pass_window.max_elevation_deg:.1f} deg | "
        f"Duration={pass_window.duration_s:.0f}s | Streaming {len(samples)} bursts"
    )

    rng = np.random.default_rng(2026)
    interval_s = 1.0 / max(burst_rate_hz, 0.1)
    ingest_endpoint = f"{gateway_url.rstrip('/')}/ingest/burst"

    sent = 0
    errors = 0
    t0 = time.perf_counter()

    client: Optional[httpx.Client] = None
    if not dry_run:
        client = httpx.Client(timeout=10.0)

    try:
        for seq_idx, sample in enumerate(samples):
            # CCSDS Sequence Flags: 01 = first, 00 = continuation, 10 = last (11 if single burst)
            if len(samples) == 1:
                seq_flags = 3
            elif seq_idx == 0:
                seq_flags = 1
            elif seq_idx == len(samples) - 1:
                seq_flags = 2
            else:
                seq_flags = 0

            burst = create_burst_packet_from_sample(
                sample=sample,
                satellite_name=satellite_name,
                seq_count=seq_idx,
                seq_flags=seq_flags,
                rng=rng,
            )
            pkt_bytes = burst["packet_bytes"]

            if dry_run:
                parsed = parse_ccsds_burst_packet(pkt_bytes)
                sent += 1
                if seq_idx == 0 or seq_idx == len(samples) - 1 or (seq_idx + 1) % 10 == 0:
                    print(
                        f"  [DRY-RUN] seq={parsed.primary.seq_count:03d} "
                        f"APID=0x{parsed.primary.apid:03X} "
                        f"El={sample.elevation_deg:5.1f} deg "
                        f"Dop={sample.doppler_hz:+8.1f} Hz "
                        f"Mod={burst['modulation']:7s} "
                        f"SNR={burst['snr_db']:+5.1f} dB "
                        f"Bytes={len(pkt_bytes)}"
                    )
            else:
                assert client is not None
                try:
                    resp = client.post(
                        ingest_endpoint,
                        content=pkt_bytes,
                        headers={"Content-Type": "application/octet-stream"},
                    )
                    if resp.status_code in (200, 202):
                        sent += 1
                    else:
                        errors += 1
                        print(f"  [WARN] seq={seq_idx} gateway HTTP {resp.status_code}: {resp.text}")
                except Exception as exc:
                    errors += 1
                    print(f"  [ERROR] seq={seq_idx} failed posting to {ingest_endpoint}: {exc}")

            if seq_idx < len(samples) - 1 and interval_s > 0:
                time.sleep(interval_s)
    finally:
        if client is not None:
            client.close()

    elapsed_s = time.perf_counter() - t0
    print(f"[LOS] Pass complete. Stream halted to allow scale-to-zero. sent={sent} errors={errors} elapsed={elapsed_s:.2f}s")
    return {
        "satellite": satellite_name,
        "station": station_name,
        "aos_utc": pass_window.aos_utc,
        "tca_utc": pass_window.tca_utc,
        "los_utc": pass_window.los_utc,
        "max_elevation_deg": pass_window.max_elevation_deg,
        "sent": sent,
        "errors": errors,
        "elapsed_s": elapsed_s,
        "dry_run": dry_run,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LEO Satellite Pass & CCSDS 133.0-B-2 Telemetry Bridge")
    parser.add_argument("--satellite", choices=list(TLE_CATALOG.keys()), default="NOAA-19")
    parser.add_argument("--station", choices=list(GROUND_STATIONS.keys()), default="Bengaluru / ISTRAC")
    parser.add_argument("--lat", type=float, default=None, help="Custom ground station latitude (deg)")
    parser.add_argument("--lon", type=float, default=None, help="Custom ground station longitude (deg)")
    parser.add_argument("--elev-mask", type=float, default=10.0, help="AOS elevation mask (deg)")
    parser.add_argument("--gateway-url", type=str, default="http://localhost:8000")
    parser.add_argument("--burst-rate", type=float, default=5.0, help="Bursts per second during AOS")
    parser.add_argument("--max-bursts", type=int, default=40, help="Maximum bursts to emit for this pass")
    parser.add_argument("--dry-run", action="store_true", help="Validate framing locally without HTTP POST")
    args = parser.parse_args()

    stream_pass_to_gateway(
        satellite_name=args.satellite,
        station_name=args.station,
        elev_mask_deg=args.elev_mask,
        gateway_url=args.gateway_url,
        burst_rate_hz=args.burst_rate,
        max_bursts=args.max_bursts,
        dry_run=args.dry_run,
        lat_override=args.lat,
        lon_override=args.lon,
    )


if __name__ == "__main__":
    main()
