"""Orbital propagation, AOS/TCA/LOS window discovery, and Doppler computation via Skyfield."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
from skyfield.api import EarthSatellite, load, wgs84

from common.signal_gen import select_acm_modulation

SPEED_OF_LIGHT_KM_S = 299_792.458

# Representative TLE catalog (offline-safe, works with builtin timescale & zero network calls)
TLE_CATALOG: Dict[str, Dict[str, object]] = {
    "NOAA-19": {
        "line1": "1 33591U 09005A   26359.51234567  .00000182  00000-0  12345-3 0  9994",
        "line2": "2 33591  99.1852 342.4512 0014215 112.3412 247.9211 14.12501234912345",
        "carrier_mhz": 137.1,
        "orbit_desc": "Sun-synchronous polar (~850 km)",
    },
    "ISS": {
        "line1": "1 25544U 98067A   26359.50000000  .00016717  00000-0  29876-3 0  9990",
        "line2": "2 25544  51.6416  88.2412 0004921 214.1231 145.9812 15.49815342543210",
        "carrier_mhz": 437.8,
        "orbit_desc": "Low-inclination crewed LEO (~420 km)",
    },
    "Meteor-M2": {
        "line1": "1 40069U 14037A   26359.48500000  .00000095  00000-0  58231-4 0  9997",
        "line2": "2 40069  98.7124 215.1823 0006214  78.4123 281.7891 14.20651234654321",
        "carrier_mhz": 137.9,
        "orbit_desc": "Sun-synchronous polar (~820 km)",
    },
}

GROUND_STATIONS: Dict[str, Dict[str, float]] = {
    "Bengaluru / ISTRAC": {"lat": 12.9716, "lon": 77.5946, "elev_m": 920.0},
    "Svalbard (SvalSat)": {"lat": 78.2298, "lon": 15.4077, "elev_m": 458.0},
}


@dataclass(frozen=True)
class PassSample:
    timestamp_s: float
    iso_utc: str
    elapsed_s: float
    azimuth_deg: float
    elevation_deg: float
    slant_range_km: float
    range_rate_km_s: float
    doppler_hz: float
    acm_modulation: str


@dataclass(frozen=True)
class PassWindow:
    satellite_name: str
    station_name: str
    carrier_mhz: float
    elev_mask_deg: float
    aos_utc: str
    tca_utc: str
    los_utc: str
    duration_s: float
    max_elevation_deg: float
    samples: List[PassSample]

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "satellite": self.satellite_name,
            "station": self.station_name,
            "aos_utc": self.aos_utc,
            "tca_utc": self.tca_utc,
            "los_utc": self.los_utc,
            "duration_s": round(self.duration_s, 1),
            "max_elev_deg": round(self.max_elevation_deg, 2),
            "num_points": len(self.samples),
        }


def _get_ts_and_sat(satellite_name: str):
    ts = load.timescale(builtin=True)
    entry = TLE_CATALOG[satellite_name]
    sat = EarthSatellite(str(entry["line1"]), str(entry["line2"]), satellite_name, ts)
    return ts, sat, float(entry["carrier_mhz"])


def find_upcoming_passes(
    satellite_name: str,
    lat_deg: float,
    lon_deg: float,
    elev_m: float = 0.0,
    elev_mask_deg: float = 10.0,
    horizon_hours: float = 24.0,
    start_utc: Optional[datetime] = None,
    station_name: str = "Ground Station",
    max_passes: int = 5,
    sample_step_s: float = 5.0,
) -> List[PassWindow]:
    """Find upcoming AOS->TCA->LOS passes using Skyfield `find_events` and sample trajectories."""
    ts, sat, carrier_mhz = _get_ts_and_sat(satellite_name)
    observer = wgs84.latlon(lat_deg, lon_deg, elevation_m=elev_m)

    t0_dt = start_utc if start_utc is not None else datetime.now(timezone.utc)
    if t0_dt.tzinfo is None:
        t0_dt = t0_dt.replace(tzinfo=timezone.utc)
    t1_dt = t0_dt + timedelta(hours=horizon_hours)

    t0 = ts.from_datetime(t0_dt)
    t1 = ts.from_datetime(t1_dt)

    times, events = sat.find_events(observer, t0, t1, altitude_degrees=float(elev_mask_deg))
    # events: 0 = AOS (rise), 1 = culminate (TCA), 2 = LOS (set)
    windows: List[PassWindow] = []
    aos_t = None
    tca_t = None

    for ti, ev in zip(times, events):
        if ev == 0:
            aos_t = ti
            tca_t = None
        elif ev == 1 and aos_t is not None:
            tca_t = ti
        elif ev == 2 and aos_t is not None:
            los_t = ti
            if tca_t is None:
                tca_t = ts.tt_jd(0.5 * (aos_t.tt + los_t.tt))
            window = _sample_pass_window(
                sat=sat,
                ts=ts,
                observer=observer,
                satellite_name=satellite_name,
                station_name=station_name,
                carrier_mhz=carrier_mhz,
                elev_mask_deg=elev_mask_deg,
                aos_dt=aos_t.utc_datetime(),
                los_dt=los_t.utc_datetime(),
                sample_step_s=sample_step_s,
            )
            if window is not None and window.samples:
                windows.append(window)
            aos_t = None
            tca_t = None
            if len(windows) >= max_passes:
                break

    return windows


def _sample_pass_window(
    sat: EarthSatellite,
    ts,
    observer,
    satellite_name: str,
    station_name: str,
    carrier_mhz: float,
    elev_mask_deg: float,
    aos_dt: datetime,
    los_dt: datetime,
    sample_step_s: float = 5.0,
) -> Optional[PassWindow]:
    duration_s = max(1.0, (los_dt - aos_dt).total_seconds())
    n_steps = max(25, min(180, int(round(duration_s / sample_step_s)) + 1))
    offsets = np.linspace(0.0, duration_s, n_steps)

    dt_list = [aos_dt + timedelta(seconds=float(s)) for s in offsets]
    t_arr = ts.from_datetimes(dt_list)

    diff = sat - observer
    topo = diff.at(t_arr)
    alt, az, distance = topo.altaz()
    _, _, _, _, _, range_rate = topo.frame_latlon_and_rates(observer)

    elevs = np.asarray(alt.degrees, dtype=np.float64)
    azs = np.asarray(az.degrees, dtype=np.float64)
    rng_km = np.asarray(distance.km, dtype=np.float64)
    rr_km_s = np.asarray(range_rate.km_per_s, dtype=np.float64)

    # Doppler shift: f_d = - (range_rate / c) * f_carrier
    carrier_hz = carrier_mhz * 1e6
    dopplers = -(rr_km_s / SPEED_OF_LIGHT_KM_S) * carrier_hz

    samples: List[PassSample] = []
    for i in range(n_steps):
        el = float(elevs[i])
        samples.append(
            PassSample(
                timestamp_s=dt_list[i].timestamp(),
                iso_utc=dt_list[i].strftime("%Y-%m-%d %H:%M:%S UTC"),
                elapsed_s=float(offsets[i]),
                azimuth_deg=float(azs[i]),
                elevation_deg=el,
                slant_range_km=float(rng_km[i]),
                range_rate_km_s=float(rr_km_s[i]),
                doppler_hz=float(dopplers[i]),
                acm_modulation=select_acm_modulation(el),
            )
        )

    tca_idx = int(np.argmax(elevs))
    return PassWindow(
        satellite_name=satellite_name,
        station_name=station_name,
        carrier_mhz=carrier_mhz,
        elev_mask_deg=elev_mask_deg,
        aos_utc=dt_list[0].strftime("%Y-%m-%d %H:%M:%S UTC"),
        tca_utc=dt_list[tca_idx].strftime("%Y-%m-%d %H:%M:%S UTC"),
        los_utc=dt_list[-1].strftime("%Y-%m-%d %H:%M:%S UTC"),
        duration_s=duration_s,
        max_elevation_deg=float(elevs[tca_idx]),
        samples=samples,
    )


def get_best_pass_window(
    satellite_name: str,
    lat_deg: float,
    lon_deg: float,
    elev_m: float = 0.0,
    elev_mask_deg: float = 10.0,
    station_name: str = "Ground Station",
    sample_step_s: float = 5.0,
) -> Tuple[PassWindow, List[PassWindow]]:
    """Return the highest-elevation upcoming pass (and full list), searching up to 48h.

    If an extreme mask prevents any geometric pass in 48h, returns a synthetic overhead
    demonstration pass so interactive UI controls remain responsive.
    """
    windows = find_upcoming_passes(
        satellite_name=satellite_name,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        elev_m=elev_m,
        elev_mask_deg=elev_mask_deg,
        horizon_hours=48.0,
        station_name=station_name,
        max_passes=8,
        sample_step_s=sample_step_s,
    )
    if windows:
        best = max(windows, key=lambda w: w.max_elevation_deg)
        return best, windows

    # Fallback: synthetic zenith pass curve for extreme masks / polar geometry edge cases
    carrier_mhz = float(TLE_CATALOG[satellite_name]["carrier_mhz"])
    now = datetime.now(timezone.utc)
    duration_s = 480.0
    n_steps = 97
    offsets = np.linspace(0.0, duration_s, n_steps)
    peak_elev = max(elev_mask_deg + 15.0, 68.0)
    peak_elev = min(peak_elev, 88.0)

    samples: List[PassSample] = []
    for s in offsets:
        u = (s / duration_s) * math.pi
        el = float(elev_mask_deg + (peak_elev - elev_mask_deg) * math.sin(u))
        az = float((20.0 + 165.0 * (s / duration_s)) % 360.0)
        rng = float(850.0 / max(math.sin(math.radians(max(el, 5.0))), 0.2))
        rr = float(-6.5 * math.cos(u))
        doppler = -(rr / SPEED_OF_LIGHT_KM_S) * carrier_mhz * 1e6
        dt = now + timedelta(seconds=float(s))
        samples.append(
            PassSample(
                timestamp_s=dt.timestamp(),
                iso_utc=dt.strftime("%Y-%m-%d %H:%M:%S UTC"),
                elapsed_s=float(s),
                azimuth_deg=az,
                elevation_deg=el,
                slant_range_km=rng,
                range_rate_km_s=rr,
                doppler_hz=doppler,
                acm_modulation=select_acm_modulation(el),
            )
        )

    tca_idx = n_steps // 2
    fallback = PassWindow(
        satellite_name=satellite_name,
        station_name=station_name,
        carrier_mhz=carrier_mhz,
        elev_mask_deg=elev_mask_deg,
        aos_utc=samples[0].iso_utc,
        tca_utc=samples[tca_idx].iso_utc,
        los_utc=samples[-1].iso_utc,
        duration_s=duration_s,
        max_elevation_deg=samples[tca_idx].elevation_deg,
        samples=samples,
    )
    return fallback, [fallback]
