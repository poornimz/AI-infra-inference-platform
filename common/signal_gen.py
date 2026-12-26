"""Synthetic RF burst generation (ACM constellations) and DSP SNR/CFO estimators."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from common.ccsds import MODULATION_CLASSES

DEFAULT_SAMPLE_COUNT = 256
DEFAULT_SAMPLE_RATE_HZ = 200_000.0  # 200 ksps symbol-spaced burst baseband


def _build_constellation(mod_name: str) -> np.ndarray:
    """Return unit-average-power complex constellation alphabet for a modulation scheme."""
    if mod_name == "BPSK":
        pts = np.array([-1.0 + 0j, 1.0 + 0j], dtype=np.complex64)
    elif mod_name == "QPSK":
        angles = np.deg2rad([45, 135, 225, 315])
        pts = np.exp(1j * angles).astype(np.complex64)
    elif mod_name == "8PSK":
        angles = np.linspace(0, 2 * math.pi, 8, endpoint=False)
        pts = np.exp(1j * angles).astype(np.complex64)
    elif mod_name == "16-APSK":
        # DVB-S2X-inspired 4+12 ring APSK with ring ratio gamma = 2.75
        gamma = 2.75
        inner_r = 1.0
        outer_r = gamma
        inner = inner_r * np.exp(1j * (np.pi / 4 + np.linspace(0, 2 * np.pi, 4, endpoint=False)))
        outer = outer_r * np.exp(1j * (np.pi / 12 + np.linspace(0, 2 * np.pi, 12, endpoint=False)))
        pts = np.concatenate([inner, outer]).astype(np.complex64)
    else:
        raise ValueError(f"Unsupported modulation scheme: {mod_name}")

    power = float(np.mean(np.abs(pts) ** 2))
    return (pts / math.sqrt(power)).astype(np.complex64)


CONSTELLATIONS: Dict[str, np.ndarray] = {name: _build_constellation(name) for name in MODULATION_CLASSES}


def select_acm_modulation(elevation_deg: float) -> str:
    """Adaptive Coding & Modulation (ACM) selection driven by link elevation angle."""
    if elevation_deg < 10.0:
        return "BPSK"
    if elevation_deg < 30.0:
        return "QPSK"
    if elevation_deg < 55.0:
        return "8PSK"
    return "16-APSK"


def nominal_snr_from_elevation(elevation_deg: float, rng: Optional[np.random.Generator] = None) -> float:
    """Physics-inspired link budget SNR curve rising smoothly with elevation angle."""
    elev_clamped = max(0.0, min(90.0, float(elevation_deg)))
    # ~1 dB near horizon, rising toward ~18 dB near zenith due to reduced slant range & atmospheric loss
    base_snr = -2.0 + 20.0 * math.sin(math.radians(elev_clamped)) ** 0.72
    jitter = float(rng.normal(0.0, 0.8)) if rng is not None else 0.0
    return float(np.clip(base_snr + jitter, -6.0, 20.0))


def generate_iq_burst(
    modulation: str,
    snr_db: float,
    cfo_hz: float = 0.0,
    num_samples: int = DEFAULT_SAMPLE_COUNT,
    sample_rate_hz: float = DEFAULT_SAMPLE_RATE_HZ,
    phase_offset_rad: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Generate a complex I/Q RF burst with AWGN, carrier frequency offset, and phase rotation.

    Returns (iq_samples[complex64], ground_truth_metadata).
    """
    gen = rng if rng is not None else np.random.default_rng()
    alphabet = CONSTELLATIONS[modulation]
    sym_idx = gen.integers(0, len(alphabet), size=num_samples)
    clean = alphabet[sym_idx].astype(np.complex64)

    phi0 = float(phase_offset_rad) if phase_offset_rad is not None else float(gen.uniform(-math.pi, math.pi))
    t = np.arange(num_samples, dtype=np.float64) / float(sample_rate_hz)
    carrier = np.exp(1j * (2.0 * math.pi * float(cfo_hz) * t + phi0)).astype(np.complex64)
    impaired = clean * carrier

    snr_lin = 10.0 ** (float(snr_db) / 10.0)
    noise_var = 1.0 / snr_lin
    sigma = math.sqrt(noise_var / 2.0)
    noise = (gen.normal(0.0, sigma, num_samples) + 1j * gen.normal(0.0, sigma, num_samples)).astype(np.complex64)

    rx = impaired + noise
    # Normalize unit average power per frame (AGC front-end)
    rms = float(np.sqrt(np.mean(np.abs(rx) ** 2))) + 1e-8
    rx = (rx / rms).astype(np.complex64)

    meta = {
        "true_snr_db": float(snr_db),
        "true_cfo_hz": float(cfo_hz),
        "phase_offset_rad": phi0,
        "sample_rate_hz": float(sample_rate_hz),
    }
    return rx, meta


def iq_to_model_tensor(iq_samples: np.ndarray, target_len: int = DEFAULT_SAMPLE_COUNT) -> np.ndarray:
    """Convert complex I/Q vector into normalized float32 tensor of shape (1, 2, target_len)."""
    iq = np.asarray(iq_samples, dtype=np.complex64).reshape(-1)
    if iq.size < target_len:
        pad = np.zeros(target_len - iq.size, dtype=np.complex64)
        iq = np.concatenate([iq, pad])
    elif iq.size > target_len:
        iq = iq[:target_len]

    rms = float(np.sqrt(np.mean(np.abs(iq) ** 2))) + 1e-8
    iq = iq / rms
    tensor = np.stack([iq.real, iq.imag], axis=0).astype(np.float32)
    return tensor[np.newaxis, :, :]


def estimate_snr_db(iq_samples: np.ndarray, modulation_hint: str = "QPSK") -> float:
    """Estimate SNR (dB) using M2M4 moment estimator for PSK and EM-radial distance for 16-APSK."""
    iq = np.asarray(iq_samples, dtype=np.complex128).reshape(-1)
    if iq.size < 8:
        return 0.0

    # Normalize total power to 1
    p_total = float(np.mean(np.abs(iq) ** 2))
    if p_total <= 1e-12:
        return -6.0
    x = iq / math.sqrt(p_total)

    if modulation_hint == "16-APSK":
        # Two-ring radial decision-directed noise variance estimate (DVB-S2X 4+12 ring radii)
        alphabet = CONSTELLATIONS["16-APSK"]
        radii = np.sort(np.unique(np.round(np.abs(alphabet), 3)))
        r_inner, r_outer = float(radii[0]), float(radii[-1])
        # Compute SNR on raw unit-average-power constellation by comparing expected vs measured E[|x|^4]
        r2 = np.abs(x) ** 2
        m2 = float(np.mean(r2))
        m4 = float(np.mean(r2 ** 2))
        # Exact kurtosis of unit-power 16-APSK signal (gamma=2.75, 4+12)
        k_s = float(np.mean(np.abs(alphabet) ** 4))
        # For z = s + w with unit total power: E[|z|^4] = k_s * S^2 + 4 * S * N + 2 * N^2, S + N = 1
        # => (k_s - 2) * S^2 - 4 * S + (2 - m4) = 0? Actually expanding (S+N)^2=1:
        #    k_s*S^2 + 4*S*(1-S) + 2*(1-S)^2 = (k_s - 2)*S^2 + 2
        # Clean closed-form M2M4 generalization for non-constant-modulus constellations!
        denom = k_s - 2.0
        if denom < 0.0:
            s_sq = max(0.0, min(1.0, (2.0 * m2 * m2 - m4) / (-denom)))
            sig_var = math.sqrt(s_sq)
            noise_var = max(1.0 - sig_var, 1e-4)
            snr_db = 10.0 * math.log10(max(sig_var, 1e-4) / noise_var)
            if snr_db > 10.0:
                mag = np.abs(x)
                thresh = 0.5 * (r_inner + r_outer)
                expected_r = np.where(mag < thresh, r_inner, r_outer)
                noise_var_rad = max(2.0 * float(np.mean((mag - expected_r) ** 2)), 1e-4)
                sig_var_rad = max(1.0 - noise_var_rad, 1e-4)
                snr_rad = 10.0 * math.log10(sig_var_rad / noise_var_rad)
                snr_db = 0.5 * (snr_db + snr_rad)
            return float(np.clip(snr_db, -6.0, 24.0))
        mag = np.abs(x)
        thresh = 0.5 * (r_inner + r_outer)
        expected_r = np.where(mag < thresh, r_inner, r_outer)
        radial_mse = float(np.mean((mag - expected_r) ** 2))
        noise_var = max(2.0 * radial_mse, 1e-4)
        sig_var = max(1.0 - noise_var, 1e-4)
        return float(np.clip(10.0 * math.log10(sig_var / noise_var), -6.0, 24.0))

    # M2M4 blind estimator for constant-modulus PSK signals (exact kurtosis k_s = 1)
    r2 = np.abs(x) ** 2
    m2 = float(np.mean(r2))
    m4 = float(np.mean(r2 ** 2))
    disc = max(0.0, 2.0 * m2 * m2 - m4)
    signal_power = math.sqrt(disc)
    noise_power = max(m2 - signal_power, 1e-4)

    if signal_power <= 1e-4:
        return -6.0

    # Fallback refinement at high SNR where finite-sample kurtosis is noisy
    snr_m2m4 = 10.0 * math.log10(signal_power / noise_power)
    if snr_m2m4 > 14.0:
        mag = np.abs(x)
        radial_mse = float(np.mean((mag - 1.0) ** 2))
        noise_var = max(2.0 * radial_mse, 1e-4)
        sig_var = max(1.0 - noise_var, 1e-4)
        snr_rad = 10.0 * math.log10(sig_var / noise_var)
        return float(np.clip(0.5 * (snr_m2m4 + snr_rad), -6.0, 24.0))

    return float(np.clip(snr_m2m4, -6.0, 24.0))


def estimate_cfo_hz(
    iq_samples: np.ndarray,
    modulation_hint: str = "QPSK",
    sample_rate_hz: float = DEFAULT_SAMPLE_RATE_HZ,
    max_search_hz: float = 2_500.0,
) -> float:
    """Blind M-th power spectral peak CFO estimator with parabolic sub-bin interpolation.

    For residual carrier offsets after coarse Doppler compensation (|CFO| < sample_rate / (2*M)).
    """
    iq = np.asarray(iq_samples, dtype=np.complex128).reshape(-1)
    n = iq.size
    if n < 16:
        return 0.0

    # Normalize amplitude so high-order exponentiation doesn't blow up on noise spikes
    rms = float(np.sqrt(np.mean(np.abs(iq) ** 2))) + 1e-12
    x = iq / rms

    order_map = {"BPSK": 2, "QPSK": 4, "8PSK": 8, "16-APSK": 4}
    m = order_map.get(modulation_hint, 4)

    # For 16-APSK, isolate outer ring (12-PSK) or inner ring (4-PSK) when enough samples exist
    if modulation_hint == "16-APSK":
        mag = np.abs(x)
        inner_mask = mag < 0.85
        # Use weighted phase-preserving raised signal to suppress inner-ring interference
        x_proc = np.where(inner_mask, x, 0.0)
        if int(np.sum(inner_mask)) < 24:
            x_proc = x
        sig_m = x_proc ** 4
    else:
        sig_m = x ** m

    nfft = 4096
    spec = np.abs(np.fft.fftshift(np.fft.fft(sig_m, n=nfft)))
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / float(sample_rate_hz)))

    # Limit search window to physically plausible residual CFO range
    limit_hz = min(float(max_search_hz) * m, 0.48 * float(sample_rate_hz))
    mask = np.abs(freqs) <= limit_hz
    if not np.any(mask):
        return 0.0

    masked_spec = np.where(mask, spec, -1.0)
    idx = int(np.argmax(masked_spec))

    # Parabolic sub-bin interpolation around peak
    delta = 0.0
    if 0 < idx < nfft - 1:
        y0, y1, y2 = float(spec[idx - 1]), float(spec[idx]), float(spec[idx + 1])
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom

    bin_hz = float(sample_rate_hz) / nfft
    peak_freq = freqs[idx] + delta * bin_hz
    return float(peak_freq / m)
