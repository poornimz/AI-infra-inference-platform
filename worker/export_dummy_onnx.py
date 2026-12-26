"""Train, validate, and export a lightweight 1D-ResNet RF modulation classifier to ONNX.

Generates `worker/rf_classifier.onnx` (FP32) and prints PyTorch vs. ONNX Runtime parity
and single-frame CPU latency diagnostics. Also optionally benchmarks dynamic INT8 export.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Allow direct script execution from repo root or worker/
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.ccsds import MODULATION_CLASSES
from common.signal_gen import DEFAULT_SAMPLE_COUNT, DEFAULT_SAMPLE_RATE_HZ, generate_iq_burst


class ResidualBlock1D(nn.Module):
    """Compact 1D residual block with BatchNorm and GELU/ReLU activations."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


class RFResNet1D(nn.Module):
    """Lightweight physics-informed 1D-ResNet for LEO burst modulation classification.

    Input:  iq [B, 2, N] -> normalized (I, Q) float32 tensor.
    Output: logits [B, 4] for [BPSK, QPSK, 8PSK, 16-APSK].
    """

    def __init__(self, num_classes: int = len(MODULATION_CLASSES), base_channels: int = 32):
        super().__init__()
        # Physics-informed baseband feature stem computes (I, Q, |z|, |z|^2, Re/Im z^2, Re/Im z^4, |E[z^2]| etc.)
        self.stem = nn.Sequential(
            nn.Conv1d(10, base_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(),
        )
        self.res1 = ResidualBlock1D(base_channels, kernel_size=5, dilation=1)
        self.res2 = ResidualBlock1D(base_channels, kernel_size=3, dilation=2)
        # Fuse global temporal CNN embeddings with phase-invariant higher-order cumulant statistics
        self.head = nn.Sequential(
            nn.Linear(base_channels * 2 + 6, 48),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(48, num_classes),
        )

    @staticmethod
    def _complex_pow(re: torch.Tensor, im: torch.Tensor, power: int) -> Tuple[torch.Tensor, torch.Tensor]:
        out_r, out_i = re, im
        for _ in range(power - 1):
            nr = out_r * re - out_i * im
            ni = out_r * im + out_i * re
            out_r, out_i = nr, ni
        return out_r, out_i

    def forward(self, iq: torch.Tensor) -> torch.Tensor:
        i = iq[:, 0:1, :]
        q = iq[:, 1:2, :]
        r2 = i * i + q * q
        r = torch.sqrt(r2 + 1e-6)

        # Also fuse differential-phase channels so the conv stem is CFO-invariant
        di = i[:, :, 1:] * i[:, :, :-1] + q[:, :, 1:] * q[:, :, :-1]
        dq = q[:, :, 1:] * i[:, :, :-1] - i[:, :, 1:] * q[:, :, :-1]
        dr2 = di * di + dq * dq
        dr = torch.sqrt(dr2 + 1e-6)
        r_curr = r[:, :, 1:]
        r2_curr = r2[:, :, 1:]

        d_scale = 1.0 / (dr2 + 0.15)
        z2_r, z2_i = self._complex_pow(di, dq, 2)
        z4_r, z4_i = self._complex_pow(z2_r, z2_i, 2)
        z8_r, z8_i = self._complex_pow(z4_r, z4_i, 2)

        feats = torch.cat(
            [
                di,
                dq,
                r_curr,
                r2_curr,
                z2_r * d_scale,
                z2_i * d_scale,
                z4_r * (d_scale * d_scale),
                z4_i * (d_scale * d_scale),
                z8_r * (d_scale * d_scale * d_scale * d_scale),
                z8_i * (d_scale * d_scale * d_scale * d_scale),
            ],
            dim=1,
        )

        h = self.stem(feats)
        h = self.res1(h)
        h = self.res2(h)
        h_avg = torch.mean(h, dim=2)
        h_std = torch.sqrt(torch.var(h, dim=2, unbiased=False) + 1e-6)

        # Phase-invariant spectral/cumulant descriptors (robust to arbitrary carrier phase & small CFO)
        m2 = torch.mean(r2, dim=2)
        m4 = torch.mean(r2 * r2, dim=2)
        r_var = torch.var(r, dim=2, unbiased=False)

        # Differential product d[n] = z[n] * conj(z[n-1]) converts any constant CFO
        # into a static phase rotation, making PSK order classification CFO-invariant.
        du_r = di / dr
        du_i = dq / dr
        du2_r, du2_i = self._complex_pow(du_r, du_i, 2)
        du4_r, du4_i = self._complex_pow(du2_r, du2_i, 2)
        du8_r, du8_i = self._complex_pow(du4_r, du4_i, 2)

        c2 = torch.sqrt(torch.mean(du2_r, dim=2) ** 2 + torch.mean(du2_i, dim=2) ** 2 + 1e-6)
        c4 = torch.sqrt(torch.mean(du4_r, dim=2) ** 2 + torch.mean(du4_i, dim=2) ** 2 + 1e-6)
        c8 = torch.sqrt(torch.mean(du8_r, dim=2) ** 2 + torch.mean(du8_i, dim=2) ** 2 + 1e-6)

        stats = torch.cat([m2, m4, r_var, c2, c4, c8], dim=1)
        return self.head(torch.cat([h_avg, h_std, stats], dim=1))


def synthesize_dataset(
    samples_per_class: int,
    seed: int = 42,
    snr_min_db: float = -6.0,
    snr_max_db: float = 18.0,
    max_cfo_hz: float = 2500.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate balanced synthetic I/Q bursts covering LEO pass SNR and residual CFO ranges."""
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    for cls_idx, mod_name in enumerate(MODULATION_CLASSES):
        for _ in range(samples_per_class):
            snr_db = float(rng.uniform(snr_min_db, snr_max_db))
            cfo_hz = float(rng.uniform(-max_cfo_hz, max_cfo_hz))
            iq, _ = generate_iq_burst(
                modulation=mod_name,
                snr_db=snr_db,
                cfo_hz=cfo_hz,
                num_samples=DEFAULT_SAMPLE_COUNT,
                sample_rate_hz=DEFAULT_SAMPLE_RATE_HZ,
                rng=rng,
            )
            xs.append(np.stack([iq.real, iq.imag], axis=0).astype(np.float32))
            ys.append(cls_idx)
    x_arr = np.stack(xs, axis=0)
    y_arr = np.asarray(ys, dtype=np.int64)
    perm = rng.permutation(len(y_arr))
    return x_arr[perm], y_arr[perm]


def train_and_export(
    output_path: Path,
    train_per_class: int = 900,
    val_per_class: int = 250,
    epochs: int = 12,
    batch_size: int = 64,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"[export] Synthesizing training dataset ({train_per_class * len(MODULATION_CLASSES)} bursts)...")
    x_train, y_train = synthesize_dataset(train_per_class, seed=seed)
    x_val, y_val = synthesize_dataset(val_per_class, seed=seed + 100)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_x = torch.from_numpy(x_val)
    val_y = torch.from_numpy(y_val)

    model = RFResNet1D(num_classes=len(MODULATION_CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = None
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(by)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            preds = torch.argmax(val_logits, dim=1)
            val_acc = float((preds == val_y).float().mean().item())
        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"[export] Epoch {epoch:02d}/{epochs} | "
            f"train_loss={running_loss / len(x_train):.4f} | val_acc={val_acc * 100:.2f}%"
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    print(f"[export] Training completed in {time.perf_counter() - t_start:.2f}s (best val_acc={best_acc * 100:.2f}%)")

    # Export to ONNX (opset 17, dynamic batch axis)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, 2, DEFAULT_SAMPLE_COUNT, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["iq_input"],
        output_names=["modulation_logits"],
        dynamic_axes={
            "iq_input": {0: "batch_size"},
            "modulation_logits": {0: "batch_size"},
        },
    )

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    size_kb = output_path.stat().st_size / 1024.0
    print(f"[export] Saved & validated ONNX model: {output_path} ({size_kb:.1f} KB)")

    # Verify numerical parity between PyTorch and ONNX Runtime
    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    sample_batch = x_val[:16]
    with torch.no_grad():
        pt_out = model(torch.from_numpy(sample_batch)).numpy()
    ort_out = session.run(None, {"iq_input": sample_batch})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"[export] PyTorch vs. ONNX Runtime max |diff| = {max_diff:.2e}")

    # Quick single-frame latency benchmark (100 warmup-excluded runs)
    single = sample_batch[:1]
    for _ in range(20):
        session.run(None, {"iq_input": single})
    lat_ms = []
    for _ in range(100):
        ts0 = time.perf_counter()
        session.run(None, {"iq_input": single})
        lat_ms.append((time.perf_counter() - ts0) * 1000.0)
    print(
        f"[export] ONNX CPU latency (batch=1): "
        f"p50={np.percentile(lat_ms, 50):.3f} ms | "
        f"p95={np.percentile(lat_ms, 95):.3f} ms | "
        f"p99={np.percentile(lat_ms, 99):.3f} ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export lightweight 1D-ResNet RF classifier to ONNX.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "rf_classifier.onnx",
        help="Destination path for the exported ONNX model.",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--train-per-class", type=int, default=900)
    parser.add_argument("--val-per-class", type=int, default=250)
    args = parser.parse_args()
    train_and_export(
        output_path=args.output,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
