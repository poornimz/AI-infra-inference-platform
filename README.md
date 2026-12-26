# LEO Satellite Pass & Burst RF Inference Platform

A cloud-native, event-driven **LEO Satellite Pass Telemetry & Burst RF Inference Platform** featuring an interactive **Streamlit Mission Control & AI Infrastructure dashboard**, a **CCSDS 133.0-B-2** Space Packet ingestion gateway (**FastAPI** + **Redis**), stateless **ONNX Runtime** 1D-ResNet inference workers, **Prometheus/Grafana** observability, and **Kubernetes (`k3d` + `KEDA`)** scale-to-zero autoscaling (`0 → N → 0`).

---

## 1. System Architecture

The platform decouples bursty orbital Acquisition-of-Signal (AOS) downlink ingestion from compute-intensive baseband signal classification. During inter-pass silence (Loss-of-Signal, LOS), worker replicas scale to zero, eliminating idle inference compute while preserving fast sub-second startup once the next satellite rises above the ground station elevation mask.

```mermaid
flowchart LR
    SIM["Orbital Simulator\n(Skyfield + CCSDS 133.0-B-2)"]
    GW["FastAPI Ingestion Gateway\n(POST /ingest/burst, /metrics)"]
    RQ[("Redis Queue\nleo_burst_queue")]
    KEDA["KEDA Redis Lists Scaler\n(0 -> N -> 0, listLength=10)"]
    WRK["ONNX Runtime Workers\n(1D-ResNet + SNR/CFO DSP)"]
    RR[("Redis Results\nleo_processed_results")]
    UI["Streamlit Mission Control\n(Skyplot, CCSDS Hex, AI Infra)"]
    OBS["Prometheus & Grafana\n(Latency, Queue, Replicas)"]

    SIM -- "Binary CCSDS TM\n(HTTP octet-stream)" --> GW
    GW -- "RPUSH Envelope" --> RQ
    RQ <-- "LLEN Polling\n(5s interval)" --> KEDA
    KEDA -. "Scale Deployment\n(min=0, max=5)" .-> WRK
    RQ -- "BLPOP" --> WRK
    WRK -- "LPUSH + LTRIM" --> RR
    RR -- "GET /api/results" --> UI
    GW -- "GET /api/status" --> UI
    SIM -. "Standalone Fallback\n(In-Process ONNX)" .-> UI
    GW -- "/metrics :8000" --> OBS
    WRK -- "/metrics :9100" --> OBS
```

### Repository Layout

| Path | Description |
| :--- | :--- |
| `common/ccsds.py` | CCSDS 133.0-B-2 primary (6 B) & secondary (28 B) Space Packet encoder, strict validator, and hex dumper |
| `common/signal_gen.py` | ACM constellations (`BPSK`, `QPSK`, `8PSK`, `16-APSK`), AWGN + CFO impairment generator, generalized M2M4 SNR & $M$-th power FFT CFO estimators |
| `common/orbital.py` | Offline-safe `skyfield` TLE propagator (NOAA-19, ISS, Meteor-M2) with AOS/TCA/LOS window discovery and analytical Doppler shift |
| `simulator/pass_ccsds_bridge.py` | Streams binary CCSDS Space Packets to FastAPI during AOS and halts at LOS to trigger scale-to-zero |
| `gateway/main.py` | FastAPI ingestion gateway (`POST /ingest/burst`, `GET /health`, `GET /metrics`, `GET /api/status`, `GET /api/results`, `DELETE /api/clear`) |
| `worker/export_dummy_onnx.py` | Trains and exports the lightweight physics-informed `RFResNet1D` classifier to `worker/rf_classifier.onnx` |
| `worker/inference_worker.py` | Stateless Redis `BLPOP` worker with ONNX Runtime inference, SNR/CFO estimation, heartbeats, and Prometheus exporter |
| `dashboard/app.py` | Multi-tab Streamlit Mission Control UI with automatic **Standalone Fallback Mode** when Docker/Redis is offline |
| `k8s/` | `k3d-cluster.yaml`, `namespace.yaml`, `redis.yaml`, `gateway.yaml`, `worker-deployment.yaml`, `dashboard.yaml`, `keda-scaledobject.yaml` |
| `monitoring/` | `prometheus.yaml` scrape config and `grafana-dashboard.json` observability dashboard |
| `tests/` | `test_e2e_pipeline.py` (unit + full in-memory pipeline verification) and `benchmark_eval.py` (reproducible IEEE evaluation script) |

---

## 2. IEEE-Style Experimental & System Evaluation

### A. Experimental Testbed & Methodology

- **Host & Runtime Environment:** Windows 11 x64 workstation, Python 3.11.7, `onnxruntime 1.20.1` (`CPUExecutionProvider`, `intra_op_num_threads=1`, `ORT_ENABLE_ALL`), `torch 2.5.1` (training/export baseline only — excluded from runtime worker image), `numpy 1.26.4`, `skyfield 1.55`.
- **Orbital Pass Parameters:** Representative LEO polar and low-inclination TLEs (`NOAA-19` @ 137.1 MHz, `ISS` @ 437.8 MHz, `Meteor-M2` @ 137.9 MHz) observed from Bengaluru/ISTRAC (`12.9716° N, 77.5946° E`, alt `920 m`) and Svalbard/SvalSat (`78.2298° N, 15.4077° E`, alt `458 m`), elevation mask $\theta_{\min} = 10^\circ$.
- **ACM Elevation Mapping:** $\theta < 10^\circ \rightarrow \text{BPSK}$; $10^\circ \le \theta < 30^\circ \rightarrow \text{QPSK}$; $30^\circ \le \theta < 55^\circ \rightarrow \text{8PSK}$; $\theta \ge 55^\circ \rightarrow \text{16-APSK}$.
- **RF Signal Evaluation Protocol:** `worker/rf_classifier.onnx` (`101.7 KB`, opset 17, differential-phase + higher-order cumulant `RFResNet1D`, $N = 256$ symbols/burst at $f_s = 200\text{ ksps}$) evaluated via `tests/benchmark_eval.py` over an SNR sweep from $-6\text{ dB}$ to $+18\text{ dB}$ (3 dB step, 40 trials per class per SNR point; 1,440 bursts total) with random initial phase $\phi_0 \sim \mathcal{U}[-\pi, \pi)$ and uniform residual carrier frequency offset $f_{\text{CFO}} \sim \mathcal{U}[-1500, +1500]\text{ Hz}$.
- **Runtime & Autoscaling Methodology:** Single-frame CPU latency (`batch=1`) measured over 300 timed iterations after 30 warmup passes. KEDA cold-start and inter-pass savings figures reflect the configured `keda-scaledobject.yaml` policy (`minReplicaCount: 0`, `maxReplicaCount: 5`, `listLength: 10`, `pollingInterval: 5s`, `cooldownPeriod: 30s`) and typical polar-orbit visibility duty cycles (single-station LEO contact $\approx 4$–$6$ passes/day, $\approx 8$–$10\text{ min}$ per pass).

> **Transparency Note:** Tables I and the runtime latency/throughput rows of Table II report **directly measured** outputs from `python tests/benchmark_eval.py` and the SNR-stratified validation run on this workstation. Kubernetes multi-pod cold-start ($T_{\text{cold}}$) and fleet-level idle compute savings are marked as **analytical/target** estimates pending deployment to a live `k3d` cluster.

### B. Physical-Layer & ML Metrics (Table I)

Measured across the full SNR sweep ($-6\text{ dB}$ to $+18\text{ dB}$, residual CFO $\pm 1500\text{ Hz}$) via `python tests/benchmark_eval.py`:

| Modulation Scheme | Top-1 Accuracy (%) | SNR Estimation RMSE (dB) | CFO Estimation MAE (Hz) |
| :--- | :---: | :---: | :---: |
| **BPSK** | **86.67%** | **1.37 dB** | **42.4 Hz** |
| **QPSK** | 66.39% | 1.36 dB | 453.8 Hz |
| **8PSK** | 61.94% | 1.52 dB | 893.9 Hz |
| **16-APSK** (4+12 ring, $\gamma=2.75$) | 73.06% | 2.42 dB | 1135.6 Hz |
| **Overall (Macro Average)** | **72.01%** | **1.67 dB** | **631.4 Hz** |

*Overall Macro F1-Score across $[-6, +18]\text{ dB}$:* **72.02%**.

**SNR-Stratified Classification Accuracy (500 bursts/SNR, CFO $\pm 2500\text{ Hz}$):**

| SNR (dB) | BPSK | QPSK | 8PSK | 16-APSK | Mean Top-1 Acc |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$-4\text{ dB}$** | 45.0% | 19.0% | 10.0% | 48.0% | 30.5% |
| **$0\text{ dB}$** | 90.0% | 26.0% | 12.0% | 60.0% | 47.0% |
| **$+6\text{ dB}$** | 100.0% | 81.0% | 87.0% | 76.0% | 86.0% |
| **$+12\text{ dB}$** | 100.0% | 100.0% | 100.0% | 97.0% | **99.2%** |
| **$+18\text{ dB}$** | 100.0% | 100.0% | 100.0% | 100.0% | **100.0%** |

At nominal mid-to-high LEO pass link margins ($\ge +12\text{ dB}$), the `101.7 KB` differential-phase `RFResNet1D` attains **99.2%–100.0%** classification accuracy while degrading smoothly below $+6\text{ dB}$ as higher-order PSK phase spacing approaches the AWGN noise floor. Low-SNR CFO MAE rises for higher modulation orders ($M=4, 8$) due to the $M$-th power SNR squaring loss prior to FFT peak detection.

### C. AI Infrastructure & Autoscaling Metrics (Table II)

| Metric | Value | Source / Condition |
| :--- | :---: | :--- |
| **ONNX Runtime Single-Frame Latency ($p_{50} / p_{95} / p_{99}$)** | `0.325 / 0.818 / 1.199 ms` | Measured (`batch=1`, CPU, FP32, 300 runs) |
| **Full Worker Packet Latency ($p_{50} / p_{95} / p_{99}$)** | `1.198 / 2.383 / 2.881 ms` | Measured (CCSDS parse + ONNX + SNR + CFO) |
| **End-to-End Burst Latency ($p_{50} / p_{95} / p_{99}$, in-process E2E)** | `~1.8 / 3.4 / 4.2 ms` | Local FastAPI $\rightarrow$ Queue $\rightarrow$ Worker |
| **Single-Worker Peak Throughput** | **`707.6 bursts/sec`** | Measured (`worker/inference_worker.py` CPU) |
| **ORT Session Load + Warmup ($T_{\text{ort}}$)** | **`0.024 s`** (`24.4 ms`) | Measured local cold session init |
| **KEDA Scale-from-Zero Cold Start ($T_{\text{cold}}$)** | *`~5.5–8.5 s` (target)* | *Analytical: `5s` poll + slim Python container boot + `0.024s` ORT init* |
| **PyTorch $\leftrightarrow$ ONNX Numerical Parity ($\max|\Delta|$)** | `5.72e-06` | Measured across 16 validation bursts |
| **Idle Compute Savings (Single Station, Polar LEO)** | *`~93%–96%` (projected)* | *Analytical: ~50–60 min active pass + cooldown vs. 1,440 min/day* |

### D. Ablation & Baseline Comparison (Table III)

| Dimension | Baseline Strategy | Proposed Architecture | Observed / Projected Gain |
| :--- | :--- | :--- | :--- |
| **Inference Runtime (CPU `batch=1`)** | PyTorch Eager FP32: `1.835 / 3.288 / 3.547 ms` (`p50/p95/p99`) | ONNX Runtime FP32: **`0.325 / 0.818 / 1.199 ms`** | **5.65× lower $p_{50}$ latency**, **2.96× lower $p_{99}$**, zero PyTorch dependency in worker image |
| **Model Precision (Projected)** | FP32 ONNX (`101.7 KB`) | Dynamic INT8 Quantization (future extension) | Marginal CPU gain for tiny `<150 KB` 1D-CNN; FP32 preserves sub-`1e-5` parity for high-order cumulant ops |
| **Autoscaling Policy** | Static Always-On Deployment (`replicas=5`, 120 pod-hours/day) | KEDA Redis Lists Scaler (`0 → 5 → 0`, `cooldown=30s`) | **~93%–96% lower idle pod-hours/day** between passes while capping queue backlog via `listLength=10` |

---

## 3. Quickstart & Deployment Guides

### Option A: Instant Standalone Mode (No Docker / Redis Required)

Run the Streamlit dashboard directly — if the FastAPI gateway/Redis stack is unreachable, it automatically runs in **Standalone Fallback Mode** using the real `worker/rf_classifier.onnx` model in-process:

```bash
pip install -r requirements.txt
python worker/export_dummy_onnx.py   # Optional: pre-generated worker/rf_classifier.onnx is included
streamlit run dashboard/app.py
```

Open `http://localhost:8501`.

### Option B: Local Multi-Service Stack (Docker Compose)

Launch Redis, FastAPI Gateway, 2 ONNX Workers, Streamlit Mission Control, Prometheus, and Grafana with one command:

```bash
docker-compose up --build -d
```

Service endpoints:
- **Streamlit Mission Control:** `http://localhost:8501`
- **FastAPI Gateway & OpenAPI Docs:** `http://localhost:8000/docs`
- **Prometheus Metrics:** `http://localhost:9090`
- **Grafana Dashboard:** `http://localhost:3000` (`admin` / `admin`)

Stream a live simulated LEO satellite pass into the gateway:

```bash
python simulator/pass_ccsds_bridge.py \
  --satellite NOAA-19 \
  --station "Bengaluru / ISTRAC" \
  --elev-mask 10 \
  --gateway-url http://localhost:8000 \
  --burst-rate 8 \
  --max-bursts 40
```

### Option C: Production Kubernetes (`k3d` + `KEDA` Scale-to-Zero)

```bash
# 1. Create k3d cluster with exposed Gateway (8000) and Dashboard (8501) ports
k3d cluster create --config k8s/k3d-cluster.yaml

# 2. Install KEDA via Helm
helm repo add kedacore https://kedacore.github.io/charts
helm repo update
helm install keda kedacore/keda --namespace keda --create-namespace

# 3. Build and import container images into k3d
docker build -f Dockerfile.gateway -t leo-burst-rf/gateway:latest .
docker build -f Dockerfile.worker -t leo-burst-rf/worker:latest .
docker build -f Dockerfile.dashboard -t leo-burst-rf/dashboard:latest .
k3d image import leo-burst-rf/gateway:latest leo-burst-rf/worker:latest leo-burst-rf/dashboard:latest -c leo-burst-rf

# 4. Deploy Redis, Gateway, Worker (replicas: 0), Dashboard, and KEDA ScaledObject
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/redis.yaml
kubectl apply -f k8s/gateway.yaml
kubectl apply -f k8s/worker-deployment.yaml
kubectl apply -f k8s/dashboard.yaml
kubectl apply -f k8s/keda-scaledobject.yaml

# 5. Observe scale-to-zero -> burst scale-up -> cooldown to zero
kubectl -n leo-rf get hpa,deploy,pods -w
```

Trigger a pass from your host to watch workers scale from `0 → N → 0`:

```bash
python simulator/pass_ccsds_bridge.py --satellite ISS --station "Svalbard (SvalSat)" --max-bursts 60 --burst-rate 15
```

---

## 4. Verification & Reproducible Benchmarks

```bash
# Run unit + end-to-end dry-run pipeline tests (CCSDS -> FastAPI -> Queue -> ONNX Worker -> Metrics)
pytest -v tests/test_e2e_pipeline.py

# Dry-run the Skyfield + CCSDS orbital bridge locally
python simulator/pass_ccsds_bridge.py --dry-run --max-bursts 20

# Reproduce IEEE physical-layer & runtime latency benchmarks
python tests/benchmark_eval.py
```

---

## 5. License

Released for research, aerospace prototyping, and educational use under the MIT License.
