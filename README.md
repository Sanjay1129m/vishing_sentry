# Vishing Sentry

Vishing Sentry is a local, real-time audio analysis prototype for flagging speech that may be synthetically generated or manipulated. It captures system loopback audio, extracts acoustic features, runs an ONNX classifier, and records alert telemetry locally.

> **Important:** This is an experimental signal, not proof that a call is fraudulent. Do not use its scores as the sole basis for security, financial, or other consequential decisions. Performance can vary with codecs, microphones, speakers, and real-world conditions.

## How it works

1. **Audio capture:** `audio_proxy.py` captures system loopback audio and resamples it to 16 kHz mono.
2. **Feature extraction:** `dsp_extractor.py` derives log-mel, linear-spectrum, and mel-delta features.
3. **On-device inference:** `edge_inference.py` runs an ONNX model with ONNX Runtime on the CPU.
4. **Telemetry and display:** the phase runners store session and alert metadata in a local SQLite database. Phase 4 also serves a local HTTP/WebSocket API and opens a desktop HUD.

The application is designed to process audio locally. Phase 4 binds its API to `127.0.0.1`; do not change that to a public interface without adding appropriate authentication and access controls.

## Requirements

- Python 3.10 or later
- Windows with an available system audio loopback device for live capture
- Dependencies listed in [`requirements.txt`](requirements.txt)
- An exported ONNX model for live inference

Training and export additionally require PyTorch, the training datasets, and the teacher/student model files used by the training scripts. These data and model assets are not included in this repository.

## Setup

From the project directory, create and activate a virtual environment, then install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, use the Python executable in `.venv\Scripts` directly.

## Run

Run a phase from the project directory:

```powershell
python main_phase1.py
python main_phase2.py
python main_phase2.py --live
python main_phase3.py
python main_phase3.py --fp32
python main_phase4.py
```

- **Phase 1** checks live loopback audio capture and buffering.
- **Phase 2** runs offline feature benchmarks using generated clips; pass `--live` to also capture live audio.
- **Phase 3** runs live ONNX inference. Use `--train-export` to run the training/export pipeline; it requires the separately supplied training assets.
- **Phase 4** runs live inference, the HUD, and a local telemetry API. It uses the configured FP32 model when available and otherwise tries the INT8 model.

The ONNX files are expected under `models/` (for example, `vishing_sentry_fp32.onnx` and `vishing_sentry_int8.onnx`). Supply models and any datasets separately, ensuring you have the right to use them. The generated benchmark clips are also local and are not tracked.

## Local API (Phase 4)

The API listens on `http://127.0.0.1:8765` while Phase 4 is running:

- `GET /health` — health status
- `GET /telemetry/latest` — latest in-memory inference snapshot
- `GET /alerts/recent` — recent locally stored alerts
- `WS /ws/telemetry` — telemetry updates over WebSocket

The SQLite database is created locally as `vishing_sentry_local.db`.

## Data and model assets

This repository intentionally excludes audio recordings, datasets, model weights, generated clips, local databases, caches, and the project presentation. Keep those assets local unless you have verified the applicable consent, privacy, and redistribution rights. Dataset and model provenance should be documented before sharing any such assets.
