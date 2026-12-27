import os
import threading
import time
import numpy as np
import uvicorn

from config import TARGET_SAMPLE_RATE, RING_BUFFER_CAPACITY
from database import LocalTelemetryDB
from ring_buffer import AudioRingBuffer
from audio_proxy import VirtualAudioProxy
from dsp_extractor import AcousticFeatureExtractor
from edge_inference import EdgeDeepfakeEngine, load_model_config
from api_server import app, telemetry_state
from hud_overlay import TransparentThreatHUD

MODEL_DIR = "models"
FP32_PATH = os.path.join(MODEL_DIR, "vishing_sentry_fp32.onnx")
INT8_PATH = os.path.join(MODEL_DIR, "vishing_sentry_int8.onnx")


def _select_model_path() -> str:
    cfg = load_model_config()
    if cfg.get("recommended_model") == "fp32" and os.path.exists(FP32_PATH):
        return FP32_PATH
    if os.path.exists(INT8_PATH):
        return INT8_PATH
    return FP32_PATH


def _start_api_server(host: str = "127.0.0.1", port: int = 8765):
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    server.run()


def _inference_worker(stop_event: threading.Event, model_path: str):
    db = LocalTelemetryDB()
    session_id, _ = db.create_default_session(caller_id="Phase4_Live_VoIP")

    ring = AudioRingBuffer(capacity=RING_BUFFER_CAPACITY)
    proxy = VirtualAudioProxy(ring)
    proxy.start()

    extractor = AcousticFeatureExtractor()
    engine = EdgeDeepfakeEngine(model_path)
    alert_threshold = engine.alert_threshold
    suspicious_threshold = engine.suspicious_threshold
    alert_streak_required = int(engine.config.get("alert_streak_required", 3))

    smoothed_prob = 0.0
    alert_streak = 0
    last_db_alert_ts = 0.0
    alert_db_cooldown_sec = 3.0

    try:
        while not stop_event.is_set():
            window = ring.read_latest(TARGET_SAMPLE_RATE)
            if window is None or len(window) == 0:
                time.sleep(0.05)
                continue

            window = np.asarray(window, dtype=np.float32).reshape(-1)
            rms = float(np.sqrt(np.mean(np.square(window)) + 1e-12))
            db_fs = 20.0 * np.log10(rms + 1e-9)

            if db_fs < -45.0:
                smoothed_prob *= 0.70
                alert_streak = 0
                telemetry_state.update(
                    {
                        "score_pct": round(smoothed_prob * 100.0, 2),
                        "probability": round(smoothed_prob, 4),
                        "alert_level": "QUIET",
                        "is_alert": False,
                        "alert_threshold_pct": round(alert_threshold * 100.0, 1),
                        "suspicious_threshold_pct": round(suspicious_threshold * 100.0, 1),
                        "dsp_ms": 0.0,
                        "onnx_ms": 0.0,
                        "total_ms": 0.0,
                        "status": "NO_ACTIVE_VOICE",
                    }
                )
                time.sleep(0.10)
                continue

            # Single DSP extraction + single ONNX inference pass (fixed double-call bug!)
            t0 = time.perf_counter()
            tensor, _ = extractor.extract_tensor(window)
            t1 = time.perf_counter()
            pred = engine.predict_tensor(tensor)
            t2 = time.perf_counter()

            dsp_ms = round((t1 - t0) * 1000.0, 2)
            onnx_ms = round((t2 - t1) * 1000.0, 2)
            total_ms = round((t2 - t0) * 1000.0, 2)
            raw_prob = float(pred["probability"])

            # Asymmetric EMA smoothing: fast rise on threats, smoother decay on brief pauses
            alpha = 0.45 if raw_prob > smoothed_prob else 0.25
            smoothed_prob = alpha * raw_prob + (1.0 - alpha) * smoothed_prob

            if smoothed_prob >= alert_threshold:
                alert_streak += 1
            else:
                alert_streak = 0

            is_alert = alert_streak >= alert_streak_required
            if is_alert:
                level = "CRITICAL" if smoothed_prob >= max(0.90, alert_threshold + 0.12) else "HIGH"
                now = time.monotonic()
                if now - last_db_alert_ts >= alert_db_cooldown_sec:
                    db.save_threat_alert(session_id, smoothed_prob, level)
                    last_db_alert_ts = now
            elif smoothed_prob >= suspicious_threshold:
                level = "MEDIUM"
            else:
                level = "LOW"

            telemetry_state.update(
                {
                    "score_pct": round(smoothed_prob * 100.0, 2),
                    "probability": round(smoothed_prob, 4),
                    "alert_level": level,
                    "is_alert": is_alert,
                    "alert_threshold_pct": round(alert_threshold * 100.0, 1),
                    "suspicious_threshold_pct": round(suspicious_threshold * 100.0, 1),
                    "dsp_ms": dsp_ms,
                    "onnx_ms": onnx_ms,
                    "total_ms": total_ms,
                    "status": "VOICE_ANALYZED",
                }
            )
            time.sleep(0.20)

    finally:
        proxy.stop()


def main():
    model_path = _select_model_path()
    if not os.path.exists(model_path):
        from train_and_export_onnx import distill_and_export

        distill_and_export()
        model_path = _select_model_path()

    print(f"[PHASE 4] Using model: {model_path}")
    stop_event = threading.Event()

    api_thread = threading.Thread(target=_start_api_server, daemon=True)
    api_thread.start()

    worker_thread = threading.Thread(
        target=_inference_worker,
        args=(stop_event, model_path),
        daemon=True,
    )
    worker_thread.start()

    hud = TransparentThreatHUD(refresh_ms=150)
    try:
        hud.run()
    finally:
        stop_event.set()


if __name__ == "__main__":
    main()
