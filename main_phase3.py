import argparse
import os
import time
import numpy as np

from config import TARGET_SAMPLE_RATE, RING_BUFFER_CAPACITY
from database import LocalTelemetryDB
from ring_buffer import AudioRingBuffer
from audio_proxy import VirtualAudioProxy
from dsp_extractor import AcousticFeatureExtractor
from edge_inference import EdgeDeepfakeEngine

MODEL_DIR = "models"
FP32_PATH = os.path.join(MODEL_DIR, "vishing_sentry_fp32.onnx")
INT8_PATH = os.path.join(MODEL_DIR, "vishing_sentry_int8.onnx")


def run_live_inference(model_path: str):
    db = LocalTelemetryDB()
    session_id, stream_id = db.create_default_session(caller_id="Phase3_Edge_ONNX")
    ring_buffer = AudioRingBuffer(capacity=RING_BUFFER_CAPACITY)
    proxy = VirtualAudioProxy(ring_buffer=ring_buffer, capture_rate=48000)
    extractor = AcousticFeatureExtractor()
    engine = EdgeDeepfakeEngine(onnx_model_path=model_path, intra_op_threads=2)

    proxy.start()
    print(f"\n[STAGE 03] Loaded ONNX Engine -> {model_path} (alert_threshold={engine.alert_threshold:.2f})")
    print("[LIVE PHASE 3] Streaming Audio -> DSP -> ONNX. Ctrl+C to stop.\n")

    try:
        while True:
            time.sleep(0.5)
            window = ring_buffer.read_latest(TARGET_SAMPLE_RATE)
            if np.max(np.abs(window)) < 1e-4:
                continue

            feats = extractor.extract(window)
            pred = engine.predict(feats)
            total_ms = feats["latency_ms"] + pred["inference_ms"]

            alert_tag = ""
            if pred["is_alert"]:
                db.save_threat_alert(session_id, pred["probability"], pred["alert_level"])
                alert_tag = f" | ALERT [{pred['alert_level']}]"

            print(
                f"\r[SCORE: {pred['score_pct']:5.1f}%] "
                f"DSP: {feats['latency_ms']:5.1f}ms + ONNX: {pred['inference_ms']:4.2f}ms "
                f"(Total: {total_ms:5.1f}ms){alert_tag}     ",
                end="",
            )
    except KeyboardInterrupt:
        print("\n[SYSTEM] Stopping Phase 3 inference engine...")
        proxy.stop()


def main():
    parser = argparse.ArgumentParser(description="Vishing Sentry Phase 3 Edge-AI Runner")
    parser.add_argument("--train-export", action="store_true", help="Distill student & export INT8 ONNX")
    parser.add_argument("--fp32", action="store_true", help="Use FP32 ONNX instead of INT8")
    args = parser.parse_args()

    if args.train_export or not os.path.exists(INT8_PATH):
        from train_and_export_onnx import distill_and_export

        distill_and_export()

    chosen_model = FP32_PATH if args.fp32 and os.path.exists(FP32_PATH) else INT8_PATH
    run_live_inference(chosen_model)


if __name__ == "__main__":
    main()