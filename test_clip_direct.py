import argparse
import os
import numpy as np
from dsp_extractor import AcousticFeatureExtractor
from edge_inference import EdgeDeepfakeEngine
from train_and_export_onnx import _load_wav_16k_mono


def score_clip(wav_path: str, onnx_path: str) -> None:
    if not os.path.exists(wav_path):
        raise FileNotFoundError(f"Missing {wav_path}.")
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"Missing {onnx_path}.")

    audio = _load_wav_16k_mono(wav_path)
    extractor = AcousticFeatureExtractor()
    engine = EdgeDeepfakeEngine(onnx_path)

    scores = []
    dsp_times = []
    infer_times = []
    for start in range(0, max(1, len(audio) - 16000 + 1), 8000):
        win = audio[start : start + 16000]
        if len(win) < 16000:
            win = np.pad(win, (0, 16000 - len(win)))
        tensor, dsp_ms = extractor.extract_tensor(win)
        pred = engine.predict_tensor(tensor)
        scores.append(pred["score_pct"])
        dsp_times.append(dsp_ms)
        infer_times.append(pred["inference_ms"])

    verdict = "DEEPFAKE / SPOOF" if float(np.mean(scores)) >= engine.alert_threshold * 100.0 else "BONAFIDE / REAL"
    print(f"File: {wav_path} | Model: {onnx_path}")
    print(f"Window spoof scores (%): {[round(s, 1) for s in scores]}")
    print(
        f"Mean: {float(np.mean(scores)):.1f}% | Peak: {max(scores):.1f}% | "
        f"Threshold: {engine.alert_threshold*100:.1f}% | Verdict: {verdict}"
    )
    print(f"Avg latency -> DSP: {float(np.mean(dsp_times)):.2f} ms | ONNX: {float(np.mean(infer_times)):.2f} ms")


def main():
    parser = argparse.ArgumentParser(description="Score a WAV clip directly with the Vishing Sentry ONNX model")
    parser.add_argument("wav", nargs="?", default=os.path.join("test_samples", "spoof_sim_test.wav"))
    parser.add_argument("--model", default=os.path.join("models", "vishing_sentry_int8.onnx"))
    args = parser.parse_args()
    score_clip(args.wav, args.model)


if __name__ == "__main__":
    main()
