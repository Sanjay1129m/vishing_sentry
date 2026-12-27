import argparse
import time
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd

from config import TARGET_SAMPLE_RATE, RING_BUFFER_CAPACITY
from database import LocalTelemetryDB
from ring_buffer import AudioRingBuffer
from audio_proxy import VirtualAudioProxy
from dsp_extractor import AcousticFeatureExtractor


def load_wav_16k_mono(path: str) -> np.ndarray:
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if np.issubdtype(data.dtype, np.integer):
        audio = data.astype(np.float32) / float(np.iinfo(data.dtype).max)
    else:
        audio = data.astype(np.float32)
    if sr != TARGET_SAMPLE_RATE:
        g = gcd(sr, TARGET_SAMPLE_RATE)
        audio = resample_poly(audio, TARGET_SAMPLE_RATE // g, sr // g).astype(np.float32)
    return audio


def run_file_benchmarks(extractor: AcousticFeatureExtractor):
    samples = [
        ("Bonafide", "test_samples/bonafide_test.wav"),
        ("Spoof Sim", "test_samples/spoof_sim_test.wav"),
    ]
    print("\n--- Offline DSP Feature Benchmark (1.0s Window) ---")
    for label, path in samples:
        try:
            audio = load_wav_16k_mono(path)
        except FileNotFoundError:
            print(f"[SKIP] {path} not found. Run generate_test_clips.py first.")
            continue

        window_len = TARGET_SAMPLE_RATE  # 1 second = 16,000 samples
        if len(audio) < window_len:
            audio = np.pad(audio, (0, window_len - len(audio)))

        # Warmup once so JIT/cache overhead isn't skewing steady-state timing
        _ = extractor.extract(audio[:window_len])

        latencies = []
        for start in range(0, len(audio) - window_len + 1, window_len // 2):
            res = extractor.extract(audio[start : start + window_len])
            latencies.append(res["latency_ms"])

        print(
            f"{label:<11} | LogMel shape: {res['log_mel'].shape} | "
            f"LinSpec shape: {res['lin_spec'].shape} | "
            f"Delta shape: {res['mel_delta'].shape} | "
            f"Avg DSP: {np.mean(latencies):.2f} ms (max {np.max(latencies):.2f} ms)"
        )


def run_live_loop(extractor: AcousticFeatureExtractor, db: LocalTelemetryDB, stream_id: int):
    ring_buffer = AudioRingBuffer(capacity=RING_BUFFER_CAPACITY)
    proxy = VirtualAudioProxy(ring_buffer=ring_buffer, capture_rate=48000)
    proxy.start()
    print("\n[LIVE PHASE 2] Extracting full-band Log-Mel + Log-Linear + Delta every 0.5s. Ctrl+C to stop.\n")

    try:
        while True:
            time.sleep(0.5)
            window = ring_buffer.read_latest(TARGET_SAMPLE_RATE)
            if np.max(np.abs(window)) < 1e-4:
                continue

            feats = extractor.extract(window)
            feat_id = db.save_acoustic_feature(stream_id, feats["log_mel"], feats["lin_spec"])
            print(
                f"\r[FEAT #{feat_id}] LogMel: {feats['log_mel'].shape} | LinSpec: {feats['lin_spec'].shape} | "
                f"DSP Time: {feats['latency_ms']:.2f} ms",
                end="",
            )
    except KeyboardInterrupt:
        print("\n[SYSTEM] Stopping live Phase 2 extractor...")
        proxy.stop()


def main():
    parser = argparse.ArgumentParser(description="Vishing Sentry Phase 2 DSP Runner")
    parser.add_argument("--live", action="store_true", help="Run against live loopback audio")
    args = parser.parse_args()

    extractor = AcousticFeatureExtractor()
    run_file_benchmarks(extractor)

    if args.live:
        db = LocalTelemetryDB()
        _, stream_id = db.create_default_session(caller_id="Phase2_Live_DSP")
        run_live_loop(extractor, db, stream_id)


if __name__ == "__main__":
    main()