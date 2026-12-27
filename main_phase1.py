import time
import numpy as np
from config import RING_BUFFER_CAPACITY, TARGET_SAMPLE_RATE
from database import LocalTelemetryDB
from ring_buffer import AudioRingBuffer
from audio_proxy import VirtualAudioProxy


def main():
    print("=" * 60)
    print("  VISHING SENTRY | PHASE 1: AUDIO INGESTION & RING BUFFER")
    print("  Privacy Mode: 100% Local-Only (0 MB Cloud Egress)")
    print("=" * 60)

    # 1. Initialize Local ER Database
    db = LocalTelemetryDB()
    session_id, stream_id = db.create_default_session(caller_id="Live_UC_Channel_01")
    print(f"[DB] Initialized CallSession #{session_id} | AudioStream #{stream_id}")

    # 2. Initialize Ring Buffer (D1) & Virtual Audio Proxy
    ring_buffer = AudioRingBuffer(capacity=RING_BUFFER_CAPACITY)
    proxy = VirtualAudioProxy(ring_buffer=ring_buffer, capture_rate=48000)
    proxy.start()

    print("[SYSTEM] Listening to system/VoIP output... Press Ctrl+C to stop.\n")

    try:
        while True:
            time.sleep(0.5)
            # Simulate Stage 02 DSP consumer reading a 1-second analysis window
            window = ring_buffer.read_latest(TARGET_SAMPLE_RATE)
            db_level = 20 * np.log10(proxy.peak_rms + 1e-9)
            latency = proxy.last_capture_latency_ms
            budget_status = "OK (<30ms)" if latency < 30.0 else "WARN (>30ms)"

            print(
                f"\r[STREAM #{stream_id}] Buffer Samples: {ring_buffer.total_written:>8} | "
                f"Signal: {db_level:>6.1f} dBFS | "
                f"Processing Overhead: {latency - 20.0:>5.2f} ms [{budget_status}]",
                end=""
            )
    except KeyboardInterrupt:
        print("\n\n[SYSTEM] Shutting down Phase 1 Audio Proxy cleanly...")
        proxy.stop()
        print("[SYSTEM] Done.")


if __name__ == "__main__":
    main()