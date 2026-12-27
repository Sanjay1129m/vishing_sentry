import time
import threading
import warnings
import numpy as np
import soundcard as sc
from soundcard.mediafoundation import SoundcardRuntimeWarning
from scipy.signal import resample_poly
from math import gcd

from config import TARGET_SAMPLE_RATE, CHUNK_DURATION_MS
from ring_buffer import AudioRingBuffer


class VirtualAudioProxy:
    """
    Stage 01: Inline Stream Capture
    Captures live VoIP playback audio via OS loopback driver in 100ms hardware blocks
    and pushes normalized 16kHz mono PCM chunks into the Ring Buffer (D1).
    """

    def __init__(self, ring_buffer: AudioRingBuffer, capture_rate: int = 48000, hardware_block_ms: int = 100):
        self.ring_buffer = ring_buffer
        self.capture_rate = capture_rate
        self.hardware_block_ms = max(CHUNK_DURATION_MS, hardware_block_ms)
        self.capture_frames = int(self.capture_rate * (self.hardware_block_ms / 1000.0))
        self._running = False
        self._thread = None
        self.last_capture_latency_ms = 0.0
        self.peak_rms = 0.0

        common = gcd(self.capture_rate, TARGET_SAMPLE_RATE)
        self._up = TARGET_SAMPLE_RATE // common
        self._down = self.capture_rate // common

    def _get_loopback_mic(self):
        default_speaker = sc.default_speaker()
        loopback_mic = sc.get_microphone(id=str(default_speaker.id), include_loopback=True)
        return loopback_mic, default_speaker.name

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)

    def _capture_loop(self):
        mic, device_name = self._get_loopback_mic()
        print(f"[STAGE 01] Loopback Attached -> '{device_name}' @ {self.capture_rate}Hz ({self.hardware_block_ms}ms block)")

        warnings.filterwarnings("ignore", category=SoundcardRuntimeWarning)

        with mic.recorder(samplerate=self.capture_rate, channels=2) as recorder:
            while self._running:
                t0 = time.perf_counter()

                stereo_chunk = recorder.record(numframes=self.capture_frames)
                mono_chunk = np.mean(stereo_chunk, axis=1)

                if self.capture_rate != TARGET_SAMPLE_RATE:
                    resampled = resample_poly(mono_chunk, self._up, self._down).astype(np.float32)
                else:
                    resampled = mono_chunk.astype(np.float32)

                self.ring_buffer.write(resampled)
                self.peak_rms = float(np.sqrt(np.mean(np.square(resampled)) + 1e-12))
                self.last_capture_latency_ms = (time.perf_counter() - t0) * 1000.0