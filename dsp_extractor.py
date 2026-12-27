import time
import numpy as np
from config import TARGET_SAMPLE_RATE


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int = TARGET_SAMPLE_RATE,
    n_fft: int = 512,
    n_mels: int = 64,
    fmin: float = 20.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Pure-NumPy Slaney/HTK-normalized triangular Mel filterbank (full-band 20–8000 Hz)."""
    fmax = min(fmax, sr / 2.0)
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    mel_edges = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_edges = _mel_to_hz(mel_edges)

    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = hz_edges[i], hz_edges[i + 1], hz_edges[i + 2]
        up = (freqs - left) / max(center - left, 1e-6)
        down = (right - freqs) / max(right - center, 1e-6)
        tri = np.maximum(0.0, np.minimum(up, down))
        area = tri.sum()
        if area > 0:
            tri /= area
        fb[i] = tri.astype(np.float32)
    return fb


def build_linear_filterbank(
    sr: int = TARGET_SAMPLE_RATE,
    n_fft: int = 512,
    n_bins: int = 64,
    fmin: float = 0.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Pure-NumPy linear triangular filterbank (equal resolution across 0–8 kHz for vocoder artifacts)."""
    fmax = min(fmax, sr / 2.0)
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    edges = np.linspace(fmin, fmax, n_bins + 2)

    fb = np.zeros((n_bins, len(freqs)), dtype=np.float32)
    for i in range(n_bins):
        left, center, right = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - left) / max(center - left, 1e-6)
        down = (right - freqs) / max(right - center, 1e-6)
        tri = np.maximum(0.0, np.minimum(up, down))
        area = tri.sum()
        if area > 0:
            tri /= area
        fb[i] = tri.astype(np.float32)
    return fb


def compute_delta(mat: np.ndarray, width: int = 2) -> np.ndarray:
    """Fast vectorized first-order regression derivative along the time axis (axis=1)."""
    pad = np.pad(mat, ((0, 0), (width, width)), mode="edge")
    num = np.zeros_like(mat, dtype=np.float32)
    den = 2.0 * sum(n * n for n in range(1, width + 1))
    t_len = mat.shape[1]
    for n in range(1, width + 1):
        num += n * (pad[:, width + n : width + n + t_len] - pad[:, width - n : width - n + t_len])
    return (num / den).astype(np.float32)


def _zscore_norm(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr)) + 1e-6
    return ((arr - mean) / std).astype(np.float32)


def prepare_acoustic_tensor(
    log_mel: np.ndarray,
    lin_spec: np.ndarray,
    mel_delta: np.ndarray,
    target_frames: int = 101,
) -> np.ndarray:
    """
    Pure-NumPy tensor builder (zero PyTorch dependency at inference time!).
    Stacks 3 aligned (64, 101) full-band channels with per-channel z-score normalization:
      ch0: Log-Mel Spectrogram (20–8000 Hz)
      ch1: Log-Linear Filterbank (0–8000 Hz, highlights 4–8 kHz vocoder artifacts)
      ch2: Log-Mel Delta (temporal smoothness / unnatural synthesis dynamics)
    Returns shape (1, 3, 64, 101) float32.
    """
    def _align_frames(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32)
        if a.shape[1] == target_frames:
            return a
        if a.shape[1] > target_frames:
            return a[:, :target_frames]
        return np.pad(a, ((0, 0), (0, target_frames - a.shape[1])), mode="edge")

    ch0 = _zscore_norm(_align_frames(log_mel))
    ch1 = _zscore_norm(_align_frames(lin_spec))
    ch2 = _zscore_norm(_align_frames(mel_delta))
    return np.expand_dims(np.stack([ch0, ch1, ch2], axis=0), axis=0).astype(np.float32)


class AcousticFeatureExtractor:
    """
    Stage 02: Full-Band Digital Signal Processing (DSP)
    Fast pure-NumPy STFT -> 3 aligned (64, 101) channels spanning 0–8 kHz:
      1. Log-Mel Spectrogram (20–8000 Hz) for vocal-tract formants & timbre
      2. Log-Linear Filterbank (0–8000 Hz) for high-frequency vocoder artifacts
      3. Log-Mel Delta for frame-to-frame temporal dynamics

    ~10x faster than librosa.cqt and eliminates the old 1,046 Hz CQT ceiling.
    """

    def __init__(
        self,
        sample_rate: int = TARGET_SAMPLE_RATE,
        n_bins: int = 64,
        n_fft: int = 512,
        hop_length: int = 160,  # 10ms hop at 16kHz -> 101 frames per 1.0s window
        pre_emphasis: float = 0.97,
        target_frames: int = 101,
    ):
        self.sample_rate = sample_rate
        self.n_bins = n_bins
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.pre_emphasis = pre_emphasis
        self.target_frames = target_frames

        self._window = np.hanning(n_fft).astype(np.float32)
        self._mel_fb = build_mel_filterbank(sample_rate, n_fft, n_bins, fmin=20.0, fmax=sample_rate / 2.0)
        self._lin_fb = build_linear_filterbank(sample_rate, n_fft, n_bins, fmin=0.0, fmax=sample_rate / 2.0)

    def extract(self, audio_window: np.ndarray) -> dict:
        """
        Computes full-band (0–8 kHz) Log-Mel, Log-Linear, and Log-Mel-Delta signatures
        from a 1D float32 PCM window (typically 1.0s = 16,000 samples).
        """
        t0 = time.perf_counter()

        y = np.asarray(audio_window, dtype=np.float32).flatten()
        min_len = max(self.n_fft, self.hop_length * 8)
        if len(y) < min_len:
            y = np.pad(y, (0, min_len - len(y)))

        # Pre-emphasis gently boosts high-frequency speech & vocoder artifacts
        y_pe = np.empty_like(y)
        y_pe[0] = y[0]
        y_pe[1:] = y[1:] - self.pre_emphasis * y[:-1]

        # Centered reflect-padded STFT (matches librosa's center=True frame count: 101 frames for 16,000 samples)
        pad = self.n_fft // 2
        padded = np.pad(y_pe, (pad, pad), mode="reflect")
        n_frames = 1 + (len(padded) - self.n_fft) // self.hop_length
        strides = (padded.strides[0] * self.hop_length, padded.strides[0])
        frames = np.lib.stride_tricks.as_strided(
            padded,
            shape=(n_frames, self.n_fft),
            strides=strides,
        )
        windowed = frames * self._window
        power = (np.abs(np.fft.rfft(windowed, n=self.n_fft, axis=-1)) ** 2).T.astype(np.float32)

        log_mel = np.log(np.maximum(self._mel_fb @ power, 1e-8)).astype(np.float32)
        lin_spec = np.log(np.maximum(self._lin_fb @ power, 1e-8)).astype(np.float32)
        mel_delta = compute_delta(log_mel, width=2)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "log_mel": log_mel,
            "lin_spec": lin_spec,
            "mel_delta": mel_delta,
            "latency_ms": elapsed_ms,
        }

    def extract_tensor(self, audio_window: np.ndarray) -> tuple[np.ndarray, float]:
        """Convenience method returning ((1, 3, 64, 101) float32 tensor, latency_ms)."""
        feats = self.extract(audio_window)
        tensor = prepare_acoustic_tensor(
            feats["log_mel"],
            feats["lin_spec"],
            feats["mel_delta"],
            target_frames=self.target_frames,
        )
        return tensor, feats["latency_ms"]
