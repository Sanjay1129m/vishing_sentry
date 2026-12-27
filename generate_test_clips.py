import os
import wave
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

OUT_DIR = "test_samples"
TARGET_SR = 16000


def _try_tts_to_wav(text: str, out_path: str) -> bool:
    """Attempts offline text-to-speech synthesis using pyttsx3."""
    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", 165)  # Natural speaking pace (WPM)
        engine.setProperty("volume", 1.0)
        engine.save_to_file(text, out_path)
        engine.runAndWait()

        if not os.path.exists(out_path) or os.path.getsize(out_path) < 1000:
            return False

        # Normalize sample rate to 16kHz mono float32
        sr, data = wavfile.read(out_path)
        if data.ndim > 1:
            data = np.mean(data, axis=1)

        if np.issubdtype(data.dtype, np.integer):
            max_val = float(np.iinfo(data.dtype).max)
            audio = data.astype(np.float32) / max_val
        else:
            audio = data.astype(np.float32)

        if sr != TARGET_SR:
            from math import gcd
            g = gcd(sr, TARGET_SR)
            audio = resample_poly(audio, TARGET_SR // g, sr // g).astype(np.float32)

        # Peak-normalize safely to -3 dBFS (~0.707)
        peak = np.max(np.abs(audio)) + 1e-9
        audio = (audio / peak) * 0.7

        pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
        wavfile.write(out_path, TARGET_SR, pcm16)
        return True
    except Exception as exc:
        print(f"[INFO] TTS unavailable ({exc}); falling back to formant speech-cadence synth.")
        return False


def _synth_formant_cadence(duration_sec: float = 5.0, pitch_hz: float = 135.0) -> np.ndarray:
    """
    Fallback offline generator: creates syllable-like bursts with vocal-tract
    formant resonances (~500 Hz, ~1500 Hz, ~2500 Hz) so buffer & DSP tests
    receive realistic speech-like envelopes without external tools.
    """
    t = np.linspace(0, duration_sec, int(TARGET_SR * duration_sec), endpoint=False, dtype=np.float32)

    # Syllable cadence (~3.5 syllables/sec with pauses)
    syllable_env = np.zeros_like(t)
    num_syllables = int(duration_sec * 3.5)
    for i in range(num_syllables):
        center = (i + 0.5) / 3.5
        width = 0.085
        burst = np.exp(-0.5 * ((t - center) / width) ** 2)
        syllable_env += burst
    syllable_env = np.clip(syllable_env, 0.0, 1.0)

    # Glottal pulse + formant shaping
    f0 = pitch_hz + 8.0 * np.sin(2 * np.pi * 1.8 * t)
    phase = np.cumsum(f0) / TARGET_SR
    glottal = 2.0 * (phase - np.floor(phase + 0.5))

    from scipy.signal import butter, lfilter
    formants = np.zeros_like(t)
    for center_f, bw, weight in [(520.0, 120.0, 0.6), (1480.0, 180.0, 0.3), (2450.0, 220.0, 0.15)]:
        low = max(20.0, center_f - bw) / (TARGET_SR / 2)
        high = min(TARGET_SR / 2 - 100.0, center_f + bw) / (TARGET_SR / 2)
        b, a = butter(2, [low, high], btype="band")
        formants += weight * lfilter(b, a, glottal)

    signal = formants * syllable_env
    peak = np.max(np.abs(signal)) + 1e-9
    return ((signal / peak) * 0.65).astype(np.float32)


def _create_manipulated_variant(base_audio: np.ndarray) -> np.ndarray:
    """
    Creates a synthetic/modified test clip with pitch shift + rapid phase/ring
    modulation to simulate acoustic anomalies during pipeline testing.
    """
    # Pitch-shift up via resampling + length alignment
    shift_factor = 1.22
    shifted = resample_poly(base_audio, 122, 100).astype(np.float32)
    if len(shifted) >= len(base_audio):
        shifted = shifted[: len(base_audio)]
    else:
        shifted = np.pad(shifted, (0, len(base_audio) - len(shifted)))

    t = np.linspace(0, len(shifted) / TARGET_SR, len(shifted), endpoint=False, dtype=np.float32)
    modulator = 0.75 + 0.25 * np.sin(2 * np.pi * 6.5 * t)
    out = shifted * modulator

    peak = np.max(np.abs(out)) + 1e-9
    return ((out / peak) * 0.65).astype(np.float32)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    bonafide_path = os.path.join(OUT_DIR, "bonafide_test.wav")
    spoof_sim_path = os.path.join(OUT_DIR, "spoof_sim_test.wav")

    test_script = (
        "Hello, this is a local test call for Vishing Sentry. "
        "Verifying real-time audio loopback capture and acoustic analysis on device."
    )

    used_tts = _try_tts_to_wav(test_script, bonafide_path)
    if not used_tts:
        bonafide_audio = _synth_formant_cadence(duration_sec=5.0, pitch_hz=135.0)
        pcm16 = np.clip(bonafide_audio * 32767.0, -32768, 32767).astype(np.int16)
        wavfile.write(bonafide_path, TARGET_SR, pcm16)
    else:
        _, raw_int16 = wavfile.read(bonafide_path)
        bonafide_audio = raw_int16.astype(np.float32) / 32768.0

    spoof_audio = _create_manipulated_variant(bonafide_audio)
    spoof_pcm16 = np.clip(spoof_audio * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(spoof_sim_path, TARGET_SR, spoof_pcm16)

    print(f"[OK] Generated: {bonafide_path} ({TARGET_SR} Hz, mono)")
    print(f"[OK] Generated: {spoof_sim_path} ({TARGET_SR} Hz, mono)")


if __name__ == "__main__":
    main()