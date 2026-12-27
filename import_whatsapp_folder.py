import csv
import os
from math import gcd

import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import resample_poly

from config import TARGET_SAMPLE_RATE

SRC_DIR = r"C:\Users\Admin\Downloads\whatapp voice"
OUT_DIR = os.path.join("dataset_ext", "whatsapp_real")
META_PATH = os.path.join(OUT_DIR, "wa_manifest.csv")
CHUNK_SEC = 4.0
CHUNK_SAMPLES = int(TARGET_SAMPLE_RATE * CHUNK_SEC)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(f for f in os.listdir(SRC_DIR) if f.lower().endswith(".ogg"))
    # Strict file-level split: 8 train files, 3 unseen validation files (short, medium, long!)
    # Sorted by name; pick indices 2, 6, 9 as balanced unseen val files (~31s, ~30s, ~100s)
    val_indices = {2, 6, 9}

    rows = []
    tr_chunks = 0
    va_chunks = 0
    for idx, fname in enumerate(files):
        split = "val" if idx in val_indices else "train"
        src = os.path.join(SRC_DIR, fname)
        audio, sr = sf.read(src, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != TARGET_SAMPLE_RATE and sr > 0:
            g = gcd(sr, TARGET_SAMPLE_RATE)
            audio = resample_poly(audio, TARGET_SAMPLE_RATE // g, sr // g).astype(np.float32)

        peak = float(np.max(np.abs(audio)))
        if peak > 1.0:
            audio = audio / peak

        # Slice into non-overlapping 4s chunks, keeping active speech chunks
        saved_this_file = 0
        for c_idx, start in enumerate(range(0, len(audio), CHUNK_SAMPLES)):
            chunk = audio[start : start + CHUNK_SAMPLES]
            if len(chunk) < TARGET_SAMPLE_RATE:  # drop trailing <1s tail
                continue
            rms = float(np.sqrt(np.mean(chunk ** 2) + 1e-12))
            if rms < 0.005:  # skip dead silence
                continue
            out_name = f"wa2_{split}_f{idx:02d}_c{c_idx:03d}.wav"
            out_path = os.path.join(OUT_DIR, out_name)
            pcm16 = np.clip(chunk * 32767.0, -32768, 32767).astype(np.int16)
            wavfile.write(out_path, TARGET_SAMPLE_RATE, pcm16)
            rows.append({
                "path": out_path.replace("\\", "/"),
                "orig_file": fname,
                "label": 0,
                "source": "whatsapp_real_batch2",
                "split": split,
            })
            saved_this_file += 1
            if split == "train":
                tr_chunks += 1
            else:
                va_chunks += 1

        print(f"  [{split.upper():5s}] {fname} ({len(audio)/TARGET_SAMPLE_RATE:5.1f}s) -> {saved_this_file} active chunks")

    with open(META_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "orig_file", "label", "source", "split"])
        w.writeheader()
        w.writerows(rows)

    print(f"\n[DONE] Saved {tr_chunks} train chunks (8 files) + {va_chunks} unseen val chunks (3 files) -> {META_PATH}")


if __name__ == "__main__":
    main()
