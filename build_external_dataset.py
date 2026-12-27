import argparse
import csv
import os
import random
import shutil
from collections import defaultdict
from math import gcd

import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import resample_poly

from config import TARGET_SAMPLE_RATE

OUT_ROOT = "dataset_ext"
BON_DIR = os.path.join(OUT_ROOT, "bonafide")
SPF_DIR = os.path.join(OUT_ROOT, "spoof")
WA_HOLDOUT_DIR = os.path.join(OUT_ROOT, "holdout_whatsapp")
MANIFEST_PATH = os.path.join(OUT_ROOT, "manifest.csv")


def load_and_save_16k_wav(src_path: str, dst_path: str) -> bool:
    """Fast soundfile -> scipy resample -> 16 kHz mono PCM16 writer."""
    try:
        audio, sr = sf.read(src_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if len(audio) < int(0.4 * sr):
            return False
        if sr != TARGET_SAMPLE_RATE and sr > 0:
            g = gcd(sr, TARGET_SAMPLE_RATE)
            audio = resample_poly(audio, TARGET_SAMPLE_RATE // g, sr // g).astype(np.float32)
        peak = float(np.max(np.abs(audio)))
        if peak < 1e-4:
            return False
        if peak > 1.0:
            audio = audio / peak
        pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
        wavfile.write(dst_path, TARGET_SAMPLE_RATE, pcm16)
        return True
    except Exception:
        return False


def preserve_whatsapp_holdout() -> list[dict]:
    os.makedirs(WA_HOLDOUT_DIR, exist_ok=True)
    rows = []
    old_bon = os.path.join("dataset", "bonafide")
    if not os.path.isdir(old_bon):
        return rows
    for fname in sorted(os.listdir(old_bon)):
        if fname.startswith("WhatsApp") and fname.lower().endswith(".wav"):
            src = os.path.join(old_bon, fname)
            dst = os.path.join(WA_HOLDOUT_DIR, fname)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
            rows.append({
                "path": dst.replace("\\", "/"),
                "label": 0,
                "source": "whatsapp_holdout",
                "speaker": "user_whatsapp",
                "split": "holdout",
            })
    print(f"[WHATSAPP HOLDOUT] Preserved {len(rows)} real VoIP/Opus voice notes -> {WA_HOLDOUT_DIR}")
    return rows


def import_in_the_wild_balanced(itw_root: str, cap_per_spk_per_class: int = 30, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    meta_path = os.path.join(itw_root, "meta.csv")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"meta.csv not found in {itw_root}")

    by_spk = defaultdict(lambda: {"bona-fide": [], "spoof": []})
    with open(meta_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = row["label"].strip().lower()
            if label not in ("bona-fide", "spoof"):
                continue
            spk = row["speaker"].strip()
            fname = row["file"].strip()
            by_spk[spk][label].append(fname)

    # Speaker-disjoint 75% train / 25% val split across all speakers
    speakers = sorted(by_spk.keys())
    rng.shuffle(speakers)
    n_val = max(8, int(round(0.25 * len(speakers))))
    val_spks = set(speakers[:n_val])
    print(f"[ITW] Speakers total: {len(speakers)} -> Train: {len(speakers)-n_val} | Unseen Val: {n_val}")

    rows = []
    counts = {"train_0": 0, "train_1": 0, "val_0": 0, "val_1": 0}
    for spk in speakers:
        split = "val" if spk in val_spks else "train"
        spk_tag = "".join(c if c.isalnum() else "_" for c in spk)
        # Balance within each speaker so the model CANNOT use speaker identity as a shortcut!
        bon_list = by_spk[spk]["bona-fide"][:]
        spf_list = by_spk[spk]["spoof"][:]
        rng.shuffle(bon_list)
        rng.shuffle(spf_list)
        n_take = min(len(bon_list), len(spf_list), cap_per_spk_per_class)
        if n_take == 0:
            continue

        for lbl_str, lbl_int, flist, dst_dir in [
            ("bona-fide", 0, bon_list[:n_take], BON_DIR),
            ("spoof", 1, spf_list[:n_take], SPF_DIR),
        ]:
            for fname in flist:
                src = os.path.join(itw_root, fname)
                if not os.path.exists(src):
                    continue
                out_name = f"itw_{spk_tag}_{os.path.splitext(fname)[0]}.wav"
                dst = os.path.join(dst_dir, out_name)
                if not os.path.exists(dst):
                    if not load_and_save_16k_wav(src, dst):
                        continue
                rows.append({
                    "path": dst.replace("\\", "/"),
                    "label": lbl_int,
                    "source": "in_the_wild",
                    "speaker": spk,
                    "split": split,
                })
                counts[f"{split}_{lbl_int}"] += 1

    print(
        f"[ITW IMPORTED] Train real={counts['train_0']} fake={counts['train_1']} | "
        f"Unseen-Speaker Val real={counts['val_0']} fake={counts['val_1']}"
    )
    return rows


def import_librispeech(libri_root: str, per_speaker: int = 10, seed: int = 42) -> list[dict]:
    rng = random.Random(seed + 7)
    by_spk = defaultdict(list)
    for root, _, files in os.walk(libri_root):
        for fname in sorted(files):
            if fname.lower().endswith(".flac"):
                spk = fname.split("-")[0]
                by_spk[spk].append(os.path.join(root, fname))

    speakers = sorted(by_spk.keys())
    rng.shuffle(speakers)
    n_val = max(6, int(round(0.25 * len(speakers))))
    val_spks = set(speakers[:n_val])
    print(f"[LIBRISPEECH] Speakers total: {len(speakers)} -> Train: {len(speakers)-n_val} | Unseen Val: {n_val}")

    rows = []
    counts = {"train": 0, "val": 0}
    for spk in speakers:
        split = "val" if spk in val_spks else "train"
        flist = by_spk[spk][:]
        rng.shuffle(flist)
        taken = 0
        for src in flist:
            if taken >= per_speaker:
                break
            stem = os.path.splitext(os.path.basename(src))[0]
            dst = os.path.join(BON_DIR, f"libri_{stem}.wav")
            if not os.path.exists(dst):
                if not load_and_save_16k_wav(src, dst):
                    continue
            rows.append({
                "path": dst.replace("\\", "/"),
                "label": 0,
                "source": "librispeech",
                "speaker": f"libri_{spk}",
                "split": split,
            })
            counts[split] += 1
            taken += 1

    print(f"[LIBRISPEECH IMPORTED] Train real={counts['train']} | Unseen-Speaker Val real={counts['val']}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--itw-root", required=True, help="Directory containing meta.csv and wavs")
    parser.add_argument("--libri-root", required=True, help="LibriSpeech dev-clean directory")
    parser.add_argument("--itw-cap", type=int, default=30, help="Max clips per speaker per class from In-the-Wild")
    parser.add_argument("--libri-cap", type=int, default=10, help="Max clips per speaker from LibriSpeech")
    args = parser.parse_args()

    os.makedirs(BON_DIR, exist_ok=True)
    os.makedirs(SPF_DIR, exist_ok=True)

    rows = []
    rows.extend(preserve_whatsapp_holdout())
    rows.extend(import_in_the_wild_balanced(args.itw_root, cap_per_spk_per_class=args.itw_cap))
    rows.extend(import_librispeech(args.libri_root, per_speaker=args.libri_cap))

    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "source", "speaker", "split"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[MANIFEST] Saved {len(rows)} entries -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
