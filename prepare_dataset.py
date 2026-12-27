import argparse
import os
import numpy as np
import librosa
from scipy.io import wavfile

from config import TARGET_SAMPLE_RATE

BONAFIDE_DIR = os.path.join("dataset", "bonafide")
SPOOF_DIR = os.path.join("dataset", "spoof")


def save_as_16k_wav(src_path: str, dst_path: str) -> None:
    audio, _ = librosa.load(src_path, sr=TARGET_SAMPLE_RATE, mono=True)
    peak = float(np.max(np.abs(audio))) + 1e-9
    if peak > 1.0:
        audio = audio / peak
    pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(dst_path, TARGET_SAMPLE_RATE, pcm16)


def import_asvspoof(audio_dir: str, protocol_file: str, max_per_class: int = 150) -> None:
    os.makedirs(BONAFIDE_DIR, exist_ok=True)
    os.makedirs(SPOOF_DIR, exist_ok=True)

    counts = {"bonafide": 0, "spoof": 0}
    with open(protocol_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            file_stem = parts[1]
            label = parts[-1].lower()
            if label not in counts or counts[label] >= max_per_class:
                continue

            src_path = None
            for ext in (".flac", ".wav"):
                candidate = os.path.join(audio_dir, file_stem + ext)
                if os.path.exists(candidate):
                    src_path = candidate
                    break

            if not src_path:
                continue

            dst_dir = BONAFIDE_DIR if label == "bonafide" else SPOOF_DIR
            dst_path = os.path.join(dst_dir, f"{file_stem}.wav")
            save_as_16k_wav(src_path, dst_path)
            counts[label] += 1

            if counts["bonafide"] >= max_per_class and counts["spoof"] >= max_per_class:
                break

    print(f"[ASVSPOOF IMPORTED] Bonafide: {counts['bonafide']} | Spoof: {counts['spoof']}")


def import_bonafide_folder(src_folder: str, max_files: int = 150) -> None:
    os.makedirs(BONAFIDE_DIR, exist_ok=True)
    imported = 0
    for root, _, files in os.walk(src_folder):
        for fname in sorted(files):
            if not fname.lower().endswith((".wav", ".flac")):
                continue
            if fname.startswith("_"):
                continue

            src_path = os.path.join(root, fname)
            parent_tag = os.path.basename(root)
            out_name = f"{parent_tag}_{os.path.splitext(fname)[0]}.wav"
            dst_path = os.path.join(BONAFIDE_DIR, out_name)

            save_as_16k_wav(src_path, dst_path)
            imported += 1
            if imported >= max_files:
                print(f"[BONAFIDE IMPORTED] Saved {imported} clips to {BONAFIDE_DIR}")
                return

    print(f"[BONAFIDE IMPORTED] Saved {imported} clips to {BONAFIDE_DIR}")


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset/bonafide and dataset/spoof for Vishing Sentry")
    parser.add_argument("--asv-audio", type=str, help="Path to ASVspoof audio folder (flac/wav)")
    parser.add_argument("--asv-proto", type=str, help="Path to ASVspoof protocol .txt file")
    parser.add_argument("--bonafide-dir", type=str, help="Path to Speech Commands or real voice folder")
    parser.add_argument("--in-the-wild", type=str, help="Path to extracted release_in_the_wild folder")
    parser.add_argument("--limit", type=int, default=150, help="Max clips per class (default: 150)")
    args = parser.parse_args()

    if args.in_the_wild:
        import_in_the_wild(args.in_the_wild, max_per_class=args.limit)
    elif args.asv_audio and args.asv_proto:
        import_asvspoof(args.asv_audio, args.asv_proto, max_per_class=args.limit)
    elif args.bonafide_dir:
        import_bonafide_folder(args.bonafide_dir, max_files=args.limit)
    else:
        print("Provide one of: (--in-the-wild PATH), (--asv-audio AND --asv-proto), OR (--bonafide-dir PATH).")

import csv

def import_in_the_wild(dataset_root: str, max_per_class: int = 300) -> None:
    """
    Reads meta.csv from the In-the-Wild dataset folder:
      file,speaker,label   (where label is 'bona-fide' or 'spoof')
    and copies/normalizes up to `max_per_class` clips into dataset/bonafide and dataset/spoof.
    """
    os.makedirs(BONAFIDE_DIR, exist_ok=True)
    os.makedirs(SPOOF_DIR, exist_ok=True)

    meta_path = os.path.join(dataset_root, "meta.csv")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"meta.csv not found inside {dataset_root}")

    counts = {"bona-fide": 0, "spoof": 0}
    with open(meta_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row["file"].strip()
            speaker = row.get("speaker", "spk").strip().replace(" ", "_")
            label = row["label"].strip().lower()

            if label not in counts or counts[label] >= max_per_class:
                continue

            src_path = os.path.join(dataset_root, fname)
            if not os.path.exists(src_path):
                continue

            dst_dir = BONAFIDE_DIR if label == "bona-fide" else SPOOF_DIR
            dst_path = os.path.join(dst_dir, f"{speaker}_{fname}")
            save_as_16k_wav(src_path, dst_path)
            counts[label] += 1

            if counts["bona-fide"] >= max_per_class and counts["spoof"] >= max_per_class:
                break

    print(f"[IN-THE-WILD IMPORTED] Bonafide: {counts['bona-fide']} | Spoof: {counts['spoof']}")
if __name__ == "__main__":
    main()