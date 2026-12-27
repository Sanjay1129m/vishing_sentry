import argparse
import asyncio
import csv
import os
import random
from math import gcd

import edge_tts
import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import resample_poly

from config import TARGET_SAMPLE_RATE

OUT_ROOT = "dataset_ext"
SPF_DIR = os.path.join(OUT_ROOT, "spoof")
MANIFEST_PATH = os.path.join(OUT_ROOT, "manifest.csv")

# 7 train voices + 3 STRICTLY UNSEEN val voices (diverse accents, genders)
TRAIN_VOICES = [
    "en-US-GuyNeural",
    "en-US-JennyNeural",
    "en-US-AriaNeural",
    "en-GB-RyanNeural",
    "en-GB-SoniaNeural",
    "en-IN-PrabhatNeural",
    "en-IN-NeerjaNeural",
]

VAL_UNSEEN_VOICES = [
    "en-AU-WilliamNeural",
    "en-AU-NatashaNeural",
    "en-CA-LiamNeural",
]

VISHING_SENTENCES = [
    "Hello, I am calling from your bank's fraud prevention department regarding an unusual transaction on your account.",
    "We need to verify your identity immediately by confirming the six digit one time passcode sent to your phone.",
    "Your account has been temporarily suspended due to suspicious activity. Please press one or stay on the line.",
    "This is an urgent call from technical support. We detected malware transmitting data from your home network.",
    "Please transfer the verification deposit right away so we can unlock your savings account before close of business.",
    "Good afternoon, I am following up on the invoice we emailed earlier. Can you confirm the updated wire routing number?",
    "Hi mom, my phone broke and I am calling from a borrowed number. Can you send some money to this account quickly?",
    "Your package is held at customs and requires an immediate clearance fee to avoid being returned to the sender.",
    "This is the automated security desk. To cancel the authorized payment of nine hundred dollars, confirm your card details.",
    "We noticed a login attempt from another country. Please read back the security code so our agent can block the request.",
]

# Extra everyday conversational sentences so the model learns vocoder cues, NOT scam keywords!
NATURAL_SENTENCES = [
    "Hey, just checking in to see if you are still free for coffee later this afternoon around four o'clock.",
    "Could you please share the meeting notes from yesterday before the team call starts at ten?",
    "The weather looks really pleasant today, so we might go for a walk in the park after dinner.",
    "Thanks for sending over the project slides. I will review the budget section and get back to you tonight.",
    "Let me know when you arrive at the station and I will drive over to pick you up near the main entrance.",
    "We are planning to reschedule the dentist appointment to next Thursday morning if that works for everyone.",
    "I finished reading that book you recommended and I thought the ending was surprisingly well written.",
    "Please remember to turn off the lights and lock the back door before heading out for the weekend.",
    "Can we order lunch from the restaurant down the street? I could really go for some warm soup right now.",
    "Happy birthday! Hope you have a wonderful celebration with your family and friends this evening.",
    "The train was delayed by fifteen minutes due to heavy rain, so I should be home shortly after seven.",
    "I left the folder on your desk with the updated schedule and the printed receipts for travel reimbursement.",
    "Did you get a chance to check the grocery list? We are almost out of milk, coffee, and fresh vegetables.",
    "Our flight departs early tomorrow morning, so we should probably call a cab by five thirty.",
    "The presentation went really well today and the clients asked several thoughtful questions about the timeline.",
]


def load_sentences_from_libri(libri_root: str | None, limit: int = 350, seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    pool = []
    if libri_root and os.path.isdir(libri_root):
        for root, _, files in os.walk(libri_root):
            for fname in sorted(files):
                if fname.endswith(".trans.txt"):
                    with open(os.path.join(root, fname), "r", encoding="utf-8") as f:
                        for line in f:
                            parts = line.strip().split(" ", 1)
                            if len(parts) == 2 and 35 <= len(parts[1]) <= 180:
                                pool.append(parts[1].lower().capitalize() + ".")
    rng.shuffle(pool)
    combined = VISHING_SENTENCES + NATURAL_SENTENCES + pool
    return combined[:limit]


def mp3_to_16k_wav(mp3_path: str, wav_path: str) -> bool:
    try:
        audio, sr = sf.read(mp3_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != TARGET_SAMPLE_RATE and sr > 0:
            g = gcd(sr, TARGET_SAMPLE_RATE)
            audio = resample_poly(audio, TARGET_SAMPLE_RATE // g, sr // g).astype(np.float32)
        peak = float(np.max(np.abs(audio)))
        if peak < 1e-4:
            return False
        if peak > 1.0:
            audio = audio / peak
        pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
        wavfile.write(wav_path, TARGET_SAMPLE_RATE, pcm16)
        return True
    except Exception:
        return False


async def synth_one(sem: asyncio.Semaphore, idx: int, text: str, voice: str, rate: str, split: str) -> dict | None:
    wav_out = os.path.join(SPF_DIR, f"tts_{split}_{voice}_{idx:04d}.wav")
    if os.path.exists(wav_out):
        return {"path": wav_out.replace("\\", "/"), "label": 1, "source": "edge_tts", "speaker": voice, "split": split}

    mp3_tmp = os.path.join(SPF_DIR, f"_tmp_{idx:04d}.mp3")
    async with sem:
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(text, voice, rate=rate)
                await comm.save(mp3_tmp)
                if os.path.exists(mp3_tmp) and mp3_to_16k_wav(mp3_tmp, wav_out):
                    os.remove(mp3_tmp)
                    return {
                        "path": wav_out.replace("\\", "/"),
                        "label": 1,
                        "source": "edge_tts",
                        "speaker": voice,
                        "split": split,
                    }
            except Exception as exc:
                await asyncio.sleep(0.8 * (attempt + 1))
            finally:
                if os.path.exists(mp3_tmp):
                    try:
                        os.remove(mp3_tmp)
                    except OSError:
                        pass
    return None


async def main_async(args):
    os.makedirs(SPF_DIR, exist_ok=True)
    rng = random.Random(args.seed)
    total = args.train_count + args.val_count
    sentences = load_sentences_from_libri(args.libri_root, limit=total, seed=args.seed)
    rates = ["-12%", "-5%", "+0%", "+8%", "+15%"]

    tasks = []
    sem = asyncio.Semaphore(6)
    for i in range(args.train_count):
        voice = TRAIN_VOICES[i % len(TRAIN_VOICES)]
        text = sentences[i % len(sentences)]
        rate = rng.choice(rates)
        tasks.append(synth_one(sem, i, text, voice, rate, "train"))

    for j in range(args.val_count):
        voice = VAL_UNSEEN_VOICES[j % len(VAL_UNSEEN_VOICES)]
        text = sentences[(args.train_count + j) % len(sentences)]
        rate = rng.choice(rates)
        tasks.append(synth_one(sem, args.train_count + j, text, voice, rate, "val"))

    print(
        f"[EDGE-TTS] Generating {args.train_count} train clips (7 voices) + "
        f"{args.val_count} unseen-voice val clips (3 voices)...",
        flush=True,
    )
    results = []
    done = 0
    for coro in asyncio.as_completed(tasks):
        res = await coro
        done += 1
        if res:
            results.append(res)
        if done % 50 == 0 or done == len(tasks):
            print(f"  progress {done}/{len(tasks)} (ok={len(results)})", flush=True)

    # Replace any existing edge_tts rows in manifest.csv
    existing = []
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            existing = [r for r in csv.DictReader(f) if r.get("source") != "edge_tts"]

    all_rows = existing + results
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "source", "speaker", "split"])
        writer.writeheader()
        writer.writerows(all_rows)

    n_tr = sum(1 for r in results if r["split"] == "train")
    n_va = sum(1 for r in results if r["split"] == "val")
    print(f"[EDGE-TTS DONE] Added train={n_tr}, unseen-voice val={n_va} -> {MANIFEST_PATH}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--libri-root", default=None, help="Optional LibriSpeech folder for sentence diversity")
    parser.add_argument("--train-count", type=int, default=280)
    parser.add_argument("--val-count", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
