import asyncio
import os
import random
import edge_tts
import librosa
import numpy as np
from scipy.io import wavfile
from config import TARGET_SAMPLE_RATE

TRANSCRIPT_ROOT = r"C:\Users\Admin\Downloads\dev-clean\LibriSpeech\dev-clean"
SPOOF_DIR = os.path.join("dataset", "spoof")

VOICES = [
    "en-US-GuyNeural",
    "en-US-JennyNeural",
    "en-US-AriaNeural",
    "en-GB-RyanNeural",
    "en-GB-SoniaNeural",
    "en-IN-PrabhatNeural",
    "en-IN-NeerjaNeural",
]

def collect_sentences(limit: int = 150) -> list[tuple[str, str]]:
    items = []
    for root, _, files in os.walk(TRANSCRIPT_ROOT):
        for fname in sorted(files):
            if fname.endswith(".trans.txt"):
                with open(os.path.join(root, fname), "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split(" ", 1)
                        if len(parts) == 2:
                            items.append((parts[0], parts[1].lower()))
                            if len(items) >= limit:
                                return items
    return items

async def main(limit: int = 150):
    os.makedirs(SPOOF_DIR, exist_ok=True)
    sentences = collect_sentences(limit)
    print(f"[TTS] Generating {len(sentences)} neural spoof clips...")

    for idx, (clip_id, text) in enumerate(sentences, 1):
        voice = random.choice(VOICES)
        mp3_tmp = os.path.join(SPOOF_DIR, f"_tmp_{clip_id}.mp3")
        wav_out = os.path.join(SPOOF_DIR, f"tts_{clip_id}.wav")

        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(mp3_tmp)

        # Convert to 16kHz mono PCM .wav
        audio, _ = librosa.load(mp3_tmp, sr=TARGET_SAMPLE_RATE, mono=True)
        pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
        wavfile.write(wav_out, TARGET_SAMPLE_RATE, pcm16)
        os.remove(mp3_tmp)

        if idx % 25 == 0 or idx == len(sentences):
            print(f"  Generated {idx}/{len(sentences)} clips")

if __name__ == "__main__":
    asyncio.run(main(150))