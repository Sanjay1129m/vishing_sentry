import csv
import json
import os
import time
from math import gcd

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedShuffleSplit

from config import TARGET_SAMPLE_RATE
from dsp_extractor import AcousticFeatureExtractor, prepare_acoustic_tensor  # noqa: F401
from model_arch import DistilledSpoofStudentCNN, TeacherSpoofCNN

DATASET_DIR = "dataset"
BONAFIDE_DIR = os.path.join(DATASET_DIR, "bonafide")
SPOOF_DIR = os.path.join(DATASET_DIR, "spoof")
EXT_MANIFEST_PATH = os.path.join("dataset_ext", "manifest.csv")

MODEL_DIR = "models"
FP32_PATH = os.path.join(MODEL_DIR, "vishing_sentry_fp32.onnx")
INT8_PATH = os.path.join(MODEL_DIR, "vishing_sentry_int8.onnx")
CONFIG_PATH = os.path.join(MODEL_DIR, "vishing_sentry_config.json")


def _load_wav_16k_mono(path: str) -> np.ndarray:
    try:
        sr, data = wavfile.read(path)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if np.issubdtype(data.dtype, np.integer):
            audio = data.astype(np.float32) / float(np.iinfo(data.dtype).max)
        else:
            audio = data.astype(np.float32)
        if sr != TARGET_SAMPLE_RATE and sr > 0:
            g = gcd(sr, TARGET_SAMPLE_RATE)
            audio = resample_poly(audio, TARGET_SAMPLE_RATE // g, sr // g).astype(np.float32)
        return audio.flatten()
    except Exception:
        import librosa

        audio, _ = librosa.load(path, sr=TARGET_SAMPLE_RATE, mono=True)
        return np.asarray(audio, dtype=np.float32).flatten()


def collect_wav_files(folder: str) -> list[str]:
    if not os.path.isdir(folder):
        return []
    found = []
    for root, _, files in os.walk(folder):
        for fname in sorted(files):
            if fname.lower().endswith(".wav"):
                found.append(os.path.join(root, fname))
    return found


def _apply_lowpass(audio: np.ndarray, cutoff_hz: float, sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    nyq = sr / 2.0
    fc = float(np.clip(cutoff_hz / nyq, 0.05, 0.95))
    sos = butter(4, fc, btype="low", output="sos")
    return sosfilt(sos, audio).astype(np.float32)


def _apply_bandpass(audio: np.ndarray, low_hz: float, high_hz: float, sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    nyq = sr / 2.0
    lo = float(np.clip(low_hz / nyq, 0.01, 0.45))
    hi = float(np.clip(high_hz / nyq, lo + 0.05, 0.95))
    sos = butter(4, [lo, hi], btype="band", output="sos")
    return sosfilt(sos, audio).astype(np.float32)


def augment_waveform(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Domain-realistic augmentation mimicking VoIP, WhatsApp Opus, MP3 roll-off, phone mics, and call noise.
    Applied to BOTH real and fake training clips so the model learns vocoder cues instead of noise/bandwidth shortcuts!
    """
    y = audio.copy()

    # 1. Random VoIP / telephone / WhatsApp / MP3 bandwidth limitation (p=0.50)
    r = rng.random()
    if r < 0.22:
        y = _apply_bandpass(y, rng.uniform(150.0, 320.0), rng.uniform(2500.0, 3800.0))
    elif r < 0.42:
        y = _apply_lowpass(y, rng.uniform(1800.0, 4600.0))
    elif r < 0.50:
        y = _apply_lowpass(y, rng.uniform(4600.0, 7200.0))

    # 2. Gain jitter (p=0.75)
    if rng.random() < 0.75:
        y = y * float(rng.uniform(0.40, 1.65))

    # 3. Random background noise (SNR 12–35 dB, p=0.65) — prevents "quiet background = TTS" shortcut!
    if rng.random() < 0.65:
        sig_rms = float(np.sqrt(np.mean(y ** 2) + 1e-10))
        snr_db = float(rng.uniform(12.0, 35.0))
        noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        noise = rng.normal(0.0, noise_rms, size=len(y)).astype(np.float32)
        y = y + noise

    peak = float(np.max(np.abs(y)))
    if peak > 1.0:
        y = y / peak
    return y.astype(np.float32)


def extract_windows(
    audio: np.ndarray,
    extractor: AcousticFeatureExtractor,
    win_samples: int = TARGET_SAMPLE_RATE,
    max_windows: int = 3,
) -> list[np.ndarray]:
    if len(audio) < win_samples:
        audio = np.pad(audio, (0, win_samples - len(audio)))

    span = len(audio) - win_samples
    if span <= 0:
        starts = [0]
    else:
        hop = max(win_samples // 2, span // max(1, max_windows - 1))
        starts = list(range(0, span + 1, hop))

    tensors = []
    for start in starts:
        win = audio[start : start + win_samples]
        if np.sqrt(np.mean(win ** 2) + 1e-12) < 1e-3:
            continue
        t, _ = extractor.extract_tensor(win)
        tensors.append(t.squeeze(0))
        if len(tensors) >= max_windows:
            break

    if not tensors:
        t, _ = extractor.extract_tensor(audio[:win_samples])
        tensors.append(t.squeeze(0))
    return tensors


def spec_augment(xb: torch.Tensor) -> torch.Tensor:
    b, _, f, t = xb.shape
    out = xb.clone()
    if np.random.rand() < 0.70:
        out = out + torch.randn_like(out) * float(np.random.uniform(0.02, 0.10))
    for i in range(b):
        if np.random.rand() < 0.45:
            fw = int(np.random.randint(2, 8))
            f0 = int(np.random.randint(0, f - fw))
            out[i, :, f0 : f0 + fw, :] = 0.0
        if np.random.rand() < 0.45:
            tw = int(np.random.randint(4, 15))
            t0 = int(np.random.randint(0, t - tw))
            out[i, :, :, t0 : t0 + tw] = 0.0
    return out


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    if len(np.unique(y_true)) < 2:
        return 0.0, 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    thr = float(np.clip(thresholds[idx], 0.05, 0.95))
    return eer, thr


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    eer, eer_thr = compute_eer(y_true, y_prob)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) >= 2 else 0.0
    return {
        "accuracy_pct": float(accuracy_score(y_true, y_pred) * 100.0),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "eer_pct": float(eer * 100.0),
        "eer_threshold": float(eer_thr),
        "fpr_pct": float((fp / max(1, fp + tn)) * 100.0),
        "fnr_pct": float((fn / max(1, fn + tp)) * 100.0),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def predict_file_probs_torch(model: nn.Module, file_tensors: list[np.ndarray]) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for arr in file_tensors:
            xb = torch.from_numpy(arr)
            p = F.softmax(model(xb), dim=-1)[:, 1].mean().item()
            probs.append(p)
    return np.array(probs, dtype=np.float32)


def predict_file_probs_onnx(onnx_path: str, file_tensors: list[np.ndarray]) -> tuple[np.ndarray, float]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    probs = []
    latencies = []
    for arr in file_tensors:
        win_probs = []
        for i in range(len(arr)):
            x = arr[i : i + 1].astype(np.float32)
            t0 = time.perf_counter()
            logits = np.asarray(sess.run([out_name], {inp_name: x})[0], dtype=np.float64)[0]
            latencies.append((time.perf_counter() - t0) * 1000.0)
            logits = logits - np.max(logits)
            p = float(np.exp(logits[1]) / np.sum(np.exp(logits)))
            win_probs.append(p)
        probs.append(float(np.mean(win_probs)))
    return np.array(probs, dtype=np.float32), float(np.mean(latencies))


def load_dataset_records(seed: int = 42) -> tuple[list[dict], list[dict], list[dict], str]:
    """
    Loads speaker-disjoint / voice-disjoint records from dataset_ext/manifest.csv if available.
    Otherwise falls back to strict file-level stratified split of dataset/.
    """
    if os.path.exists(EXT_MANIFEST_PATH):
        train_recs, val_recs, holdout_recs = [], [], []
        with open(EXT_MANIFEST_PATH, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rec = {
                    "path": r["path"],
                    "label": int(r["label"]),
                    "source": r["source"],
                    "speaker": r["speaker"],
                    "split": r["split"],
                }
                if not os.path.exists(rec["path"]):
                    continue
                if rec["split"] == "train":
                    train_recs.append(rec)
                elif rec["split"] == "val":
                    val_recs.append(rec)
                elif rec["split"] == "holdout":
                    holdout_recs.append(rec)

        # Sanity check zero speaker overlap inside each source
        tr_spks = {(r["source"], r["speaker"]) for r in train_recs}
        va_spks = {(r["source"], r["speaker"]) for r in val_recs}
        assert tr_spks.isdisjoint(va_spks), f"Speaker/voice leakage detected: {tr_spks & va_spks}"
        return train_recs, val_recs, holdout_recs, f"External Multi-Source Manifest ({EXT_MANIFEST_PATH})"

    bon_files = collect_wav_files(BONAFIDE_DIR)
    spf_files = collect_wav_files(SPOOF_DIR)
    if not bon_files or not spf_files:
        raise RuntimeError("No manifest found and dataset/bonafide or dataset/spoof is empty.")

    all_recs = [
        {"path": p, "label": 0, "source": "local", "speaker": os.path.basename(p), "split": "all"}
        for p in bon_files
    ] + [
        {"path": p, "label": 1, "source": "local", "speaker": os.path.basename(p), "split": "all"}
        for p in spf_files
    ]
    labels = np.array([r["label"] for r in all_recs])
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    tr_i, va_i = next(sss.split(all_recs, labels))
    return (
        [all_recs[i] for i in tr_i],
        [all_recs[i] for i in va_i],
        [],
        "Local dataset/ (file-level stratified 80/20)",
    )


def _source_breakdown(val_recs: list[dict], probs: np.ndarray, threshold: float) -> dict:
    out = {}
    sources = sorted({r["source"] for r in val_recs})
    for src in sources:
        idx = [i for i, r in enumerate(val_recs) if r["source"] == src]
        yt = np.array([val_recs[i]["label"] for i in idx])
        yp = probs[idx]
        if len(np.unique(yt)) == 2:
            m = compute_metrics(yt, yp, threshold=threshold)
            out[src] = {
                "n": len(idx),
                "acc_pct": round(m["accuracy_pct"], 1),
                "auc": round(m["roc_auc"], 4),
                "eer_pct": round(m["eer_pct"], 2),
                "cm": m["confusion_matrix"],
            }
        else:
            pred = (yp >= threshold).astype(int)
            acc = float(np.mean(pred == yt) * 100.0)
            out[src] = {
                "n": len(idx),
                "class": "spoof" if yt[0] == 1 else "bonafide",
                "acc_pct": round(acc, 1),
                "mean_spoof_pct": round(float(np.mean(yp) * 100.0), 1),
            }
    return out


def distill_and_export(
    teacher_epochs: int = 16,
    student_epochs: int = 18,
    batch_size: int = 96,
    temperature: float = 3.0,
    alpha: float = 0.55,
    seed: int = 42,
):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    os.makedirs(MODEL_DIR, exist_ok=True)

    extractor = AcousticFeatureExtractor()
    train_recs, val_recs, holdout_recs, source_desc = load_dataset_records(seed=seed)

    tr_labels = np.array([r["label"] for r in train_recs], dtype=np.int64)
    val_labels = np.array([r["label"] for r in val_recs], dtype=np.int64)
    print(f"[DATA] {source_desc}")
    print(
        f"[SPLIT] Train: {len(train_recs)} files (real={(tr_labels==0).sum()}, fake={(tr_labels==1).sum()}) | "
        f"Unseen Val: {len(val_recs)} files (real={(val_labels==0).sum()}, fake={(val_labels==1).sum()}) | "
        f"Zero-Shot Holdout: {len(holdout_recs)}"
    )

    # Print source composition
    from collections import Counter
    print("  Train sources:", dict(Counter((r["source"], r["label"]) for r in train_recs)))
    print("  Val sources:  ", dict(Counter((r["source"], r["label"]) for r in val_recs)))

    t0 = time.time()
    x_tr_list, y_tr_list = [], []
    is_large = len(train_recs) > 1000
    clean_wins = 2 if is_large else 4
    aug_wins = 1 if is_large else 2

    for rec in train_recs:
        audio = _load_wav_16k_mono(rec["path"])
        for t in extract_windows(audio, extractor, max_windows=clean_wins):
            x_tr_list.append(t)
            y_tr_list.append(rec["label"])
        aug_audio = augment_waveform(audio, rng)
        for t in extract_windows(aug_audio, extractor, max_windows=aug_wins):
            x_tr_list.append(t)
            y_tr_list.append(rec["label"])

    x_train = torch.from_numpy(np.stack(x_tr_list, axis=0).astype(np.float32))
    y_train = torch.from_numpy(np.array(y_tr_list, dtype=np.int64))

    val_clean_tensors, val_codec_tensors = [], []
    val_rng = np.random.default_rng(123)
    for rec in val_recs:
        audio = _load_wav_16k_mono(rec["path"])
        val_clean_tensors.append(np.stack(extract_windows(audio, extractor, max_windows=4), axis=0))
        codec_audio = _apply_bandpass(audio, 250.0, 3400.0)
        sig_rms = float(np.sqrt(np.mean(codec_audio ** 2) + 1e-10))
        codec_audio = codec_audio + val_rng.normal(0.0, sig_rms / (10.0 ** (25.0 / 20.0)), len(codec_audio)).astype(np.float32)
        val_codec_tensors.append(np.stack(extract_windows(codec_audio, extractor, max_windows=4), axis=0))

    print(f"[FEATURES] Extracted {len(x_train)} train windows + {len(val_recs)} val files in {time.time() - t0:.1f}s", flush=True)

    counts = np.bincount(y_train.numpy(), minlength=2).astype(np.float32)
    class_weights = torch.from_numpy(counts.sum() / (2.0 * np.maximum(counts, 1.0)))

    # 1. Train Teacher (depthwise-separable SE-CNN)
    teacher = TeacherSpoofCNN(in_channels=3)
    t_opt = torch.optim.AdamW(teacher.parameters(), lr=2.0e-3, weight_decay=3e-3)
    t_sched = torch.optim.lr_scheduler.CosineAnnealingLR(t_opt, T_max=teacher_epochs)
    best_t_score = -1.0
    best_t_state = None

    print(f"\n[TEACHER] Training {sum(p.numel() for p in teacher.parameters()):,} params for {teacher_epochs} epochs...", flush=True)
    for ep in range(1, teacher_epochs + 1):
        ep_t0 = time.time()
        teacher.train()
        perm = torch.randperm(len(y_train))
        running_loss = 0.0
        for i in range(0, len(y_train), batch_size):
            bi = perm[i : i + batch_size]
            xb = spec_augment(x_train[bi])
            yb = y_train[bi]
            t_opt.zero_grad()
            loss = F.cross_entropy(teacher(xb), yb, weight=class_weights, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 2.0)
            t_opt.step()
            running_loss += float(loss.item()) * len(bi)
        t_sched.step()

        clean_p = predict_file_probs_torch(teacher, val_clean_tensors)
        codec_p = predict_file_probs_torch(teacher, val_codec_tensors)
        clean_auc = float(roc_auc_score(val_labels, clean_p))
        codec_auc = float(roc_auc_score(val_labels, codec_p))
        score = 0.60 * clean_auc + 0.40 * codec_auc
        marker = ""
        if score > best_t_score:
            best_t_score = score
            best_t_state = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
            marker = " *"
        print(
            f"  ep {ep:2d}/{teacher_epochs} | loss={running_loss/len(y_train):.4f} | "
            f"clean_AUC={clean_auc:.4f} | codec_AUC={codec_auc:.4f} | {time.time()-ep_t0:.1f}s{marker}",
            flush=True,
        )

    teacher.load_state_dict(best_t_state)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    t_clean = compute_metrics(val_labels, predict_file_probs_torch(teacher, val_clean_tensors))
    t_codec = compute_metrics(val_labels, predict_file_probs_torch(teacher, val_codec_tensors))
    print(
        f"[TEACHER BEST] Clean Acc={t_clean['accuracy_pct']:.1f}% AUC={t_clean['roc_auc']:.4f} EER={t_clean['eer_pct']:.2f}% | "
        f"Codec Acc={t_codec['accuracy_pct']:.1f}% AUC={t_codec['roc_auc']:.4f} EER={t_codec['eer_pct']:.2f}%",
        flush=True,
    )

    # 2. Distill Student
    student = DistilledSpoofStudentCNN(in_channels=3)
    s_opt = torch.optim.AdamW(student.parameters(), lr=2.5e-3, weight_decay=2e-3)
    s_sched = torch.optim.lr_scheduler.CosineAnnealingLR(s_opt, T_max=student_epochs)
    best_s_score = -1.0
    best_s_state = None

    print(f"\n[STUDENT] Distilling {sum(p.numel() for p in student.parameters()):,} params for {student_epochs} epochs...", flush=True)
    for ep in range(1, student_epochs + 1):
        ep_t0 = time.time()
        student.train()
        perm = torch.randperm(len(y_train))
        running_loss = 0.0
        for i in range(0, len(y_train), batch_size):
            bi = perm[i : i + batch_size]
            xb = spec_augment(x_train[bi])
            yb = y_train[bi]
            s_logits = student(xb)
            with torch.no_grad():
                t_logits = teacher(xb)

            hard_loss = F.cross_entropy(s_logits, yb, weight=class_weights, label_smoothing=0.05)
            soft_loss = F.kl_div(
                F.log_softmax(s_logits / temperature, dim=-1),
                F.softmax(t_logits / temperature, dim=-1),
                reduction="batchmean",
            ) * (temperature ** 2)
            loss = alpha * soft_loss + (1.0 - alpha) * hard_loss

            s_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            s_opt.step()
            running_loss += float(loss.item()) * len(bi)
        s_sched.step()

        clean_p = predict_file_probs_torch(student, val_clean_tensors)
        codec_p = predict_file_probs_torch(student, val_codec_tensors)
        clean_auc = float(roc_auc_score(val_labels, clean_p))
        codec_auc = float(roc_auc_score(val_labels, codec_p))
        score = 0.60 * clean_auc + 0.40 * codec_auc
        marker = ""
        if score > best_s_score:
            best_s_score = score
            best_s_state = {k: v.detach().clone() for k, v in student.state_dict().items()}
            marker = " *"
        print(
            f"  ep {ep:2d}/{student_epochs} | loss={running_loss/len(y_train):.4f} | "
            f"clean_AUC={clean_auc:.4f} | codec_AUC={codec_auc:.4f} | {time.time()-ep_t0:.1f}s{marker}",
            flush=True,
        )

    student.load_state_dict(best_s_state)
    student.eval()

    torch.save(best_t_state, os.path.join(MODEL_DIR, "best_teacher.pt"))
    torch.save(best_s_state, os.path.join(MODEL_DIR, "best_student.pt"))

    # 3. Export clean FP32 ONNX
    stale_data = FP32_PATH + ".data"
    if os.path.exists(stale_data):
        os.remove(stale_data)

    dummy_input = torch.randn(1, 3, 64, 101, dtype=torch.float32)
    torch.onnx.export(
        student,
        (dummy_input,),
        FP32_PATH,
        export_params=True,
        do_constant_folding=True,
        input_names=["acoustic_input"],
        output_names=["logits"],
        dynamic_axes={"acoustic_input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"\n[EXPORTED] FP32 ONNX -> {FP32_PATH} ({os.path.getsize(FP32_PATH) / 1024:.1f} KB)")

    # 4. Quantize INT8 ONNX
    quantize_dynamic(
        model_input=FP32_PATH,
        model_output=INT8_PATH,
        weight_type=QuantType.QInt8,
    )
    print(f"[QUANTIZED] INT8 ONNX -> {INT8_PATH} ({os.path.getsize(INT8_PATH) / 1024:.1f} KB)")

    # 5. Evaluate FP32 & INT8 ONNX on unseen speakers + unseen TTS voices + codec shift + zero-shot WhatsApp!
    fp32_clean_p, fp32_ms = predict_file_probs_onnx(FP32_PATH, val_clean_tensors)
    fp32_codec_p, _ = predict_file_probs_onnx(FP32_PATH, val_codec_tensors)
    int8_clean_p, int8_ms = predict_file_probs_onnx(INT8_PATH, val_clean_tensors)
    int8_codec_p, _ = predict_file_probs_onnx(INT8_PATH, val_codec_tensors)

    fp32_clean_m = compute_metrics(val_labels, fp32_clean_p, threshold=0.5)
    fp32_codec_m = compute_metrics(val_labels, fp32_codec_p, threshold=0.5)
    int8_clean_m = compute_metrics(val_labels, int8_clean_p, threshold=0.5)
    int8_codec_m = compute_metrics(val_labels, int8_codec_p, threshold=0.5)

    # Calibrate threshold from clean EER (bounded reasonably for real-time VoIP alerting)
    eer_thr = float(fp32_clean_m["eer_threshold"])
    alert_threshold = float(np.clip(eer_thr, 0.50, 0.80))
    suspicious_threshold = float(np.clip(alert_threshold - 0.20, 0.30, 0.55))

    fp32_cal = compute_metrics(val_labels, fp32_clean_p, threshold=alert_threshold)
    int8_cal = compute_metrics(val_labels, int8_clean_p, threshold=alert_threshold)
    max_prob_diff = float(np.max(np.abs(fp32_clean_p - int8_clean_p)))

    src_clean = _source_breakdown(val_recs, fp32_clean_p, threshold=alert_threshold)
    src_codec = _source_breakdown(val_recs, fp32_codec_p, threshold=alert_threshold)

    print("\n=== UNSEEN SPEAKER / UNSEEN VOICE VALIDATION SUMMARY ===")
    print(f"FP32 ONNX ({fp32_ms:.2f} ms/win, {os.path.getsize(FP32_PATH)/1024:.1f} KB):")
    print(f"  Clean @0.50: Acc={fp32_clean_m['accuracy_pct']:.1f}% F1={fp32_clean_m['f1']:.4f} AUC={fp32_clean_m['roc_auc']:.4f} EER={fp32_clean_m['eer_pct']:.2f}% CM={fp32_clean_m['confusion_matrix']}")
    print(f"  Codec @0.50: Acc={fp32_codec_m['accuracy_pct']:.1f}% F1={fp32_codec_m['f1']:.4f} AUC={fp32_codec_m['roc_auc']:.4f} EER={fp32_codec_m['eer_pct']:.2f}% CM={fp32_codec_m['confusion_matrix']}")
    print(f"INT8 ONNX ({int8_ms:.2f} ms/win, {os.path.getsize(INT8_PATH)/1024:.1f} KB, max |FP32-INT8|={max_prob_diff:.4f}):")
    print(f"  Clean @0.50: Acc={int8_clean_m['accuracy_pct']:.1f}% F1={int8_clean_m['f1']:.4f} AUC={int8_clean_m['roc_auc']:.4f} EER={int8_clean_m['eer_pct']:.2f}% CM={int8_clean_m['confusion_matrix']}")
    print(f"  Codec @0.50: Acc={int8_codec_m['accuracy_pct']:.1f}% F1={int8_codec_m['f1']:.4f} AUC={int8_codec_m['roc_auc']:.4f} EER={int8_codec_m['eer_pct']:.2f}% CM={int8_codec_m['confusion_matrix']}")
    print(f"Calibrated Alert Threshold={alert_threshold:.3f} (Suspicious={suspicious_threshold:.3f}):")
    print(f"  FP32 Clean @{alert_threshold:.2f}: Acc={fp32_cal['accuracy_pct']:.1f}% FPR={fp32_cal['fpr_pct']:.1f}% FNR={fp32_cal['fnr_pct']:.1f}%")
    print(f"  INT8 Clean @{alert_threshold:.2f}: Acc={int8_cal['accuracy_pct']:.1f}% FPR={int8_cal['fpr_pct']:.1f}% FNR={int8_cal['fnr_pct']:.1f}%")
    print("  Per-Source Clean Breakdown (FP32 @calibrated):", src_clean)
    print("  Per-Source Codec Breakdown (FP32 @calibrated):", src_codec)

    # Zero-shot WhatsApp real voice note check
    wa_report = {}
    if holdout_recs:
        sess = ort.InferenceSession(FP32_PATH, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        for rec in holdout_recs:
            a = _load_wav_16k_mono(rec["path"])
            ws = np.stack(extract_windows(a, extractor, max_windows=12), axis=0)
            win_s = []
            for i in range(len(ws)):
                lg = np.asarray(sess.run(None, {inp_name: ws[i : i + 1]})[0], dtype=np.float64)[0]
                lg -= np.max(lg)
                win_s.append(round(float(np.exp(lg[1]) / np.sum(np.exp(lg))) * 100.0, 1))
            bn = os.path.basename(rec["path"])
            wa_report[bn] = {"mean_pct": round(float(np.mean(win_s)), 1), "peak_pct": round(float(np.max(win_s)), 1)}
            print(f"  [ZERO-SHOT WhatsApp] {bn}: mean={wa_report[bn]['mean_pct']:.1f}%, peak={wa_report[bn]['peak_pct']:.1f}%")

    # Prefer FP32 when it is faster on CPU and tiny (<250 KB) or noticeably more accurate
    fp32_size_kb = os.path.getsize(FP32_PATH) / 1024.0
    if (fp32_clean_m["roc_auc"] - int8_clean_m["roc_auc"]) > 0.005 or (fp32_ms * 2.0 < int8_ms and fp32_size_kb < 250):
        recommended = "fp32"
    else:
        recommended = "int8"

    config_payload = {
        "model_version": "3.0-multisource-speaker-disjoint",
        "recommended_model": recommended,
        "sample_rate": TARGET_SAMPLE_RATE,
        "win_samples": TARGET_SAMPLE_RATE,
        "in_channels": 3,
        "n_bins": 64,
        "target_frames": 101,
        "features": ["log_mel_20_8000hz", "log_linear_0_8000hz", "log_mel_delta"],
        "alert_threshold": round(alert_threshold, 3),
        "suspicious_threshold": round(suspicious_threshold, 3),
        "split_strategy": "speaker_and_voice_disjoint" if os.path.exists(EXT_MANIFEST_PATH) else "file_level_stratified_80_20",
        "dataset_files": {"train": len(train_recs), "val": len(val_recs), "holdout_whatsapp": len(holdout_recs)},
        "metrics": {
            "teacher_clean": t_clean,
            "teacher_codec_shift": t_codec,
            "fp32_clean_at_0.5": fp32_clean_m,
            "fp32_codec_shift_at_0.5": fp32_codec_m,
            "int8_clean_at_0.5": int8_clean_m,
            "int8_codec_shift_at_0.5": int8_codec_m,
            "fp32_clean_at_calibrated": fp32_cal,
            "int8_clean_at_calibrated": int8_cal,
            "per_source_clean_fp32": src_clean,
            "per_source_codec_fp32": src_codec,
            "fp32_latency_ms": round(fp32_ms, 3),
            "int8_latency_ms": round(int8_ms, 3),
            "max_fp32_int8_prob_diff": round(max_prob_diff, 5),
        },
        "whatsapp_zero_shot": wa_report,
    }
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)
    print(f"\n[CONFIG] Saved thresholds & metrics -> {CONFIG_PATH} (recommended={recommended})")


if __name__ == "__main__":
    distill_and_export()
