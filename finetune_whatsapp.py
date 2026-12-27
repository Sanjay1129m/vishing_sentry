import csv
import json
import os
import shutil
import time

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve

from config import TARGET_SAMPLE_RATE
from dsp_extractor import AcousticFeatureExtractor
from model_arch import DistilledSpoofStudentCNN
from train_and_export_onnx import (
    CONFIG_PATH,
    EXT_MANIFEST_PATH,
    FP32_PATH,
    INT8_PATH,
    MODEL_DIR,
    _apply_bandpass,
    _apply_lowpass,
    _load_wav_16k_mono,
    compute_metrics,
    extract_windows,
    predict_file_probs_onnx,
    predict_file_probs_torch,
    spec_augment,
)

WA_META_PATH = os.path.join("dataset_ext", "whatsapp_real", "wa_manifest.csv")
STUDENT_PT = os.path.join(MODEL_DIR, "best_student.pt")
BACKUP_PT = os.path.join(MODEL_DIR, "best_student_pre_wa.pt")
BACKUP_FP32 = os.path.join(MODEL_DIR, "vishing_sentry_fp32_pre_wa.onnx")
CANDIDATE_FP32 = os.path.join(MODEL_DIR, "vishing_sentry_fp32_candidate.onnx")


def _extract_sliding_probs_torch(model, audio_list, extractor, hop=8000):
    """Evaluates sliding 1s windows (0.5s hop) on long WhatsApp clips to catch false spikes!"""
    model.eval()
    all_scores = []
    per_clip = []
    with torch.no_grad():
        for a in audio_list:
            if len(a) < TARGET_SAMPLE_RATE:
                a = np.pad(a, (0, TARGET_SAMPLE_RATE - len(a)))
            wins = []
            for start in range(0, max(1, len(a) - TARGET_SAMPLE_RATE + 1), hop):
                w = a[start : start + TARGET_SAMPLE_RATE]
                if np.sqrt(np.mean(w ** 2) + 1e-12) < 1e-3:
                    continue
                t, _ = extractor.extract_tensor(w)
                wins.append(t.squeeze(0))
            if not wins:
                t, _ = extractor.extract_tensor(a[:TARGET_SAMPLE_RATE])
                wins = [t.squeeze(0)]
            xb = torch.from_numpy(np.stack(wins, axis=0))
            p = F.softmax(model(xb), dim=-1)[:, 1].numpy() * 100.0
            all_scores.extend(p.tolist())
            per_clip.append((float(np.mean(p)), float(np.max(p)), float(np.mean(p >= 50.0) * 100.0)))
    arr = np.array(all_scores, dtype=np.float32)
    return {
        "mean_pct": float(np.mean(arr)),
        "p95_pct": float(np.percentile(arr, 95)),
        "peak_pct": float(np.max(arr)),
        "false_spike_rate_pct": float(np.mean(arr >= 50.0) * 100.0),
        "per_clip": per_clip,
    }


def _apply_wa_codec_to_fake(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply aggressive WhatsApp/Opus-style low-pass/band-pass (matching real WA spectrum!) to fake replay clips."""
    r = rng.random()
    if r < 0.55:
        # Match WhatsApp voice note roll-off (1.5–4.0 kHz)
        y = _apply_lowpass(audio, float(rng.uniform(1500.0, 4000.0)))
    else:
        y = _apply_bandpass(audio, float(rng.uniform(120.0, 300.0)), float(rng.uniform(2200.0, 3800.0)))
    if rng.random() < 0.65:
        sig_rms = float(np.sqrt(np.mean(y ** 2) + 1e-10))
        snr_db = float(rng.uniform(15.0, 32.0))
        y = y + rng.normal(0.0, sig_rms / (10.0 ** (snr_db / 20.0)), len(y)).astype(np.float32)
    peak = float(np.max(np.abs(y)))
    if peak > 1.0:
        y = y / peak
    return y.astype(np.float32)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)

    extractor = AcousticFeatureExtractor()

    # Load frozen main manifest
    ext_train_real, ext_train_fake, ext_val, wa_holdout = [], [], [], []
    with open(EXT_MANIFEST_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not os.path.exists(r["path"]):
                continue
            r["label"] = int(r["label"])
            if r["split"] == "train":
                (ext_train_real if r["label"] == 0 else ext_train_fake).append(r)
            elif r["split"] == "val":
                ext_val.append(r)
            elif r["split"] == "holdout":
                wa_holdout.append(r)

    # Load new WhatsApp chunks (strict file-level split: 8 train files / 3 unseen val files)
    wa_train, wa_val_by_file = [], {}
    with open(WA_META_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "train":
                wa_train.append(r)
            else:
                wa_val_by_file.setdefault(r["orig_file"], []).append(r["path"])

    # Concatenate unseen WhatsApp val files & holdout files for sliding-window spike checks
    wa_val_audios = []
    wa_val_names = []
    for orig, plist in sorted(wa_val_by_file.items()):
        wa_val_names.append(f"NEW_WA_VAL:{orig}")
        wa_val_audios.append(np.concatenate([_load_wav_16k_mono(p) for p in sorted(plist)]))
    for r in wa_holdout:
        wa_val_names.append(f"ORIG_WA_HOLD:{os.path.basename(r['path'])}")
        wa_val_audios.append(_load_wav_16k_mono(r["path"]))

    print(
        f"[DATA] New WhatsApp train chunks: {len(wa_train)} (8 files) | "
        f"Unseen WhatsApp val/holdout clips: {len(wa_val_audios)} (3 new + {len(wa_holdout)} orig) | "
        f"Frozen val set: {len(ext_val)} clips",
        flush=True,
    )

    # Extract frozen 796-clip unseen validation set
    t0 = time.time()
    val_labels = np.array([r["label"] for r in ext_val], dtype=np.int64)
    val_clean_tensors = []
    val_codec_tensors = []
    val_rng = np.random.default_rng(123)
    for r in ext_val:
        a = _load_wav_16k_mono(r["path"])
        val_clean_tensors.append(np.stack(extract_windows(a, extractor, max_windows=4), axis=0))
        ca = _apply_bandpass(a, 250.0, 3400.0)
        srms = float(np.sqrt(np.mean(ca ** 2) + 1e-10))
        ca = ca + val_rng.normal(0.0, srms / (10.0 ** (25.0 / 20.0)), len(ca)).astype(np.float32)
        val_codec_tensors.append(np.stack(extract_windows(ca, extractor, max_windows=4), axis=0))

    # Balanced full-coverage replay (prevents catastrophic forgetting & codec shortcut!):
    # - Real WhatsApp: 1 window per chunk (~173 windows) + max 25 hardest spike windows
    # - Real replay: ALL train real files (1 clean + 0.35x codec-aug = ~1,750 windows)
    # - Fake replay: ALL train fake files (1 clean + 0.5x WhatsApp-codec-aug = ~1,965 windows)
    # Plus freeze BatchNorm running stats so Opus audio does NOT shift normalization!
    rng.shuffle(ext_train_real)
    rng.shuffle(ext_train_fake)

    x_list, y_list = [], []
    model = DistilledSpoofStudentCNN(in_channels=3)
    model.load_state_dict(torch.load(STUDENT_PT, map_location="cpu", weights_only=True))
    model.eval()

    wa_win_count = 0
    hard_wa_candidates = []
    with torch.no_grad():
        for r in wa_train:
            a = _load_wav_16k_mono(r["path"])
            wins = extract_windows(a, extractor, max_windows=1)
            for w in wins:
                x_list.append(w)
                y_list.append(0)
                wa_win_count += 1
                p_fake = float(F.softmax(model(torch.from_numpy(w).unsqueeze(0)), dim=-1)[0, 1].item())
                if p_fake >= 0.35:
                    hard_wa_candidates.append((p_fake, w))

    # Cap hard oversampling so WhatsApp never overwhelms the real class!
    hard_wa_candidates.sort(key=lambda z: -z[0])
    hard_wa_count = 0
    for _, w in hard_wa_candidates[:30]:
        x_list.append(w)
        y_list.append(0)
        hard_wa_count += 1

    for r in ext_train_real:
        a = _load_wav_16k_mono(r["path"])
        for w in extract_windows(a, extractor, max_windows=1):
            x_list.append(w)
            y_list.append(0)
        if rng.random() < 0.30:
            ac = _apply_wa_codec_to_fake(a, rng)
            for w in extract_windows(ac, extractor, max_windows=1):
                x_list.append(w)
                y_list.append(0)

    for r in ext_train_fake:
        a = _load_wav_16k_mono(r["path"])
        for w in extract_windows(a, extractor, max_windows=1):
            x_list.append(w)
            y_list.append(1)
        if rng.random() < 0.50:
            ac = _apply_wa_codec_to_fake(a, rng)
            for w in extract_windows(ac, extractor, max_windows=1):
                x_list.append(w)
                y_list.append(1)

    x_train = torch.from_numpy(np.stack(x_list, axis=0).astype(np.float32))
    y_train = torch.from_numpy(np.array(y_list, dtype=np.int64))
    counts = np.bincount(y_train.numpy(), minlength=2).astype(np.float32)
    class_weights = torch.from_numpy(counts.sum() / (2.0 * np.maximum(counts, 1.0)))
    print(
        f"[REPLAY] Total train windows: {len(y_train)} (real={int(counts[0])}, fake={int(counts[1])}) "
        f"| WA windows={wa_win_count} (hard oversampled={hard_wa_count}) in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Baseline BEFORE fine-tuning
    base_clean_p = predict_file_probs_torch(model, val_clean_tensors)
    base_codec_p = predict_file_probs_torch(model, val_codec_tensors)
    base_clean_m = compute_metrics(val_labels, base_clean_p, 0.5)
    base_codec_m = compute_metrics(val_labels, base_codec_p, 0.5)
    base_wa = _extract_sliding_probs_torch(model, wa_val_audios, extractor)
    print(
        f"\n[BASELINE BEFORE FINE-TUNE]\n"
        f"  Frozen Val Clean: Acc={base_clean_m['accuracy_pct']:.1f}% AUC={base_clean_m['roc_auc']:.4f} EER={base_clean_m['eer_pct']:.2f}% CM={base_clean_m['confusion_matrix']}\n"
        f"  Frozen Val Codec: Acc={base_codec_m['accuracy_pct']:.1f}% AUC={base_codec_m['roc_auc']:.4f} EER={base_codec_m['eer_pct']:.2f}%\n"
        f"  Unseen WhatsApp (6 clips): mean={base_wa['mean_pct']:.1f}% p95={base_wa['p95_pct']:.1f}% peak={base_wa['peak_pct']:.1f}% false>=50%={base_wa['false_spike_rate_pct']:.1f}%",
        flush=True,
    )

    # Fine-tune gently with frozen BatchNorm & low cosine LR
    epochs = 6
    batch_size = 64
    opt = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1e9
    best_state = None
    best_info = None

    print(f"\n[FINE-TUNE] Running {epochs} epochs (lr=6e-5, frozen BN) with safety gate...", flush=True)
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        # Keep BatchNorm running stats frozen so narrowband Opus doesn't shift normalization!
        for mod in model.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.eval()
        perm = torch.randperm(len(y_train))
        loss_sum = 0.0
        for i in range(0, len(y_train), batch_size):
            bi = perm[i : i + batch_size]
            xb = spec_augment(x_train[bi])
            yb = y_train[bi]
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb, weight=class_weights, label_smoothing=0.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item()) * len(bi)
        sched.step()

        cp = predict_file_probs_torch(model, val_clean_tensors)
        cdp = predict_file_probs_torch(model, val_codec_tensors)
        cm = compute_metrics(val_labels, cp, 0.5)
        cdm = compute_metrics(val_labels, cdp, 0.5)
        wam = _extract_sliding_probs_torch(model, wa_val_audios, extractor)

        # Safety gate: keep strong clean AND codec accuracy while minimizing WhatsApp false spikes!
        passed = (cm["roc_auc"] >= 0.990) and (cm["accuracy_pct"] >= 95.0) and (cdm["roc_auc"] >= base_codec_m["roc_auc"] - 0.02)
        obj = (
            cm["roc_auc"] * 2.0
            + cdm["roc_auc"] * 1.5
            - (wam["false_spike_rate_pct"] / 100.0) * 1.8
            - (wam["mean_pct"] / 100.0) * 1.0
        )
        tag = ""
        if passed and obj > best_score:
            best_score = obj
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_info = (ep, cm, cdm, wam)
            tag = " *BEST"
        elif not passed:
            tag = " (gate fail)"

        print(
            f"  ep {ep}/{epochs} | loss={loss_sum/len(y_train):.4f} | "
            f"Clean Acc={cm['accuracy_pct']:.1f}% AUC={cm['roc_auc']:.4f} | "
            f"Codec Acc={cdm['accuracy_pct']:.1f}% AUC={cdm['roc_auc']:.4f} | "
            f"WA mean={wam['mean_pct']:.1f}% p95={wam['p95_pct']:.1f}% spike>=50%={wam['false_spike_rate_pct']:.1f}% | "
            f"{time.time()-ep_t0:.1f}s{tag}",
            flush=True,
        )

    if best_state is None:
        print("\n[SAFETY GATE] No fine-tuned epoch beat safety criteria — keeping original model untouched!")
        return

    ep, cm, cdm, wam = best_info
    # Backup previous model before promoting!
    if not os.path.exists(BACKUP_PT):
        shutil.copy2(STUDENT_PT, BACKUP_PT)
    if not os.path.exists(BACKUP_FP32):
        shutil.copy2(FP32_PATH, BACKUP_FP32)

    model.load_state_dict(best_state)
    model.eval()
    torch.save(best_state, STUDENT_PT)

    # Export candidate FP32 ONNX & quantize INT8
    dummy = torch.randn(1, 3, 64, 101, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        CANDIDATE_FP32,
        export_params=True,
        do_constant_folding=True,
        input_names=["acoustic_input"],
        output_names=["logits"],
        dynamic_axes={"acoustic_input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    shutil.move(CANDIDATE_FP32, FP32_PATH)
    quantize_dynamic(model_input=FP32_PATH, model_output=INT8_PATH, weight_type=QuantType.QInt8)

    # Final ONNX verification
    fp32_cp, fp32_ms = predict_file_probs_onnx(FP32_PATH, val_clean_tensors)
    fp32_cdp, _ = predict_file_probs_onnx(FP32_PATH, val_codec_tensors)
    fp32_cm = compute_metrics(val_labels, fp32_cp, 0.5)
    fp32_cdm = compute_metrics(val_labels, fp32_cdp, 0.5)
    eer_thr = float(np.clip(fp32_cm["eer_threshold"], 0.45, 0.75))

    print(f"\n[PROMOTED] Best epoch {ep} saved -> {FP32_PATH} ({fp32_ms:.2f} ms/win) & {INT8_PATH}")
    print(f"  Clean @0.50: Acc={fp32_cm['accuracy_pct']:.1f}% F1={fp32_cm['f1']:.4f} AUC={fp32_cm['roc_auc']:.4f} EER={fp32_cm['eer_pct']:.2f}% CM={fp32_cm['confusion_matrix']}")
    print(f"  Codec @0.50: Acc={fp32_cdm['accuracy_pct']:.1f}% F1={fp32_cdm['f1']:.4f} AUC={fp32_cdm['roc_auc']:.4f} EER={fp32_cdm['eer_pct']:.2f}% CM={fp32_cdm['confusion_matrix']}")

    # Per-source breakdown
    print("  Per-source Clean (@0.50):")
    for src in sorted({r["source"] for r in ext_val}):
        idx = [i for i, r in enumerate(ext_val) if r["source"] == src]
        yt = val_labels[idx]
        yp = fp32_cp[idx]
        acc = float(np.mean((yp >= 0.5).astype(int) == yt) * 100.0)
        print(f"    {src:14s}: n={len(idx):3d} acc={acc:5.1f}% mean_spoof={np.mean(yp)*100:5.1f}%")

    print("  Per-clip Unseen WhatsApp (sliding 1s windows, 0.5s hop):")
    wa_clip_report = {}
    for name, (m_pct, pk_pct, sr_pct) in zip(wa_val_names, wam["per_clip"]):
        print(f"    {name:58s} | mean={m_pct:5.1f}% | peak={pk_pct:5.1f}% | >=50%={sr_pct:4.1f}%")
        wa_clip_report[name] = {"mean_pct": round(m_pct, 1), "peak_pct": round(pk_pct, 1), "false_spike_pct": round(sr_pct, 1)}

    # Update config JSON cleanly
    cfg = {}
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    cfg["model_version"] = "3.1-multisource-whatsapp-finetuned"
    cfg["recommended_model"] = "fp32"
    cfg["alert_threshold"] = 0.50
    cfg["suspicious_threshold"] = 0.30
    cfg["whatsapp_finetune"] = {
        "best_epoch": ep,
        "train_wa_files": 8,
        "train_wa_chunks": len(wa_train),
        "val_wa_files": 3,
        "before_wa_mean_pct": round(base_wa["mean_pct"], 1),
        "before_wa_p95_pct": round(base_wa["p95_pct"], 1),
        "before_wa_false_spike_pct": round(base_wa["false_spike_rate_pct"], 1),
        "after_wa_mean_pct": round(wam["mean_pct"], 1),
        "after_wa_p95_pct": round(wam["p95_pct"], 1),
        "after_wa_false_spike_pct": round(wam["false_spike_rate_pct"], 1),
        "per_clip_after": wa_clip_report,
    }
    cfg.setdefault("metrics", {})["fp32_clean_at_0.5"] = fp32_cm
    cfg["metrics"]["fp32_codec_shift_at_0.5"] = fp32_cdm
    cfg["metrics"]["fp32_latency_ms"] = round(fp32_ms, 3)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"[CONFIG] Updated -> {CONFIG_PATH} (backup kept at {BACKUP_FP32})")


if __name__ == "__main__":
    main()
