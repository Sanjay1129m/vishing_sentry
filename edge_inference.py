import json
import os
import time
import numpy as np
import onnxruntime as ort

from dsp_extractor import prepare_acoustic_tensor

DEFAULT_CONFIG_PATH = os.path.join("models", "vishing_sentry_config.json")


def _softmax_spoof_prob(logits: np.ndarray) -> float:
    row = logits[0].astype(np.float64)
    row = row - np.max(row)
    exp_vals = np.exp(row)
    probs = exp_vals / np.sum(exp_vals)
    return float(probs[1])  # Index 1 = deepfake/spoof class


def load_model_config(config_path: str = DEFAULT_CONFIG_PATH) -> dict:
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


class EdgeDeepfakeEngine:
    """
    Stage 03: Edge-AI Interface
    Executes local ONNX classification strictly on-device with zero PyTorch dependency.
    Loads calibrated decision thresholds from models/vishing_sentry_config.json if available.
    """

    def __init__(
        self,
        onnx_model_path: str,
        intra_op_threads: int = 2,
        alert_threshold: float | None = None,
        config_path: str = DEFAULT_CONFIG_PATH,
    ):
        self.config = load_model_config(config_path)
        if alert_threshold is None:
            self.alert_threshold = float(self.config.get("alert_threshold", 0.70))
        else:
            self.alert_threshold = float(alert_threshold)
        self.suspicious_threshold = float(self.config.get("suspicious_threshold", 0.45))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            onnx_model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict_tensor(self, tensor: np.ndarray) -> dict:
        t0 = time.perf_counter()
        logits = np.asarray(self.session.run([self.output_name], {self.input_name: tensor})[0])
        prob = _softmax_spoof_prob(logits)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        if prob >= self.alert_threshold:
            level = "CRITICAL" if prob >= max(0.90, self.alert_threshold + 0.12) else "HIGH"
        elif prob >= self.suspicious_threshold:
            level = "MEDIUM"
        else:
            level = "LOW"

        return {
            "probability": prob,
            "score_pct": prob * 100.0,
            "alert_level": level,
            "is_alert": prob >= self.alert_threshold,
            "inference_ms": infer_ms,
        }

    def predict(
        self,
        log_mel: np.ndarray | dict,
        lin_spec: np.ndarray | None = None,
        mel_delta: np.ndarray | None = None,
    ) -> dict:
        if isinstance(log_mel, dict):
            feats = log_mel
            tensor = prepare_acoustic_tensor(feats["log_mel"], feats["lin_spec"], feats["mel_delta"])
        else:
            if lin_spec is None or mel_delta is None:
                raise ValueError("Provide either a features dict or (log_mel, lin_spec, mel_delta).")
            tensor = prepare_acoustic_tensor(log_mel, lin_spec, mel_delta)
        return self.predict_tensor(tensor)
