import threading
import time
import tkinter as tk
from api_server import telemetry_state

try:
    import winsound
except ImportError:
    winsound = None


class TransparentThreatHUD:
    """
    Stage 04: Real-Time Threat HUD (Polished UX + Non-Blocking Alert Sound)
    Transparent, always-on-top desktop overlay displaying live deepfake probability,
    alert counter, mute toggle, and critical vishing warnings.
    """

    def __init__(self, refresh_ms: int = 150, alert_cooldown_sec: float = 3.0):
        self.refresh_ms = refresh_ms
        self.alert_cooldown_sec = alert_cooldown_sec
        self.muted = False
        self.alert_count = 0
        self._last_alert_active = False
        self._last_beep_time = 0.0

        self.root = tk.Tk()
        self.root.title("Vishing Sentry HUD")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.88)

        width, height = 330, 166
        screen_w = self.root.winfo_screenwidth()
        x_pos = max(20, screen_w - width - 30)
        y_pos = 35
        self.root.geometry(f"{width}x{height}+{x_pos}+{y_pos}")
        self.root.configure(bg="#0B1320")

        self._drag_x = 0
        self._drag_y = 0
        self._build_ui()
        self._poll_telemetry()

    def _build_ui(self):
        # Top header bar (draggable + quick controls)
        header = tk.Frame(self.root, bg="#111D33", padx=8, pady=5)
        header.pack(fill=tk.X)
        header.bind("<ButtonPress-1>", self._start_move)
        header.bind("<B1-Motion>", self._on_move)

        title_lbl = tk.Label(
            header,
            text="VISHING SENTRY • EDGE",
            font=("Segoe UI", 9, "bold"),
            fg="#38BDF8",
            bg="#111D33",
        )
        title_lbl.pack(side=tk.LEFT)
        title_lbl.bind("<ButtonPress-1>", self._start_move)
        title_lbl.bind("<B1-Motion>", self._on_move)

        close_btn = tk.Button(
            header,
            text="✕",
            command=self.root.destroy,
            font=("Segoe UI", 8, "bold"),
            fg="#94A3B8",
            bg="#111D33",
            activebackground="#1E293B",
            activeforeground="#F8FAFC",
            bd=0,
            cursor="hand2",
        )
        close_btn.pack(side=tk.RIGHT, padx=(4, 0))

        clear_btn = tk.Button(
            header,
            text="CLR",
            command=self._clear_alerts,
            font=("Segoe UI", 7, "bold"),
            fg="#CBD5E1",
            bg="#1E293B",
            activebackground="#334155",
            activeforeground="#FFFFFF",
            bd=0,
            padx=5,
            pady=1,
            cursor="hand2",
        )
        clear_btn.pack(side=tk.RIGHT, padx=2)

        self.mute_btn = tk.Button(
            header,
            text="SND:ON",
            command=self._toggle_mute,
            font=("Segoe UI", 7, "bold"),
            fg="#22C55E",
            bg="#1E293B",
            activebackground="#334155",
            activeforeground="#FFFFFF",
            bd=0,
            padx=5,
            pady=1,
            cursor="hand2",
        )
        self.mute_btn.pack(side=tk.RIGHT, padx=2)

        # Main probability readout
        body = tk.Frame(self.root, bg="#0B1320", padx=12, pady=8)
        body.pack(fill=tk.BOTH, expand=True)

        top_row = tk.Frame(body, bg="#0B1320")
        top_row.pack(fill=tk.X)

        self.score_label = tk.Label(
            top_row,
            text="0.0%",
            font=("Segoe UI", 22, "bold"),
            fg="#22C55E",
            bg="#0B1320",
        )
        self.score_label.pack(side=tk.LEFT)

        self.badge_label = tk.Label(
            top_row,
            text="MONITORING",
            font=("Segoe UI", 9, "bold"),
            fg="#0B1320",
            bg="#22C55E",
            padx=8,
            pady=2,
        )
        self.badge_label.pack(side=tk.RIGHT, pady=(6, 0))

        # Progress bar canvas
        self.bar_canvas = tk.Canvas(
            body, width=300, height=10, bg="#1E293B", highlightthickness=0
        )
        self.bar_canvas.pack(fill=tk.X, pady=(6, 6))
        self.bar_fill = self.bar_canvas.create_rectangle(0, 0, 0, 10, fill="#22C55E", width=0)

        # Alert banner line
        self.alert_banner = tk.Label(
            body,
            text="Alerts Triggered: 0  |  Zero Cloud Egress",
            font=("Segoe UI", 8, "bold"),
            fg="#94A3B8",
            bg="#0B1320",
            anchor="w",
        )
        self.alert_banner.pack(fill=tk.X)

        # Latency & status footer
        self.meta_label = tk.Label(
            body,
            text="DSP: 0.0ms | ONNX: 0.0ms | Local Only",
            font=("Consolas", 8),
            fg="#64748B",
            bg="#0B1320",
            anchor="w",
        )
        self.meta_label.pack(fill=tk.X, pady=(2, 0))

    def _toggle_mute(self):
        self.muted = not self.muted
        if self.muted:
            self.mute_btn.config(text="MUTED", fg="#F59E0B")
        else:
            self.mute_btn.config(text="SND:ON", fg="#22C55E")

    def _clear_alerts(self):
        self.alert_count = 0
        self._last_alert_active = False
        self.alert_banner.config(text="Alerts Triggered: 0  |  Zero Cloud Egress", fg="#94A3B8")

    def _play_alert_chime(self, critical: bool = False):
        if self.muted or winsound is None:
            return

        winsound_module = winsound
        now = time.monotonic()
        if now - self._last_beep_time < self.alert_cooldown_sec:
            return
        self._last_beep_time = now

        def _beep_worker():
            try:
                if critical:
                    winsound_module.Beep(1050, 140)
                    time.sleep(0.05)
                    winsound_module.Beep(1250, 180)
                else:
                    winsound_module.Beep(880, 160)
            except Exception:
                pass

        threading.Thread(target=_beep_worker, daemon=True).start()

    def _start_move(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_move(self, event):
        x = self.root.winfo_x() + (event.x - self._drag_x)
        y = self.root.winfo_y() + (event.y - self._drag_y)
        self.root.geometry(f"+{x}+{y}")

    def _poll_telemetry(self):
        data = telemetry_state.latest
        score = float(data.get("score_pct", 0.0))
        level = data.get("alert_level", "LOW")
        is_alert = bool(data.get("is_alert", False))
        alert_thr = float(data.get("alert_threshold_pct", 70.0))
        susp_thr = float(data.get("suspicious_threshold_pct", 45.0))
        dsp_ms = float(data.get("dsp_ms", 0.0))
        onnx_ms = float(data.get("onnx_ms", 0.0))

        if is_alert or score >= alert_thr:
            accent = "#EF4444"
            badge_text = f"ALERT ({level})"
            if not self._last_alert_active:
                self.alert_count += 1
            self._last_alert_active = True
            self._play_alert_chime(critical=(level == "CRITICAL" or score >= 90.0))
            self.alert_banner.config(
                text=f"⚠ DEEPFAKE THREAT DETECTED ({score:.1f}%)  •  Alerts: {self.alert_count}",
                fg="#FCA5A5",
            )
        else:
            self._last_alert_active = False
            if score >= susp_thr:
                accent = "#F59E0B"
                badge_text = "SUSPICIOUS"
            elif level == "QUIET":
                accent = "#64748B"
                badge_text = "QUIET"
            else:
                accent = "#22C55E"
                badge_text = "LOW RISK"
            self.alert_banner.config(
                text=f"Alerts Triggered: {self.alert_count}  |  Zero Cloud Egress",
                fg="#94A3B8",
            )

        self.score_label.config(text=f"{score:5.1f}%", fg=accent)
        self.badge_label.config(text=badge_text, bg=accent, fg="#FFFFFF" if is_alert or score >= alert_thr else "#0B1320")

        canvas_w = max(100, self.bar_canvas.winfo_width())
        fill_w = int((max(0.0, min(100.0, score)) / 100.0) * canvas_w)
        self.bar_canvas.coords(self.bar_fill, 0, 0, fill_w, 10)
        self.bar_canvas.itemconfig(self.bar_fill, fill=accent)

        self.meta_label.config(
            text=f"DSP: {dsp_ms:4.1f}ms | ONNX: {onnx_ms:4.1f}ms | Local Only"
        )

        self.root.after(self.refresh_ms, self._poll_telemetry)

    def run(self):
        self.root.mainloop()