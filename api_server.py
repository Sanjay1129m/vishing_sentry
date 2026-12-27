import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from database import LocalTelemetryDB

app = FastAPI(title="Vishing Sentry Local Telemetry API", version="1.0.0")


class TelemetryState:
    """Shared in-memory snapshot updated by the real-time inference loop."""

    def __init__(self):
        self.latest: dict = {
            "score_pct": 0.0,
            "probability": 0.0,
            "alert_level": "IDLE",
            "is_alert": False,
            "dsp_ms": 0.0,
            "onnx_ms": 0.0,
            "total_ms": 0.0,
            "status": "WAITING_FOR_AUDIO",
        }
        self.clients: set[WebSocket] = set()

    def update(self, payload: dict):
        self.latest = payload

    async def broadcast(self):
        if not self.clients:
            return
        dead = []
        for ws in self.clients:
            try:
                await ws.send_json(self.latest)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


telemetry_state = TelemetryState()
_telemetry_db = LocalTelemetryDB()


@app.get("/health")
def health_check():
    return {"status": "ok", "privacy_mode": "100%_LOCAL_ZERO_EGRESS"}


@app.get("/telemetry/latest")
def get_latest_telemetry():
    return JSONResponse(telemetry_state.latest)


@app.get("/alerts/recent")
def get_recent_alerts(limit: int = 20):
    with _telemetry_db._connect() as conn:
        rows = conn.execute(
            """
            SELECT alert_id, session_id, probability_score, alert_level, timestamp
            FROM ThreatAlert
            ORDER BY alert_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return {
        "alerts": [
            {
                "alert_id": r[0],
                "session_id": r[1],
                "probability_score": r[2],
                "alert_level": r[3],
                "timestamp": r[4],
            }
            for r in rows
        ]
    }


@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket):
    await websocket.accept()
    telemetry_state.clients.add(websocket)
    try:
        await websocket.send_json(telemetry_state.latest)
        while True:
            await asyncio.sleep(0.25)
            await websocket.send_json(telemetry_state.latest)
    except WebSocketDisconnect:
        telemetry_state.clients.discard(websocket)
    except Exception:
        telemetry_state.clients.discard(websocket)