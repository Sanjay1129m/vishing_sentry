import sqlite3
from datetime import datetime, timezone

import numpy as np

from config import DB_PATH


class LocalTelemetryDB:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_schema()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self):
        with self._connect() as conn:
            cursor = conn.cursor()

            # 1. User Entity
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS User (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    email TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # 2. CallSession Entity
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS CallSession (
                    session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    caller_identifier TEXT NOT NULL,
                    start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    status TEXT DEFAULT 'ACTIVE',
                    FOREIGN KEY (user_id) REFERENCES User(user_id)
                );
            """)

            # 3. AudioStream Entity
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS AudioStream (
                    stream_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    audio_format TEXT NOT NULL,
                    sample_rate INTEGER NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES CallSession(session_id)
                );
            """)

            # 4. AcousticFeature Entity (Prepared for Phase 2)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS AcousticFeature (
                    feature_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    stream_id INTEGER NOT NULL,
                    mfcc_signature BLOB,
                    cqt_signature BLOB,
                    computed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (stream_id) REFERENCES AudioStream(stream_id)
                );
            """)

            # 5. ThreatAlert Entity (Prepared for Phase 3 & 4)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS ThreatAlert (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    probability_score REAL NOT NULL,
                    alert_level TEXT NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES CallSession(session_id)
                );
            """)
            conn.commit()

    def create_default_session(self, username: str = "local_operator", caller_id: str = "VoIP_Incoming_Stream") -> tuple[int, int]:
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT OR IGNORE INTO User (username, email) VALUES (?, ?)",
                (username, f"{username}@localhost")
            )
            cursor.execute("SELECT user_id FROM User WHERE username = ?", (username,))
            user_id = cursor.fetchone()[0]

            cursor.execute(
                "INSERT INTO CallSession (user_id, caller_identifier, start_time, status) VALUES (?, ?, ?, ?)",
                (user_id, caller_id, datetime.now(timezone.utc).isoformat(), "ACTIVE")
            )
            session_id = cursor.lastrowid

            cursor.execute(
                "INSERT INTO AudioStream (session_id, audio_format, sample_rate) VALUES (?, ?, ?)",
                (session_id, "PCM_FLOAT32_MONO", 16000)
            )
            stream_id = cursor.lastrowid
            conn.commit()
            return session_id, stream_id # type: ignore

    def save_acoustic_feature(self, stream_id: int, mfcc: np.ndarray, cqt: np.ndarray) -> int:
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO AcousticFeature (stream_id, mfcc_signature, cqt_signature)
                VALUES (?, ?, ?)
                """,
                (
                    stream_id,
                    sqlite3.Binary(np.asarray(mfcc, dtype=np.float32).tobytes()),
                    sqlite3.Binary(np.asarray(cqt, dtype=np.float32).tobytes()),
                ),
            )
            conn.commit()
            return cursor.lastrowid # type: ignore

    def save_threat_alert(self, session_id: int, probability_score: float, alert_level: str) -> int:
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO ThreatAlert (session_id, probability_score, alert_level, timestamp)
                VALUES (?, ?, ?, ?)
                """,
                (
                    session_id,
                    float(probability_score),
                    str(alert_level),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
            return cursor.lastrowid # type: ignore