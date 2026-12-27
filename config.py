"""
Vishing Sentry - Phase 1 Configuration
Strict local-only execution parameters aligned with <30ms latency budget.
"""

TARGET_SAMPLE_RATE = 16000      # 16 kHz standard for speech deepfake detection
CHANNELS = 1                    # Mono channel processing
CHUNK_DURATION_MS = 20          # 20ms frame chunks (strictly under 30ms budget)
CHUNK_SIZE = int(TARGET_SAMPLE_RATE * (CHUNK_DURATION_MS / 1000.0))  # 320 samples
RING_BUFFER_SECONDS = 4         # 4-second rolling window for downstream DSP (MFCC/CQT)
RING_BUFFER_CAPACITY = TARGET_SAMPLE_RATE * RING_BUFFER_SECONDS
DB_PATH = "vishing_sentry_local.db"