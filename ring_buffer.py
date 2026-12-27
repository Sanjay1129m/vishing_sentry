import threading
import numpy as np


class AudioRingBuffer:
    """
    Thread-safe circular buffer (Data Store D1) storing continuous 16kHz PCM audio frames.
    Allows non-blocking writes from the audio driver and sliding-window reads for DSP.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = np.zeros(capacity, dtype=np.float32)
        self.write_ptr = 0
        self.total_written = 0
        self.lock = threading.Lock()

    def write(self, samples: np.ndarray) -> None:
        samples = np.asarray(samples, dtype=np.float32).flatten()
        n = len(samples)
        if n == 0:
            return

        with self.lock:
            if n >= self.capacity:
                self.buffer[:] = samples[-self.capacity:]
                self.write_ptr = 0
            else:
                end_ptr = self.write_ptr + n
                if end_ptr <= self.capacity:
                    self.buffer[self.write_ptr:end_ptr] = samples
                else:
                    first_part = self.capacity - self.write_ptr
                    self.buffer[self.write_ptr:] = samples[:first_part]
                    self.buffer[:n - first_part] = samples[first_part:]
                self.write_ptr = end_ptr % self.capacity

            self.total_written += n

    def read_latest(self, num_samples: int) -> np.ndarray:
        """Reads the most recent `num_samples` in chronological order."""
        if num_samples > self.capacity:
            raise ValueError("Requested window exceeds ring buffer capacity.")

        with self.lock:
            if self.total_written < num_samples:
                return np.zeros(num_samples, dtype=np.float32)

            start_ptr = (self.write_ptr - num_samples) % self.capacity
            if start_ptr < self.write_ptr:
                return self.buffer[start_ptr:self.write_ptr].copy()
            else:
                return np.concatenate((self.buffer[start_ptr:], self.buffer[:self.write_ptr]))