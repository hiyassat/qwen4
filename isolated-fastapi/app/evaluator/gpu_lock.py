from __future__ import annotations

import threading
from contextlib import contextmanager

_lock = threading.Lock()


@contextmanager
def gpu_inference_lock():
    """Serialize Qwen GPU inference so parallel workers don't corrupt scores or OOM."""
    _lock.acquire()
    try:
        yield
    finally:
        _lock.release()
