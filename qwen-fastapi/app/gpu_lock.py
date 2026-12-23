from __future__ import annotations

import threading
from contextlib import contextmanager

_lock = threading.Lock()


@contextmanager
def gpu_inference_lock():
    _lock.acquire()
    try:
        yield
    finally:
        _lock.release()
