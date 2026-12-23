"""Step and timing logs when ``config.MONITOR_LOGS`` is True."""
from __future__ import annotations

import time
from contextlib import contextmanager
from datetime import datetime


def enabled() -> bool:
    import config

    return getattr(config, "MONITOR_LOGS", True)


def mlog(tag: str, msg: str) -> None:
    if not enabled():
        return
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[mon {ts}] [{tag}] {msg}", flush=True)


@contextmanager
def mtime(tag: str, label: str):
    if not enabled():
        yield
        return
    t0 = time.perf_counter()
    mlog(tag, f"→ start: {label}")
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        mlog(tag, f"← end:   {label} ({dt:.2f}s)")
