"""Synthesis failure counters shared by the Wyoming and HTTP servers."""
import threading
from datetime import datetime, timezone
from typing import Optional


class SynthesisStats:
    """Counts failed syntheses for the life of the process.

    Both servers record into one instance, from the event loop and from
    worker threads, so every access holds the lock. A client disconnecting
    mid-synthesis is not a failure and is not recorded.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._started_at = datetime.now(timezone.utc)
        self._failures = 0
        self._last_failure: Optional[dict] = None

    def record_failure(self, protocol: str, error: BaseException) -> None:
        with self._lock:
            self._failures += 1
            self._last_failure = {
                "at": datetime.now(timezone.utc).isoformat(),
                "protocol": protocol,
                "error_type": type(error).__name__,
                "error": str(error),
            }

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "started_at": self._started_at.isoformat(),
                "failures": self._failures,
                "last_failure": dict(self._last_failure) if self._last_failure else None,
            }


SYNTHESIS_STATS = SynthesisStats()
