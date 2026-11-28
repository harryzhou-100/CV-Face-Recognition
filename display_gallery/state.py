"""
Thread-safe shared state between the pipeline camera thread and the gallery
display main thread.
"""
from __future__ import annotations

import sqlite3
import threading
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class GalleryState:
    """
    Immutable-ish snapshot passed to the display thread each frame.
    All public fields are safe to read without a lock once obtained via
    SharedState.snapshot().
    """
    is_active: bool = False
    current_score: float = 5.0
    session_high: float = 5.0
    # Increments each time current_score crosses a new integer threshold (5→6, 6→7…)
    heart_count: int = 0
    # True when score >= 7 — triggers celebration mode
    celebrating: bool = False
    # Count of sessions today (UTC) with final_score >= 7
    today_hearts: int = 0
    # Private: tracks last integer floor for threshold-crossing logic
    _prev_score_floor: int = field(default=5, repr=False)


class SharedState:
    """
    Thread-safe wrapper for GalleryState.

    Pipeline thread calls update_from_tracker() after each tracker.update().
    Display thread calls snapshot() to get a point-in-time copy.
    Both threads may call update_today_hearts() (it holds the lock internally).
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._state = GalleryState()
        self.shutdown: bool = False

    # ------------------------------------------------------------------
    def snapshot(self) -> GalleryState:
        """Return a shallow copy for the display thread to read freely."""
        with self._lock:
            return copy(self._state)

    # ------------------------------------------------------------------
    def update_from_tracker(self, tracker) -> None:
        """
        Called from the pipeline thread after each tracker.update() call.
        tracker must expose: is_active, current_score, session_high.
        """
        with self._lock:
            s = self._state
            if tracker.is_active:
                new_floor = int(tracker.current_score)
                if not s.is_active:
                    # Fresh session start — reset counters
                    s.is_active = True
                    s.heart_count = 0
                    s._prev_score_floor = new_floor
                else:
                    # Count how many integer thresholds were crossed since last update
                    delta = new_floor - s._prev_score_floor
                    if delta > 0:
                        s.heart_count += delta
                        s._prev_score_floor = new_floor
                s.current_score = tracker.current_score
                s.session_high = tracker.session_high
                s.celebrating = tracker.current_score >= 7.0
            else:
                if s.is_active:
                    # Session just ended — reset live fields
                    s.is_active = False
                    s.celebrating = False
                    s.current_score = 5.0
                    s.session_high = 5.0
                    s._prev_score_floor = 5

    # ------------------------------------------------------------------
    def update_today_hearts(self, db_path: Path) -> None:
        """
        Open a brief read-only connection to query today's high-kindness
        session count.  Silently ignores DB errors (display degrades gracefully).
        """
        try:
            conn = sqlite3.connect(str(db_path), check_same_thread=False)
            cur = conn.execute(
                "SELECT COUNT(*) FROM interactions "
                "WHERE final_score >= 7 AND date(timestamp) = date('now')"
            )
            count = cur.fetchone()[0]
            conn.close()
            with self._lock:
                self._state.today_hearts = count
        except Exception:
            pass
