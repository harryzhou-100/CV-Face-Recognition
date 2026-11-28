"""
main_gallery.py — entry point for the Quantifying Kindness gallery display.

Runs the pipeline camera loop in a background thread and the audience-facing
Pygame display in the main thread.

Usage:
    python main_gallery.py                      # fullscreen + real camera
    python main_gallery.py --windowed           # development window
    python main_gallery.py --demo               # demo mode (no camera needed)
    python main_gallery.py --windowed --demo    # development demo
    python main_gallery.py --camera 1           # choose a different camera
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup — make both top-level packages importable from the repo root
# ---------------------------------------------------------------------------
_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))                      # for display_gallery/
sys.path.insert(0, str(_HERE / "pipeline"))         # for database, detector, tracker…

from display_gallery.gallery_display import GalleryDisplay
from display_gallery.state import SharedState


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Quantifying Kindness — gallery display"
    )
    p.add_argument("--windowed", action="store_true",
                   help="Run in a 1280×720 window instead of fullscreen")
    p.add_argument("--demo", action="store_true",
                   help="Demo mode: simulate a rising score without a camera")
    p.add_argument("--camera", type=int, default=0,
                   help="Camera device index (default 0)")
    p.add_argument("--width",  type=int, default=1280, help="Capture width")
    p.add_argument("--height", type=int, default=720,  help="Capture height")
    p.add_argument(
        "--db", type=str,
        default=str(_HERE / "pipeline" / "data" / "interactions.db"),
        help="Path to SQLite database (default: pipeline/data/interactions.db)",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Demo thread — simulates pipeline output without a camera
# ---------------------------------------------------------------------------

def _demo_thread(shared: SharedState) -> None:
    """
    Cycles through:
      1.  5 s idle
      2. 20 s active session (score 5.0 → 9.5, integer steps trigger hearts)
      3.  4 s idle
      (repeat)
    """

    class _MockTracker:
        is_active = False
        current_score = 5.0
        session_high = 5.0
        current_state = "neutral"

    tracker = _MockTracker()

    def _sleep(secs: float) -> bool:
        """Sleep in small increments; returns False if shutdown requested."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < secs:
            if shared.shutdown:
                return False
            time.sleep(0.05)
        return True

    while not shared.shutdown:
        # --- Idle phase ---
        tracker.is_active = False
        tracker.current_score = 5.0
        tracker.session_high = 5.0
        shared.update_from_tracker(tracker)
        if not _sleep(5.0):
            break

        # --- Active session ---
        tracker.is_active = True
        tracker.current_score = 5.0
        tracker.session_high = 5.0
        t_start = time.monotonic()
        DURATION = 22.0
        while time.monotonic() - t_start < DURATION and not shared.shutdown:
            elapsed = time.monotonic() - t_start
            # Score rises from 5.0 to 9.5 over the first 18 s, then holds
            progress = min(1.0, elapsed / 18.0)
            tracker.current_score = 5.0 + 4.5 * progress
            tracker.session_high = tracker.current_score
            shared.update_from_tracker(tracker)
            time.sleep(0.04)

        # --- End session ---
        tracker.is_active = False
        shared.update_from_tracker(tracker)
        if not _sleep(4.0):
            break


# ---------------------------------------------------------------------------
# Real pipeline thread
# ---------------------------------------------------------------------------

def _pipeline_thread(shared: SharedState, args: argparse.Namespace) -> None:
    """
    Wraps the production pipeline: opens the camera, runs detection + tracking,
    and pushes state updates into SharedState.
    """
    try:
        import cv2
        from database import InteractionsDB
        from detector import KindnessDetector
        from tracker import FinalizedSession, SessionTracker
    except ImportError as exc:
        print(
            f"[gallery] Pipeline import failed ({exc}). "
            "Display will stay in idle mode.",
            file=sys.stderr,
        )
        # Keep thread alive so the display continues running
        while not shared.shutdown:
            time.sleep(0.5)
        return

    db_path = Path(args.db)
    db = InteractionsDB(db_path)
    det = KindnessDetector()

    # Initial today-hearts count before any session ends
    shared.update_today_hearts(db_path)

    def on_session_end(session: FinalizedSession) -> None:
        db.save_session(session)
        shared.update_today_hearts(db_path)

    tracker = SessionTracker(on_session_end=on_session_end)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(
            f"[gallery] Cannot open camera {args.camera}. "
            "Display will show idle state.",
            file=sys.stderr,
        )
        while not shared.shutdown:
            time.sleep(0.5)
        det.close()
        db.close()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print("[gallery] Camera pipeline started.", file=sys.stderr)

    try:
        while not shared.shutdown:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            det_result = det.process(frame)
            tracker.update(
                face_detected=det_result.face_detected,
                expression=det_result.expression,
                gesture=det_result.gesture,
            )
            shared.update_from_tracker(tracker)

    finally:
        # Force-close any open session so it gets persisted
        tracker.update(
            face_detected=False,
            expression="neutral",
            gesture=None,
            now=time.monotonic() + 10.0,
        )
        cap.release()
        det.close()
        db.close()
        print("[gallery] Camera pipeline stopped.", file=sys.stderr)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()
    shared = SharedState()

    target = _demo_thread if args.demo else _pipeline_thread

    kwargs: dict = {"args": args} if not args.demo else {}
    bg = threading.Thread(target=target, args=(shared,),
                          kwargs=kwargs, daemon=True, name="pipeline")
    bg.start()

    display = GalleryDisplay(shared, fullscreen=not args.windowed)
    try:
        display.run()
    finally:
        shared.shutdown = True
        bg.join(timeout=5.0)


if __name__ == "__main__":
    main()
