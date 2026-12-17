"""
Threaded webcam capture.

The camera runs on a dedicated reader thread so that the render loop never
blocks on ``cap.read()``. Frames are timestamped on arrival; consumers get
the most recent frame plus a staleness indicator.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:  # OpenCV import isolated so headless/demo/test runs can diagnose cleanly
    import cv2
except ImportError as exc:  # pragma: no cover - depends on environment
    cv2 = None
    _CV2_IMPORT_ERROR = exc


@dataclass
class CameraFrame:
    image: Optional[np.ndarray]      # BGR image or None
    timestamp: float                 # time.monotonic() when grabbed
    width: int
    height: int
    dropped: int = 0                 # frames overwritten before consumption


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or dies mid-stream."""


class CameraSource:
    """Threaded webcam reader.

    Parameters
    ----------
    config : config.CameraConfig
        Device index, capture size and processing size.
    """

    def __init__(self, config) -> None:
        if cv2 is None:
            raise CameraError(
                "OpenCV is not installed. Run: pip install -r requirements.txt "
                f"(import error: {_CV2_IMPORT_ERROR})"
            )
        self.config = config
        self._cap = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest: Optional[CameraFrame] = None
        self._running = False
        self._last_error: Optional[str] = None

    # ------------------------------------------------------------------
    def start(self) -> None:
        if cv2 is None:
            raise CameraError("OpenCV unavailable")
        self._cap = cv2.VideoCapture(self.config.device_index, cv2.CAP_ANY)
        if not self._cap.isOpened():
            raise CameraError(
                f"Cannot open camera device {self.config.device_index}. "
                "Check the connection, close other apps using it, or pick "
                "another index with --camera N."
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self._cap.set(cv2.CAP_PROP_FPS, 30)
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True, name="camera-reader")
        self._thread.start()

    # ------------------------------------------------------------------
    def _reader_loop(self) -> None:
        proc_w = self.config.process_width
        while self._running:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._last_error = "Camera returned an empty frame"
                time.sleep(0.05)
                continue
            h, w = frame.shape[:2]
            if w > proc_w:
                scale = proc_w / w
                frame = cv2.resize(
                    frame, (proc_w, max(1, int(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            h, w = frame.shape[:2]
            with self._lock:
                if self._latest is not None:
                    self._latest.dropped += 1
                self._latest = CameraFrame(
                    image=frame, timestamp=time.monotonic(), width=w, height=h,
                    dropped=self._latest.dropped if self._latest else 0,
                )

    # ------------------------------------------------------------------
    def read(self) -> Optional[CameraFrame]:
        """Return the newest frame (and consume its 'dropped' counter)."""
        with self._lock:
            frame = self._latest
            self._latest = None
        return frame

    def peek(self) -> Optional[CameraFrame]:
        with self._lock:
            return self._latest

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    # ------------------------------------------------------------------
    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # ------------------------------------------------------------------
    def __enter__(self) -> "CameraSource":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def list_cameras(max_probe: int = 5) -> list[int]:
    """Probe device indices 0..max_probe-1 and report which ones open.

    Only usable on systems with local camera hardware; used by
    ``--list-cameras`` and ``scripts/check_system.py``.
    """
    if cv2 is None:
        raise CameraError("OpenCV unavailable")
    found: list[int] = []
    for idx in range(max_probe):
        cap = cv2.VideoCapture(idx, cv2.CAP_ANY)
        opened = cap.isOpened()
        if opened:
            ok, _ = cap.read()
            if ok:
                found.append(idx)
        cap.release()
    return found
