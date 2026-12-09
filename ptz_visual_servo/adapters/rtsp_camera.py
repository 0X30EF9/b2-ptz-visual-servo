"""Optional OpenCV RTSP / USB camera adapter (zero ROS2 dependency)."""

from __future__ import annotations

import time
from typing import Union

import cv2
import numpy as np

from ..interfaces import ImageProvider


class OpenCvCameraProvider(ImageProvider):
    """Captures fresh RGB frames directly from RTSP URL or local V4L2/USB device index."""

    def __init__(self, source: Union[str, int], flush_frames: int = 4) -> None:
        self.source = source
        self.flush_frames = max(1, int(flush_frames))
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open OpenCV video source: {source}")
        # Minimize internal buffer latency where supported
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

    def grab_bgr_image(self, timeout_sec: float = 5.0) -> np.ndarray:
        deadline = time.monotonic() + float(timeout_sec)
        for _ in range(self.flush_frames - 1):
            self._cap.grab()
        while time.monotonic() < deadline:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                return frame
            time.sleep(0.05)
        raise RuntimeError(f"Timed out reading frame from OpenCV source: {self.source}")

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
