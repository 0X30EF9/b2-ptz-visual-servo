"""Cross-platform adapters mapping a 6-DoF CVTE CARM A3 cobot wrist + Aurora 930 RGB camera
onto ``b2-ptz-visual-servo``'s hardware-agnostic ``PtzActuator`` and ``ImageProvider`` contracts.

Why this works cleanly:
- On CVTE CARM A3, wrist joints J4 (roll/yaw) and J5 (pitch) intersect at a single spherical
  wrist center (``J4->J5 = [0, 0, 0]``) and are strictly orthogonal (90 deg apart).
- With the arm parked overhead looking down at the tabletop (``home_q``), small rotations of
  ``(J4, J5)`` behave as a decoupled 2-DoF PTZ gimbal (<1.5% cross-axis pixel coupling verified
  on real hardware), allowing ``SlamVisualServoController``'s depth-free RGB IBVS engine to run
  unmodified on a completely different robot morphology.

Vendor SDKs (``carm``, ``websocket``) are imported lazily inside constructors so core unit tests
and non-CARM deployments keep zero extra dependencies.
"""

from __future__ import annotations

import base64
import json
import math
import threading
import time
from typing import Optional, Sequence

import cv2
import numpy as np

from ..geometry import wrap_deg_180, wrap_deg_360
from ..interfaces import ImageProvider, PtzActuator, PtzState

DEFAULT_CARM_HOME_Q = (0.0, 1.30, -1.00, 0.0, 1.05, 0.0)
# Conservative safety bounds inside CVTE CARM A3 mechanical joint limits
_CARM_LIMIT_LOWER = (-2.90, 0.05, -3.05, -2.60, -1.50, -2.75)
_CARM_LIMIT_UPPER = (2.90, 3.05, -0.05, 2.60, 1.50, 2.75)


class CarmWristPtzActuator(PtzActuator):
    """Virtual 2-DoF PTZ gimbal driven by CVTE CARM A3 orthogonal wrist joints (J4, J5)."""

    def __init__(self, cfg: dict, *, arm: Optional[object] = None) -> None:
        self.arm_ip = str(cfg.get("arm_ip", "10.42.0.101"))
        self.arm_port = int(cfg.get("arm_port", 8090))
        self.home_q = [float(x) for x in cfg.get("home_q", DEFAULT_CARM_HOME_Q)]
        if len(self.home_q) != 6:
            raise ValueError("home_q must have 6 joint angles (radians)")

        self.pan_joint_index = int(cfg.get("pan_joint_index", 3))   # J4
        self.tilt_joint_index = int(cfg.get("tilt_joint_index", 4)) # J5
        self.pan_sign = float(cfg.get("pan_sign", -1.0))
        self.tilt_sign = float(cfg.get("tilt_sign", -1.0))
        self.max_pan_deg = float(cfg.get("max_pan_deg", 20.0))
        self.max_tilt_deg = float(cfg.get("max_tilt_deg", 15.0))
        self.speed_level = float(cfg.get("speed_level", 1.0))
        self.settle_after_move_sec = float(cfg.get("settle_after_move_sec", 0.25))

        self._owns_arm = arm is None
        if arm is not None:
            self._arm = arm
        else:
            from carm import CArmSingleCol  # type: ignore[import-not-found]

            self._arm = CArmSingleCol(self.arm_ip, self.arm_port, 2.0, _validate_arm=False)
            deadline = time.monotonic() + 3.0
            while not self._arm.is_connected() and time.monotonic() < deadline:
                time.sleep(0.05)
            if not self._arm.is_connected():
                raise RuntimeError(f"Failed to connect to CARM A3 at {self.arm_ip}:{self.arm_port}")
            time.sleep(0.2)
            st = self._arm.get_status() or {}
            if int(st.get("servo", 0)) == 0:
                self._arm.set_ready()
                time.sleep(0.4)
            self._arm.set_speed_level(self.speed_level)

    def _joints_to_ptz(self, q: Sequence[float]) -> PtzState:
        d_pan_rad = self.pan_sign * (float(q[self.pan_joint_index]) - self.home_q[self.pan_joint_index])
        d_tilt_rad = self.tilt_sign * (float(q[self.tilt_joint_index]) - self.home_q[self.tilt_joint_index])
        pan_deg = wrap_deg_360(math.degrees(d_pan_rad))
        tilt_deg = max(-90.0, min(90.0, math.degrees(d_tilt_rad)))
        return PtzState(pan=pan_deg, tilt=tilt_deg, zoom=1.0)

    def _ptz_to_joints(self, pan_deg: float, tilt_deg: float) -> list[float]:
        signed_pan = max(-self.max_pan_deg, min(self.max_pan_deg, wrap_deg_180(float(pan_deg))))
        signed_tilt = max(-self.max_tilt_deg, min(self.max_tilt_deg, float(tilt_deg)))
        q = list(self.home_q)
        q[self.pan_joint_index] = self.home_q[self.pan_joint_index] + self.pan_sign * math.radians(signed_pan)
        q[self.tilt_joint_index] = self.home_q[self.tilt_joint_index] + self.tilt_sign * math.radians(signed_tilt)
        for i in range(6):
            q[i] = max(_CARM_LIMIT_LOWER[i], min(_CARM_LIMIT_UPPER[i], q[i]))
        return q

    def get_position(self) -> PtzState:
        q = list(self._arm.get_joint_pos())
        return self._joints_to_ptz(q)

    def move_to_position(
        self,
        pan: float,
        tilt: float,
        zoom: Optional[float] = None,
        *,
        tolerance_deg: Optional[float] = None,
        settle_sec: Optional[float] = None,
    ) -> PtzState:
        _ = zoom, tolerance_deg
        q_target = self._ptz_to_joints(pan, tilt)
        rc = self._arm.move_joint(q_target, is_sync=True)
        if rc != 1:
            raise RuntimeError(f"CARM A3 move_joint failed (rc={rc}) for target={q_target}")
        wait_s = self.settle_after_move_sec if settle_sec is None else max(0.0, float(settle_sec))
        if wait_s > 0.0:
            time.sleep(wait_s)
        return self.get_position()

    def close(self) -> None:
        if self._owns_arm and self._arm is not None:
            try:
                self._arm.disconnect()
            except Exception:
                pass
            self._arm = None


class RosbridgeCompressedImageProvider(ImageProvider):
    """Captures fresh BGR frames from a ROSBridge WebSocket ``sensor_msgs/CompressedImage`` topic."""

    def __init__(
        self,
        url: str = "ws://127.0.0.1:9091",
        topic: str = "/camera/color/compressed",
        connect_timeout_sec: float = 5.0,
    ) -> None:
        import websocket  # type: ignore[import-not-found]

        self.url = str(url)
        self.topic = str(topic)
        self._lock = threading.Lock()
        self._latest: Optional[np.ndarray] = None
        self._seq = 0
        self._connected = threading.Event()
        self._closed = threading.Event()
        self._last_error: Optional[str] = None
        self._ws = websocket.WebSocketApp(
            self.url,
            on_open=self._on_open,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )
        self._thread = threading.Thread(target=self._ws.run_forever, daemon=True)
        self._thread.start()
        if not self._connected.wait(timeout=float(connect_timeout_sec)):
            err = self._last_error
            self.close()
            detail = f" ({err})" if err else ""
            raise RuntimeError(f"Timed out connecting to ROSBridge at {self.url}{detail}")

    def _on_error(self, ws, error) -> None:
        _ = ws
        with self._lock:
            self._last_error = str(error)
        self._closed.set()

    def _on_close(self, ws, close_status_code=None, close_msg=None) -> None:
        _ = ws
        with self._lock:
            if self._last_error is None:
                self._last_error = f"closed ({close_status_code}: {close_msg})"
        self._closed.set()

    def _on_open(self, ws) -> None:
        ws.send(
            json.dumps(
                {
                    "op": "subscribe",
                    "topic": self.topic,
                    "type": "sensor_msgs/CompressedImage",
                }
            )
        )
        self._connected.set()

    def _on_message(self, ws, message: str) -> None:
        _ = ws
        try:
            payload = json.loads(message)
        except Exception:
            return
        if payload.get("topic") != self.topic or "msg" not in payload:
            return
        raw_b64 = payload["msg"].get("data")
        if not raw_b64:
            return
        buf = np.frombuffer(base64.b64decode(raw_b64), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None:
            with self._lock:
                self._latest = img
                self._seq += 1

    def grab_bgr_image(self, timeout_sec: float = 5.0) -> np.ndarray:
        with self._lock:
            start_seq = self._seq
        deadline = time.monotonic() + float(timeout_sec)
        while time.monotonic() < deadline:
            with self._lock:
                if self._seq > start_seq and self._latest is not None:
                    return self._latest.copy()
                err = self._last_error
            if self._closed.is_set():
                raise RuntimeError(
                    f"ROSBridge disconnected on {self.topic} ({self.url}): {err or 'connection closed'}"
                )
            time.sleep(0.02)
        raise RuntimeError(
            f"Timed out waiting for fresh CompressedImage on {self.topic} ({self.url})"
        )

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None
