"""Standalone ROS2 client for Hikmicro PTZ position, point_to_image, and in-memory frame grab.

Important isolation guarantees:
- Uses `/hikmicro/get_images` (in-memory JPEG) so it NEVER writes to production
  `hikmicro_ws/pictures` or triggers production image upload/sync pipelines.
- Does not touch or restart any existing ROS2 nodes or ability services.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from hikmicro_interfaces.srv import (
    GetImages,
    GetPtzPosition,
    MoveToPtzPosition,
    PointToImage,
)
from rclpy.signals import SignalHandlerOptions

from .geometry import pan_diff_deg, wrap_deg_360


@dataclass(frozen=True)
class PtzState:
    pan: float
    tilt: float
    zoom: float


class PtzRosClient:
    def __init__(self, cfg: dict, node_name: str = "standalone_ptz_visual_servo") -> None:
        self.cfg = cfg
        self.service_timeout = float(cfg.get("service_timeout_sec", 10.0))
        self.move_timeout = float(cfg.get("move_timeout_sec", 12.0))
        self.default_tol = float(cfg.get("move_tolerance_deg", 0.15))
        self.settle_move = float(cfg.get("settle_after_move_sec", 0.8))
        self.settle_zoom = float(cfg.get("settle_after_zoom_sec", 1.6))

        self._owns_rclpy = False
        if not rclpy.ok():
            rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
            self._owns_rclpy = True

        self._node = rclpy.create_node(node_name)
        self._cli_get = self._node.create_client(
            GetPtzPosition, cfg.get("get_position_service", "/hikmicro/ptz/get_position")
        )
        self._cli_move = self._node.create_client(
            MoveToPtzPosition, cfg.get("move_position_service", "/hikmicro/ptz/move_to_position")
        )
        self._cli_p2i = self._node.create_client(
            PointToImage, cfg.get("point_to_image_service", "/hikmicro/ptz/point_to_image")
        )
        self._cli_img = self._node.create_client(
            GetImages, cfg.get("get_images_service", "/hikmicro/get_images")
        )

    def _call(self, client, req, timeout: Optional[float] = None):
        t = self.service_timeout if timeout is None else float(timeout)
        if not client.wait_for_service(timeout_sec=min(5.0, t)):
            raise RuntimeError(f"ROS2 service {client.srv_name} unavailable")
        fut = client.call_async(req)
        rclpy.spin_until_future_complete(self._node, fut, timeout_sec=t)
        res = fut.result()
        if res is None:
            raise RuntimeError(f"ROS2 service {client.srv_name} timed out after {t:.1f}s")
        return res

    def get_position(self) -> PtzState:
        res = self._call(self._cli_get, GetPtzPosition.Request())
        if not res.success:
            raise RuntimeError(f"GetPtzPosition failed: {res.message}")
        return PtzState(pan=float(res.pan), tilt=float(res.tilt), zoom=float(res.zoom))

    def move_to_position(
        self,
        pan: float,
        tilt: float,
        zoom: Optional[float] = None,
        *,
        tolerance_deg: Optional[float] = None,
        settle_sec: Optional[float] = None,
        retry_once: bool = True,
    ) -> PtzState:
        target_pan = wrap_deg_360(pan)
        target_tilt = max(-90.0, min(90.0, float(tilt)))
        tol = self.default_tol if tolerance_deg is None else float(tolerance_deg)

        cur_before = self.get_position()
        target_zoom = None if zoom is None else max(1.0, min(25.0, float(zoom)))
        zoom_changed = target_zoom is not None and abs(target_zoom - cur_before.zoom) > 0.12

        def at_target(state: PtzState) -> bool:
            return (
                abs(pan_diff_deg(state.pan, target_pan)) <= tol
                and abs(state.tilt - target_tilt) <= tol
                and (target_zoom is None or abs(state.zoom - target_zoom) <= 0.15)
            )

        def _send_and_wait() -> Tuple[bool, PtzState]:
            req = MoveToPtzPosition.Request()
            req.pan = target_pan
            req.tilt = target_tilt
            if target_zoom is not None:
                req.zoom = target_zoom
                req.set_zoom = True
            else:
                req.zoom = 1.0
                req.set_zoom = False
            res = self._call(self._cli_move, req)
            if not res.success:
                raise RuntimeError(f"MoveToPtzPosition failed: {res.message}")

            deadline = time.monotonic() + self.move_timeout
            last_state = cur_before
            while time.monotonic() < deadline:
                last_state = self.get_position()
                if at_target(last_state):
                    return True, last_state
                time.sleep(max(0.0, min(0.2, deadline - time.monotonic())))
            return False, last_state

        arrived, state = _send_and_wait()
        if not arrived and retry_once:
            arrived, state = _send_and_wait()
        if not arrived:
            raise TimeoutError(
                f"PTZ move timed out before reaching pan={target_pan:g}, tilt={target_tilt:g}, "
                f"zoom={target_zoom}; last feedback {state}"
            )

        wait_s = settle_sec if settle_sec is not None else (self.settle_zoom if zoom_changed else self.settle_move)
        if wait_s > 0:
            time.sleep(wait_s)
        state = self.get_position()
        if not at_target(state):
            raise RuntimeError(f"PTZ outside requested tolerance after settling: {state}")
        return state

    def point_to_image(
        self,
        x: int,
        y: int,
        image_width: int,
        image_height: int,
        box_width: int = 0,
        box_height: int = 0,
        settle_sec: float = 1.2,
    ) -> PtzState:
        req = PointToImage.Request()
        req.x = max(0, min(int(image_width) - 1, int(round(x))))
        req.y = max(0, min(int(image_height) - 1, int(round(y))))
        req.image_width = int(image_width)
        req.image_height = int(image_height)
        req.box_width = max(0, int(box_width))
        req.box_height = max(0, int(box_height))
        res = self._call(self._cli_p2i, req)
        if not res.success:
            raise RuntimeError(f"PointToImage failed: {res.message}")
        if settle_sec > 0:
            time.sleep(settle_sec)
        return self.get_position()

    def grab_visible_image(self, flush_frames: int = 1) -> np.ndarray:
        """Grab fresh visible BGR image via /hikmicro/get_images (in-memory only, no production disk write)."""
        img = None
        for _ in range(max(1, int(flush_frames))):
            req = GetImages.Request()
            req.image_name = "exp_mem"
            res = self._call(self._cli_img, req, timeout=12.0)
            if not res.success:
                raise RuntimeError(f"GetImages failed: {res.message}")
            for name, b64 in zip(res.image_names, res.images_base64):
                if "thermal" not in name.lower():
                    buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
                    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    if decoded is not None:
                        img = decoded
                        break
        if img is None:
            raise RuntimeError("No visible image returned from /hikmicro/get_images")
        return img

    def close(self) -> None:
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
            self._node = None
        if self._owns_rclpy and rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:
                pass
        self._owns_rclpy = False
