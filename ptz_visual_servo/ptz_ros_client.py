"""Standalone ROS2 client for Hikmicro PTZ position, point_to_image, and in-memory frame grab.

Important isolation guarantees:
- Uses `/hikmicro/get_images` (in-memory JPEG) so it NEVER writes to production
  `hikmicro_ws/pictures` or triggers production image upload/sync pipelines.
- Does not touch or restart any existing ROS2 nodes or ability services.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass, replace
from typing import Callable, Optional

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
from .zoom_settle import (
    ZoomSettleConfig,
    wait_for_focus_settle,
    wait_for_zoom_arrival,
    zoom_has_changed,
    zoom_in_tolerance,
)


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
        deadline = time.perf_counter() + t
        if not client.wait_for_service(timeout_sec=min(5.0, t)):
            raise RuntimeError(f"ROS2 service {client.srv_name} unavailable")
        if time.perf_counter() >= deadline:
            raise TimeoutError(f"ROS2 service {client.srv_name} timed out after {t:.1f}s")
        fut = client.call_async(req)
        rclpy.spin_until_future_complete(self._node, fut, timeout_sec=max(0.0, deadline - time.perf_counter()))
        res = fut.result()
        if res is None:
            raise RuntimeError(f"ROS2 service {client.srv_name} timed out after {t:.1f}s")
        return res

    def get_position(self, *, timeout_sec: Optional[float] = None) -> PtzState:
        res = self._call(self._cli_get, GetPtzPosition.Request(), timeout=timeout_sec)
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
        focus_grab_frame: Optional[Callable[[float], np.ndarray]] = None,
        zoom_settle_cfg: Optional[ZoomSettleConfig] = None,
    ) -> PtzState:
        """Confirm lens travel before settling. Explicit settle_sec overrides autofocus.

        Supply a fast focus_grab_frame(timeout_sec) or zoom_settle_cfg to opt
        into focus settling. Existing callers keep their configured delays.
        """
        target_pan = wrap_deg_360(pan)
        target_tilt = max(-90.0, min(90.0, float(tilt)))
        tol = self.default_tol if tolerance_deg is None else float(tolerance_deg)

        zcfg = zoom_settle_cfg or ZoomSettleConfig()
        # Windows monotonic() can have coarser resolution than a short move's
        # entire timeout. Use the same high-resolution clock for both waits.
        clock = time.perf_counter
        cur_before = self.get_position()
        target_zoom = None if zoom is None else max(1.0, min(25.0, float(zoom)))
        zoom_changed = target_zoom is not None and zoom_has_changed(cur_before.zoom, target_zoom, zcfg)

        def at_target(state: PtzState) -> bool:
            return (
                abs(pan_diff_deg(state.pan, target_pan)) <= tol
                and abs(state.tilt - target_tilt) <= tol
                and (target_zoom is None or zoom_in_tolerance(state.zoom, target_zoom, zcfg.zoom_tolerance))
            )

        # A stall retry and a timeout retry share the same one-command allowance.
        commands_left = 2 if retry_once else 1

        def send_move(timeout=None) -> None:
            nonlocal commands_left
            commands_left -= 1
            req = MoveToPtzPosition.Request()
            req.pan = target_pan
            req.tilt = target_tilt
            req.set_zoom = target_zoom is not None
            req.zoom = target_zoom if target_zoom is not None else 1.0
            res = self._call(self._cli_move, req, timeout=timeout)
            if not res.success:
                raise RuntimeError(f"MoveToPtzPosition failed: {res.message}")

        def wait_for_arrival(deadline: float) -> PtzState:
            def service_budget():
                return max(0.0, min(self.service_timeout, deadline - clock()))

            def read_position():
                return self.get_position(timeout_sec=service_budget())

            if zoom_changed:
                # Leave room for all confirmations even with short move timeouts.
                poll = self.move_timeout / zcfg.zoom_stable_polls
                arrival_cfg = zcfg
                if 0 < poll < zcfg.zoom_poll_interval_sec:
                    arrival_cfg = replace(zcfg, zoom_poll_interval_sec=poll)
                retry = (lambda: send_move(service_budget())) if commands_left else None
                pos, _ = wait_for_zoom_arrival(
                    read_position, target_zoom, target_pan=target_pan, target_tilt=target_tilt,
                    angle_tol=tol, deadline=deadline, retry_cmd=retry,
                    cfg=arrival_cfg, clock=clock, sleep=time.sleep,
                )
                return PtzState(**pos)

            last_state = cur_before
            while clock() < deadline:
                last_state = read_position()
                if at_target(last_state):
                    return last_state
                time.sleep(max(0.0, min(0.2, deadline - clock())))
            raise TimeoutError(
                f"PTZ move timed out before reaching pan={target_pan:g}, tilt={target_tilt:g}, "
                f"zoom={target_zoom}; last feedback {last_state}"
            )

        while True:
            send_move()
            deadline = clock() + self.move_timeout
            try:
                state = wait_for_arrival(deadline)
                break
            except TimeoutError:
                if not commands_left:
                    raise

        use_focus = focus_grab_frame is not None or zoom_settle_cfg is not None
        if zoom_changed and settle_sec is None and use_focus:
            wait_for_focus_settle(
                focus_grab_frame, cfg=zcfg, deadline=deadline, clock=clock, sleep=time.sleep,
            )
        else:
            if settle_sec is not None:
                wait_s = settle_sec
            elif zoom_changed:
                wait_s = self.settle_zoom
            elif use_focus:
                wait_s = zcfg.no_zoom_settle_sec
            else:
                wait_s = self.settle_move
            wait_s = min(wait_s, deadline - clock())
            if wait_s > 0:
                time.sleep(wait_s)
            elif zoom_changed:
                # The final confirmation already verified all axes.
                return state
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
