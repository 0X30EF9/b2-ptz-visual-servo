"""Standard ROS2 topic-driven node exposing generic PTZ visual servoing.

Standard ROS2 topics (zero custom `.msg`/`.srv` packages required):
- Subscribes:
  * `/ptz_visual_servo/aim_angle` (`geometry_msgs/msg/Vector3`): x=pan_deg, y=tilt_deg, z=zoom
  * `/ptz_visual_servo/aim_json`  (`std_msgs/msg/String`): JSON request with optional `spec_dir`, `pan`, `tilt`, `zoom`, `driver_mode`, `slam_mode`
- Publishes:
  * `/ptz_visual_servo/result` (`std_msgs/msg/String`): JSON execution result & error metrics
  * `/ptz_visual_servo/debug_image/compressed` (`sensor_msgs/msg/CompressedImage`): annotated reticle image for RViz2 / Foxglove
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2

from .adapters.factory import AdapterBundle, build_adapters
from .adapters.ros_generic import Ros2Runtime, make_qos
from .geometry import (
    GimbalExtrinsics,
    compensate_ptz_attitude,
    compensate_ptz_with_depth,
)
from .registry import PointFingerprint, PointFingerprintRegistry
from .servo import SlamVisualServoController
from .storage import write_image
from .vision import MatchResult, draw_annotated_frame


class GenericPtzVisualServoNode:
    """Topic-driven visual servo wrapper usable with any ROS2 robot & PTZ."""

    def __init__(self, cfg: dict, registry_path: Optional[Path] = None, save_dir: Optional[Path] = None) -> None:
        from geometry_msgs.msg import Vector3
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String

        self.cfg = cfg
        self.save_dir = Path(save_dir) if save_dir else None
        self.registry = PointFingerprintRegistry(registry_path) if registry_path else None

        self.bundle: AdapterBundle = build_adapters(cfg, node_name="ptz_visual_servo_node")
        if self.bundle.ros_runtime is None:
            self._extra_runtime = Ros2Runtime(node_name="ptz_visual_servo_api")
            self._node = self._extra_runtime.node
        else:
            self._extra_runtime = None
            self._node = self.bundle.ros_runtime.node

        self.controller = SlamVisualServoController(self.bundle.ptz, self.bundle.image, cfg)
        self.extrinsics = GimbalExtrinsics.from_dict(cfg.get("extrinsics", {}))
        self._busy_lock = threading.Lock()

        node_cfg = cfg.get("ros_node", {})
        aim_angle_topic = str(node_cfg.get("aim_angle_topic", "/ptz_visual_servo/aim_angle"))
        aim_json_topic = str(node_cfg.get("aim_json_topic", "/ptz_visual_servo/aim_json"))
        result_topic = str(node_cfg.get("result_topic", "/ptz_visual_servo/result"))
        debug_img_topic = str(node_cfg.get("debug_image_topic", "/ptz_visual_servo/debug_image/compressed"))

        self._String = String
        self._CompressedImage = CompressedImage
        qos_rel = make_qos("reliable", 5)

        self._pub_result = self._node.create_publisher(String, result_topic, qos_rel)
        self._pub_debug = self._node.create_publisher(CompressedImage, debug_img_topic, make_qos("best_effort", 2))
        self._sub_angle = self._node.create_subscription(Vector3, aim_angle_topic, self._on_aim_angle, qos_rel)
        self._sub_json = self._node.create_subscription(String, aim_json_topic, self._on_aim_json, qos_rel)

        self._node.get_logger().info(
            f"GenericPtzVisualServoNode ready: sub=[{aim_angle_topic}, {aim_json_topic}] "
            f"pub=[{result_topic}, {debug_img_topic}]"
        )

    def _on_aim_angle(self, msg: Any) -> None:
        req = {
            "pan": float(msg.x),
            "tilt": float(msg.y),
            "zoom": float(msg.z) if float(msg.z) >= 1.0 else 1.0,
        }
        threading.Thread(target=self._handle_request, args=(req,), daemon=True).start()

    def _on_aim_json(self, msg: Any) -> None:
        try:
            req = json.loads(str(msg.data))
            if not isinstance(req, dict):
                raise ValueError("JSON request must be an object")
        except Exception as exc:
            self._publish_result({"ok": False, "error": f"invalid_json: {exc}"})
            return
        threading.Thread(target=self._handle_request, args=(req,), daemon=True).start()

    def _publish_result(self, payload: Dict[str, Any]) -> None:
        self._pub_result.publish(self._String(data=json.dumps(payload, ensure_ascii=False)))

    def _publish_debug_image(self, img_bgr) -> None:
        ok, enc = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        msg = self._CompressedImage()
        msg.format = "jpeg"
        msg.data = enc.tobytes()
        self._pub_debug.publish(msg)

    def _handle_request(self, req: Dict[str, Any]) -> None:
        if not self._busy_lock.acquire(blocking=False):
            self._publish_result({"ok": False, "error": "servo_busy"})
            return
        try:
            require_idle = bool(req.get("require_idle", True))
            snap = self.bundle.pose.assert_idle() if require_idle else self.bundle.pose.get_snapshot()

            spec_dir = req.get("spec_dir")
            driver = req.get("driver_mode")
            slam_mode = str(req.get("slam_mode", "attitude_only"))

            if not spec_dir and self.registry is not None and "pan" in req and "tilt" in req:
                if snap.nav_target is not None:
                    nx, ny, nyaw = snap.nav_target.x, snap.nav_target.y, snap.nav_target.yaw_deg
                else:
                    _, _, nyaw = snap.pose.rpy_deg()
                    nx, ny = snap.pose.x, snap.pose.y
                query = PointFingerprint(
                    nav_x=nx,
                    nav_y=ny,
                    nav_yaw_deg=nyaw,
                    pan_cmd=float(req["pan"]),
                    tilt_cmd=float(req["tilt"]),
                    zoom_cmd=float(req.get("zoom", 1.0)),
                    frame_id=snap.frame_id,
                )
                hit = self.registry.lookup(query)
                if hit is not None:
                    spec_dir = hit[0].spec_dir
                    req["_matched_point_id"] = hit[0].point_id
                    req["_fingerprint_metrics"] = hit[1]

            if spec_dir:
                img, meta = self.controller.aim_and_capture(
                    Path(spec_dir),
                    snap.pose,
                    slam_mode=slam_mode,
                    enable_visual_servo=bool(req.get("visual_servo", True)),
                    driver_mode=driver,
                    frame_id=snap.frame_id,
                    source_frame=snap.meta.get("source_frame"),
                )
                fm = meta["final_match"]
                measurement = f"Err={fm['err_px']:.1f}px" if fm["ok"] else f"Match failed: {fm['reason']}"
                ann = draw_annotated_frame(
                    img,
                    f"ROS Servo ({meta['driver_mode']}) | {req.get('_matched_point_id', Path(spec_dir).name)}",
                    f"{measurement} | inliers={fm['inliers']} | {meta['elapsed_sec']:.1f}s",
                    MatchResult(**fm) if fm["ok"] else None,
                )
                self._publish_debug_image(ann)
                result = {**meta["outcome"], "route": "visual_servo", "request": req, "meta": meta}
            else:
                if "pan" not in req or "tilt" not in req:
                    raise ValueError("Provide either `spec_dir` or (`pan`, `tilt`)")
                ref_pose = snap.nav_target.to_slam_pose() if snap.nav_target is not None else snap.pose
                fb_depth = req.get("fallback_depth_m")
                if fb_depth is not None and float(fb_depth) > 0.1:
                    cp, ct = compensate_ptz_with_depth(
                        ref_pose, snap.pose, float(req["pan"]), float(req["tilt"]), float(fb_depth), self.extrinsics
                    )
                else:
                    cp, ct = compensate_ptz_attitude(
                        ref_pose, snap.pose, float(req["pan"]), float(req["tilt"]), self.extrinsics,
                        "yaw_only" if slam_mode == "yaw_only" else self.controller.attitude_mode,
                        self.controller.roll_pitch_gain,
                    )
                zoom = float(req["zoom"]) if "zoom" in req else None
                st = self.bundle.ptz.move_to_position(cp, ct, zoom=zoom)
                img = self.bundle.image.grab_bgr_image()
                ann = draw_annotated_frame(
                    img,
                    "SLAM 6DoF Feedforward Fallback (No Template)",
                    f"cmd=({cp:.2f},{ct:.2f}) actual=({st.pan:.2f},{st.tilt:.2f},z={st.zoom:.1f}x)",
                )
                self._publish_debug_image(ann)
                result = {
                    "ok": True,
                    "status": "captured", "captured": True, "localized": None, "within_tolerance": None,
                    "route": "slam_feedforward_fallback",
                    "compensated_cmd": {"pan": round(cp, 2), "tilt": round(ct, 2), "zoom": zoom},
                    "final_ptz": {"pan": round(st.pan, 2), "tilt": round(st.tilt, 2), "zoom": round(st.zoom, 2)},
                }

            if self.save_dir is not None:
                ts = time.strftime("%Y%m%d_%H%M%S")
                out_img = self.save_dir / f"ros_servo_{ts}.jpg"
                try:
                    self.save_dir.mkdir(parents=True, exist_ok=True)
                    write_image(out_img, img)
                except OSError as exc:
                    result.update(ok=False, status="save_failed", saved=False, error=str(exc))
                else:
                    result.update(saved=True, saved_image=str(out_img))

            self._publish_result(result)
        except Exception as exc:
            self._node.get_logger().error(f"Visual servo request failed: {exc}")
            self._publish_result({"ok": False, "error": str(exc)})
        finally:
            self._busy_lock.release()

    def close(self) -> None:
        self.bundle.close()
        if self._extra_runtime is not None:
            self._extra_runtime.close()
