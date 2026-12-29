"""Hot-configured Unitree patrol hook with offline-injectable hardware boundaries.

Return None for native execution, True after an intercepted move. Failures propagate
so the caller can log them; a partially executed move must not be blindly repeated.
"""

from __future__ import annotations

import base64
import importlib
import json
import logging
import math
import os
import shutil
import socket
import threading
import time
import urllib.error
import urllib.request
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import unquote, urlsplit, urlunsplit

import cv2
import numpy as np

from .geometry import (
    GimbalExtrinsics,
    NavTargetPose,
    SlamPose6DoF,
    compensate_ptz_attitude,
    interpolate_focal_px,
    pan_diff_deg,
    pixel_error_to_ptz_delta,
    wrap_deg_180,
    wrap_deg_360,
)
from .registry import MatchTolerances, PointFingerprint, PointFingerprintRegistry, RegistryEntry
from .slam_client import ReadOnlySlamClient
from .servo import AlignmentGuard, ServoConfig
from .storage import template_generation, write_image
from .vision import VisualLocalizer, draw_annotated_frame, make_comparison_grid
from .zoom_settle import (
    FocusSettleResult,
    ZoomSettleConfig,
    compute_roi_sharpness,
    wait_for_focus_settle,
    wait_for_zoom_arrival,
    zoom_has_changed,
    zoom_in_tolerance,
)

PROJECT_ROOT = Path(os.environ.get("PTZ_VS_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
HOOK_CONFIG_PATH = Path(os.environ.get("PTZ_VS_HOOK_CONFIG", PROJECT_ROOT / "live_hook.json"))
DEFAULT_CAM_CONFIG_PATH = PROJECT_ROOT / "config" / "unitree_b2_hikmicro.json"

_logger = logging.getLogger("ptz_visual_servo.live_hook")
_io_lock = threading.RLock()
_hook_lock = threading.RLock()


def _ensure_file_logger(runs_dir: Path) -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = (runs_dir / "live_hook.log").resolve()
    with _io_lock:
        if any(isinstance(h, RotatingFileHandler) and Path(h.baseFilename) == path for h in _logger.handlers):
            return
        handler = RotatingFileHandler(path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        _logger.addHandler(handler)
        _logger.setLevel(logging.INFO)


def _has_disk_budget(root: Path, min_free_gb: float) -> bool:
    # A failed space query must not authorize new template/image writes.
    try:
        return shutil.disk_usage(root).free / (1024 ** 3) >= min_free_gb
    except OSError:
        return False


def _save_jpeg(path: Path, img: np.ndarray, quality: int = 82) -> None:
    # Use the same checked writer as template publication.
    write_image(path, img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])


def _append_summary(runs_dir: Path, record: dict) -> None:
    with _io_lock:
        runs_dir.mkdir(parents=True, exist_ok=True)
        with (runs_dir / "summary.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def _get_shared_ros_clients(control) -> Tuple[Any, Any, Any, Any]:
    import rclpy

    node = getattr(control, "_node", None)
    if node is None:
        raise RuntimeError("PTZ_Control ROS2 node is not initialized")

    srv_mod = importlib.import_module("hikmicro_interfaces.srv")
    if not hasattr(control, "_vs_cli_img"):
        control._vs_cli_img = node.create_client(srv_mod.GetImages, "/hikmicro/get_images")
        control._vs_type_img = srv_mod.GetImages
    if not hasattr(control, "_vs_cli_p2i"):
        control._vs_cli_p2i = node.create_client(srv_mod.PointToImage, "/hikmicro/ptz/point_to_image")
        control._vs_type_p2i = srv_mod.PointToImage
    return node, rclpy, (control._vs_cli_img, control._vs_type_img), (control._vs_cli_p2i, control._vs_type_p2i)


def _call_ros(node, rclpy, client, req, timeout_sec: float = 6.0):
    deadline = time.monotonic() + timeout_sec
    if not client.wait_for_service(timeout_sec=min(3.0, timeout_sec)):
        raise RuntimeError(f"ROS2 service {client.srv_name} unavailable")
    fut = client.call_async(req)
    rclpy.spin_until_future_complete(node, fut, timeout_sec=max(0.0, deadline - time.monotonic()))
    if not fut.done():
        fut.cancel()
        raise RuntimeError(f"ROS2 service {client.srv_name} timed out")
    res = fut.result()
    if res is None:
        raise RuntimeError(f"ROS2 service {client.srv_name} timed out")
    return res


def _grab_visible(control, timeout_sec: float = 6.0) -> np.ndarray:
    node, rclpy, (cli_img, ImgSrv), _ = _get_shared_ros_clients(control)
    req = ImgSrv.Request()
    req.image_name = "vs_live_mem"
    res = _call_ros(node, rclpy, cli_img, req, timeout_sec=timeout_sec)
    if not res.success:
        raise RuntimeError(f"GetImages failed: {res.message}")
    for nm, b64 in zip(res.image_names, res.images_base64):
        if "thermal" not in nm.lower():
            arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if im is not None:
                return im
    raise RuntimeError("No visible frame in GetImages response")


def _grab_http_snapshot(url: str, *, username: str = "", password: str = "",
                        timeout_sec: float = 3.0) -> np.ndarray:
    """Fetch one camera image directly, without proxies or an RTSP session."""
    timeout_sec = float(timeout_sec)
    if timeout_sec <= 0:
        timeout_sec = 0.1
    deadline = time.monotonic() + timeout_sec
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("Invalid HTTP snapshot endpoint")
        username = username or unquote(parts.username or "")
        password = password or unquote(parts.password or "")
        # Keep the port and any IPv6 brackets, but never pass userinfo to urllib.
        host_port = parts.netloc.rsplit("@", 1)[-1]
        request_url = urlunsplit((parts.scheme, host_port, parts.path, parts.query, ""))
        handlers = [urllib.request.ProxyHandler({})]
        if username or password:
            credentials = urllib.request.HTTPPasswordMgrWithDefaultRealm()
            credentials.add_password(None, f"{parts.scheme}://{host_port}/", username, password)
            handlers.extend((urllib.request.HTTPDigestAuthHandler(credentials),
                             urllib.request.HTTPBasicAuthHandler(credentials)))
        opener = urllib.request.build_opener(*handlers)
        with opener.open(request_url, timeout=timeout_sec) as response:
            # A socket timeout alone allows a slow trickle of bytes indefinitely.
            data = bytearray()
            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError
                chunk = response.read1(64 * 1024)
                if not chunk:
                    break
                data.extend(chunk)
            if time.monotonic() >= deadline:
                raise TimeoutError
            if response.length:
                raise ValueError("Incomplete HTTP snapshot")
    except urllib.error.HTTPError as exc:
        exc.close()
        raise RuntimeError(f"HTTP snapshot failed (HTTP {exc.code})") from None
    except Exception as exc:
        # urllib may wrap connection timeouts. Never expose its URL-bearing diagnostics.
        reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        if isinstance(reason, (TimeoutError, socket.timeout)):
            raise TimeoutError("HTTP snapshot timed out") from None
        raise RuntimeError("HTTP snapshot request failed") from None

    try:
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        raise RuntimeError("Cannot decode HTTP snapshot") from None
    if frame is None or not frame.size:
        raise RuntimeError("Cannot decode HTTP snapshot")
    return frame


def _grab_rtsp(rtsp_url: str, *, timeout_sec: float = 3.0, drain_frames: int = 4) -> np.ndarray:
    """Open a short-lived stream and decode only the last grabbed frame."""
    deadline = time.monotonic() + timeout_sec
    timeout_ms = max(1, int(timeout_sec * 1000))
    cap = cv2.VideoCapture()
    try:
        # FFmpeg takes both timeouts at open. Check the total budget between blocking calls.
        if not cap.open(rtsp_url, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms,
        ]):
            raise RuntimeError("Cannot open RTSP stream")
        for _ in range(max(1, int(drain_frames))):
            if time.monotonic() >= deadline:
                raise TimeoutError("RTSP frame grab timed out")
            if not cap.grab():
                raise RuntimeError("Cannot grab RTSP frame")
        ok, frame = cap.retrieve()
        if time.monotonic() >= deadline:
            raise TimeoutError("RTSP frame grab timed out")
        if not ok or frame is None or not frame.size:
            raise RuntimeError("Cannot decode RTSP frame")
        return frame
    except cv2.error:
        # Native diagnostics may include the full source URL.
        raise RuntimeError("OpenCV RTSP capture failed") from None
    finally:
        cap.release()


def _call_point_to_image(control, u: float, v: float, w: int, h: int, settle_sec: float = 1.0,
                         timeout_sec: float = 5.0) -> dict:
    node, rclpy, _, (cli_p2i, P2ISrv) = _get_shared_ros_clients(control)
    req = P2ISrv.Request()
    req.x = max(0, min(w - 1, int(round(u))))
    req.y = max(0, min(h - 1, int(round(v))))
    req.image_width = int(w)
    req.image_height = int(h)
    req.box_width = 0
    req.box_height = 0
    res = _call_ros(node, rclpy, cli_p2i, req, timeout_sec=timeout_sec)
    if not res.success:
        raise RuntimeError(f"PointToImage failed: {res.message}")
    if settle_sec > 0:
        time.sleep(settle_sec)
    pos = control.get_current_position()
    if pos is None:
        raise RuntimeError("Cannot read PTZ position after PointToImage")
    return pos


def _move_ptz_precise(
    control,
    pan: float,
    tilt: float,
    zoom: Optional[float],
    *,
    tol: float = 0.15,
    timeout: float = 8.0,
    settle_sec: float = 0.7,
    zoom_settle_cfg: Optional[ZoomSettleConfig] = None,
    grab_frame=None,
    wait_focus: bool = False,
    settle_result_out: Optional[dict] = None,
) -> dict:
    clock = time.perf_counter
    deadline = clock() + timeout
    zcfg = zoom_settle_cfg or ZoomSettleConfig()
    pan = wrap_deg_360(pan)
    tilt = max(-90.0, min(90.0, float(tilt)))
    set_zoom = zoom is not None
    z_val = float(zoom) if set_zoom else 1.0
    zoom_changed = set_zoom
    if set_zoom:
        try:
            prev_pos = control.get_current_position()
            if prev_pos is not None:
                zoom_changed = zoom_has_changed(float(prev_pos["zoom"]), z_val, zcfg)
        except Exception:
            # Missing pre-move feedback must never enable the unchanged-zoom shortcut.
            zoom_changed = True

    def send_move():
        remaining = deadline - clock()
        if remaining <= 0:
            return False
        return control.ptz_control(
            mode="angle", pan=pan, tilt=tilt, zoom=z_val, set_zoom=set_zoom,
            wait_arrival=True, tolerance=tol, timeout=remaining,
        )

    ok = send_move()
    if not ok and clock() < deadline:
        tol = max(tol, 0.3)
        ok = send_move()
    if not ok:
        raise RuntimeError("PTZ move did not reach the requested position")

    # PTZ_Control.wait_arrival confirms angles only. Lens travel and the
    # subsequent SEMIAUTOMATIC focus sweep share the original move deadline.
    zoom_wait = 0.0
    if zoom_changed:
        _, zoom_wait = wait_for_zoom_arrival(
            control.get_current_position, z_val, target_pan=pan, target_tilt=tilt,
            angle_tol=tol, deadline=deadline, retry_cmd=send_move, cfg=zcfg,
            clock=clock, sleep=time.sleep,
        )
    if zoom_changed and wait_focus:
        focus = wait_for_focus_settle(grab_frame, deadline=deadline, cfg=zcfg, clock=clock, sleep=time.sleep)
    else:
        reason = "off" if zoom_changed else "skipped_no_zoom_change"
        focus = FocusSettleResult(None, 0.0, reason, 0, None)
        if not zoom_changed and zoom_settle_cfg is not None:
            settle_sec = zcfg.no_zoom_settle_sec
        delay = min(settle_sec, deadline - clock())
        if delay > 0:
            time.sleep(delay)

    pos = control.get_current_position()
    if pos is None:
        raise RuntimeError("Cannot verify PTZ position after move")
    if set_zoom and not zoom_in_tolerance(float(pos["zoom"]), z_val, zcfg.zoom_tolerance):
        raise RuntimeError("PTZ zoom feedback differs from requested zoom")
    if settle_result_out is not None:
        settle_result_out.update(
            settled_frame=focus.frame, zoom_wait_sec=zoom_wait, focus_wait_sec=focus.elapsed_sec,
            focus_reason=focus.reason, focus_frames_checked=focus.frames_checked,
        )
    return pos


def _clamp_delta(delta: float, limit: float) -> float:
    return max(-limit, min(limit, delta))


class LiveInspectionHook:
    """One invocation's state. Injected callbacks have the production helpers' signatures.

    The deadline bounds optional work and new corrections. An in-flight hardware
    call or a safety revert/verification may finish after it; no unsafe cancellation
    of physical motion is attempted. Configuration is reloaded on each handle().
    """

    def __init__(self, *, slam_client=None, grab_visible=None, grab_http_snapshot=None, grab_rtsp=None,
                 call_point_to_image=None, move_ptz=None, hook_config_path=None, cam_config_path=None,
                 project_root=None, localizer=None, clock=None):
        self.root = Path(project_root or os.environ.get("PTZ_VS_PROJECT_ROOT", PROJECT_ROOT)).resolve()
        explicit = hook_config_path or os.environ.get("PTZ_VS_HOOK_CONFIG")
        self.hook_path = Path(explicit) if explicit else self.root / "live_hook.json"
        if not explicit and not self.hook_path.is_file():
            self.hook_path = self.root / "config" / "live_hook.json"
        self.cam_path = Path(cam_config_path) if cam_config_path else self.root / "config" / "unitree_b2_hikmicro.json"
        self.slam = slam_client
        self.grab = grab_visible or _grab_visible
        self.grab_http_snapshot = grab_http_snapshot or _grab_http_snapshot
        self.grab_rtsp = grab_rtsp or _grab_rtsp
        self.p2i = call_point_to_image or _call_point_to_image
        self.move = move_ptz or _move_ptz_precise
        self.localizer = localizer
        self.clock = clock or time.monotonic
        self.record = None
        self._settled_frame = None

    def remaining(self):
        return self.budget - (self.clock() - self.started)

    def _move(self, control, pan, tilt, zoom, **kwargs):
        self._settled_frame = None
        kwargs.setdefault("timeout", max(0.1, min(self.move_timeout_cap, self.remaining())))
        if self.move is not _move_ptz_precise:
            return self.move(control, pan, tilt, zoom, **kwargs)

        result = {}
        pos = self.move(
            control, pan, tilt, zoom, zoom_settle_cfg=self.zoom_settle_cfg, wait_focus=True,
            grab_frame=self._snapshot if self.snapshot_url else None, settle_result_out=result, **kwargs,
        )
        self._settled_frame = result["settled_frame"]
        if zoom is not None:
            self._zoom_wait_sec += result["zoom_wait_sec"]
            self._focus_wait_sec += result["focus_wait_sec"]
            self._focus_frames_checked += result["focus_frames_checked"]
            # Later angle-only corrections must not obscure the last optical result.
            if self._focus_reason is None or result["focus_reason"] != "skipped_no_zoom_change":
                self._focus_reason = result["focus_reason"]
        return pos

    def _snapshot(self, timeout_sec):
        return self.grab_http_snapshot(
            self.snapshot_url, username=self.snapshot_username, password=self.snapshot_password,
            timeout_sec=min(timeout_sec, self.http_snapshot_timeout_sec),
        )

    def _grab(self, control, *, required=False):
        if self._settled_frame is not None:
            frame, self._settled_frame = self._settled_frame, None
            self.image_source_used = "http_snapshot"
            return frame

        def timeout(limit):
            return limit if required else max(0.1, min(limit, self.remaining()))

        failed_source = None
        if self.snapshot_url:
            try:
                frame = self._snapshot(timeout(self.http_snapshot_timeout_sec))
            except Exception as exc:
                if self.image_source != "auto":
                    raise
                _logger.warning("HTTP snapshot failed (%s), trying next source", type(exc).__name__)
                failed_source = "http_snapshot"
            else:
                self.image_source_used = "http_snapshot"
                return frame
        if self.rtsp_url:
            try:
                frame = self.grab_rtsp(self.rtsp_url, timeout_sec=timeout(3.0),
                                       drain_frames=int(self.cfg.get("rtsp_drain_frames", 4)))
            except Exception as exc:
                if self.image_source != "auto":
                    raise
                _logger.warning("RTSP grab failed (%s), falling back to ROS service", type(exc).__name__)
                failed_source = failed_source or "rtsp"
            else:
                self.image_source_used = "http_snapshot_fallback_rtsp" if failed_source else "rtsp"
                return frame
        frame = self.grab(control, timeout_sec=timeout(6.0))
        self.image_source_used = f"{failed_source}_fallback_ros_service" if failed_source else "ros_service"
        return frame

    def _save(self, path, image):
        _save_jpeg(path, image, int(self.cfg.get("jpeg_quality", 82)))

    def _before_allowed(self):
        # Reserve a complete capture/move estimate in addition to servo time.
        cost = float(self.cfg.get("before_capture_estimate_sec", 6.0))
        return self.remaining() > self.min_servo_budget + cost

    def handle(self, ops, input_data):
        self._settled_frame = None
        self._zoom_wait_sec = self._focus_wait_sec = 0.0
        self._focus_frames_checked = 0
        self._focus_reason = None
        if not self.hook_path.is_file():
            return None
        self.cfg = cfg = json.loads(self.hook_path.read_text(encoding="utf-8"))
        if not cfg.get("enabled", False):
            return None
        data = input_data or {}
        pan, tilt = float(data.get("pan", 0)), float(data.get("tilt", 0))
        set_zoom = bool(data.get("set_zoom", False))
        zoom = max(1.0, float(data.get("zoom", 1) or 1))
        if (not set_zoom and abs(pan) < 0.1 and abs(tilt) < 0.1) or (
            set_zoom and zoom < float(cfg.get("min_zoom_to_intercept", 1.0))
        ):
            return None

        self.started = self.clock()
        self.zoom_settle_cfg = ZoomSettleConfig.from_dict(cfg)
        self.budget = float(cfg.get("max_hook_budget_sec", 12.0))
        self.min_servo_budget = float(cfg.get("min_servo_budget_sec", 6.0))
        self.move_timeout_cap = float(cfg.get("move_timeout_cap_sec", 12.0))
        caller_timeout = data.get("timeout")
        if isinstance(caller_timeout, (int, float)) and not isinstance(caller_timeout, bool) and caller_timeout > 0:
            self.move_timeout_cap = min(self.move_timeout_cap, max(8.0, caller_timeout - 2.0))
        self.image_source = cfg.get("image_source", "ros_service")
        if self.image_source not in ("ros_service", "http_snapshot", "rtsp", "auto"):
            raise ValueError("image_source must be ros_service, http_snapshot, rtsp or auto")
        self.image_source_used = None
        self.snapshot_url = ""
        if self.image_source in ("http_snapshot", "auto"):
            self.snapshot_url = (os.environ.get("PTZ_VS_SNAPSHOT_URL") or cfg.get("snapshot_url") or "").strip()
            if self.image_source == "http_snapshot" and not self.snapshot_url:
                raise ValueError("http_snapshot requires PTZ_VS_SNAPSHOT_URL or snapshot_url")
            self.snapshot_username = os.environ.get("PTZ_VS_SNAPSHOT_USERNAME", cfg.get("snapshot_username") or "")
            self.snapshot_password = os.environ.get("PTZ_VS_SNAPSHOT_PASSWORD", cfg.get("snapshot_password") or "")
            self.http_snapshot_timeout_sec = float(cfg.get("http_snapshot_timeout_sec", 3.0))
        self.rtsp_url = ""
        if self.image_source in ("rtsp", "auto"):
            self.rtsp_url = (os.environ.get("PTZ_VS_RTSP_URL") or cfg.get("rtsp_url") or "").strip()
            if self.image_source == "rtsp" and not self.rtsp_url:
                raise ValueError("RTSP requires PTZ_VS_RTSP_URL or rtsp_url")
        self.runs = self.root / "captures" / "live_runs"
        _ensure_file_logger(self.runs)
        cam = json.loads(self.cam_path.read_text(encoding="utf-8"))
        self.extrinsics = GimbalExtrinsics.from_dict(cam.get("extrinsics", {}))
        self.focal = cam.get("camera", {}).get("focal_curve_px", {"1": [2588, 2613]})
        self.loc = self.localizer or VisualLocalizer(
            osd_boxes_norm=cam.get("camera", {}).get("osd_mask_boxes_norm", []),
            work_scale=float(cfg.get("work_scale", 0.5)), min_inliers=12, detector="sift",
        )
        slam = self.slam
        if slam is None:
            slam_url = cfg.get("slam_ws_url", cam.get("pose", {}).get("ws_url"))
            slam = ReadOnlySlamClient(
                timeout_sec=max(0.1, min(2.0, self.remaining())),
                **({"ws_url": str(slam_url)} if slam_url is not None else {}),
            )
        pose, safety = slam.get_pose_and_safety()
        roll, pitch, yaw = pose.rpy_deg()
        tp = safety.get("target_pose")
        if isinstance(tp, dict):
            nx, ny = float(tp["x"]), float(tp["y"])
            nyaw = float(tp.get("yaw_deg", math.degrees(float(tp.get("yaw_rad", 0)))))
            dist = math.hypot(pose.x - nx, pose.y - ny)
            yaw_err = wrap_deg_180(yaw - nyaw)
            valid = dist <= float(cfg.get("max_target_pose_dist_m", 0.8))
            nominal = NavTargetPose(nx, ny, float(tp.get("z", 0)), math.radians(nyaw)).to_slam_pose()
        else:
            nx, ny, nyaw, dist, yaw_err, valid, nominal = pose.x, pose.y, yaw, 0.0, 0.0, False, pose
        query = PointFingerprint(nx, ny, nyaw, pan, tilt, zoom if set_zoom else 1.0)
        registry = PointFingerprintRegistry(self.root / "captures" / "live_point_registry.json")
        strict = MatchTolerances.strict_patrol()
        tol = MatchTolerances(**{
            name: float(cfg.get("fp_" + name, getattr(strict, name)))
            for name in ("nav_pos_m", "nav_yaw_deg", "pan_deg", "tilt_deg", "zoom")
        })
        hit = registry.lookup(query, tol)
        save = _has_disk_budget(self.root, float(cfg.get("min_free_disk_gb", 5.0)))
        # Unique suffix prevents simultaneous/repeated same-second runs overwriting images.
        from uuid import uuid4
        tag = time.strftime("%Y%m%d/%H%M%S") + f"_p{pan:.1f}_t{tilt:.1f}_z{zoom:.1f}_{uuid4().hex[:8]}"
        out = self.runs / tag
        if save:
            out.mkdir(parents=True, exist_ok=True)
        record = {
            "schema_version": 2, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": tag,
            "cmd_pan": pan, "cmd_tilt": tilt, "cmd_zoom": zoom if set_zoom else None,
            "nav_dist_m": round(dist, 4), "nav_yaw_err_deg": round(yaw_err, 2),
            "roll_deg": round(roll, 2), "pitch_deg": round(pitch, 2),
            "nav_target_valid": valid, "disk_save_enabled": save,
            "attitude_mode": cfg.get("attitude_mode", "yaw_only"),
            "roll_pitch_gain": float(cfg.get("roll_pitch_gain", 0.0)),
        }
        control = ops.control
        servo_min = float(cfg.get("visual_servo_min_zoom", 1.8))
        save_before = save and bool(cfg.get("save_before_comparison", False))
        # The fingerprint describes the nominal target even if navigation never started.
        if hit is not None and valid and (not set_zoom or zoom >= servo_min):
            self._hit(control, hit, pose, roll, pan, tilt, zoom, set_zoom, save, save_before, out, record)
        else:
            self._new(control, registry, hit, query, pose, nominal, valid, dist, yaw_err, roll, pitch,
                      pan, tilt, zoom, set_zoom, servo_min, save, save_before, out, record)
        if self.image_source_used is not None:
            record["image_source_used"] = self.image_source_used
        if self._focus_reason is not None:
            record.update(
                zoom_wait_sec=round(self._zoom_wait_sec, 3), focus_wait_sec=round(self._focus_wait_sec, 3),
                focus_reason=self._focus_reason, focus_frames_checked=self._focus_frames_checked,
            )
        record["elapsed_sec"] = round(self.clock() - self.started, 2)
        record["budget_exceeded"] = self.remaining() < 0
        self.record = record
        if save:
            (out / "meta.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        _append_summary(self.runs, record)
        _logger.info("[%s] outcome=%s elapsed=%.2fs", record["route"], record["outcome"], record["elapsed_sec"])
        return True

    def _feedforward(self, ref, pose, pan, tilt, limit):
        cfg = self.cfg
        fp, ft = compensate_ptz_attitude(
            ref, pose, pan, tilt, self.extrinsics,
            attitude_mode=str(cfg.get("attitude_mode", "yaw_only")),
            roll_pitch_gain=float(cfg.get("roll_pitch_gain", 0.0)),
        )
        dp, dt = _clamp_delta(pan_diff_deg(fp, pan), limit), _clamp_delta(ft - tilt, limit)
        return wrap_deg_360(pan + dp), max(-90.0, min(90.0, tilt + dt)), [round(dp, 2), round(dt, 2)]

    def _hit(self, control, hit, pose, roll, pan, tilt, zoom, set_zoom, save, save_before, out, record):
        entry, metrics = hit
        spec_dir = Path(entry.spec_dir)
        if not spec_dir.is_absolute():
            spec_dir = self.root / spec_dir
        spec = json.loads((spec_dir / "target_spec.json").read_text(encoding="utf-8"))
        stages = sorted(spec["stages"], key=lambda s: float(s["zoom_cmd"]))
        if not stages:
            raise ValueError("Reference has no stages")
        # Reject bad legacy zoom records before moving, as in the core controller.
        refs = []
        for stage in stages:
            z = float(stage["zoom_cmd"])
            if not zoom_in_tolerance(float(stage.get("zoom", z)), z, self.zoom_settle_cfg.zoom_tolerance):
                raise ValueError("Re-teach reference: recorded zoom differs from command")
            ref_path = spec_dir / stage["image_file"]
            img = cv2.imread(str(ref_path)) if ref_path.is_file() else None
            if img is None:
                raise OSError(f"Cannot load reference {stage['image_file']}")
            refs.append(img)
        ff_pan, ff_tilt, delta = self._feedforward(
            SlamPose6DoF.from_dict(spec["ref_slam_pose"]), pose,
            float(spec["ref_ptz"]["pan"]), float(spec["ref_ptz"]["tilt"]),
            float(self.cfg.get("max_feedforward_deg", 8.0)),
        )
        before_img = before_match = None
        if save_before and self._before_allowed():
            self._move(control, pan, tilt, zoom if set_zoom else None)
            before_img = self._grab(control)
            before_match = self.loc.locate_target(refs[-1], before_img, tuple(stages[-1]["ref_point_px"]))
            self._save(out / "01_before_open_loop.jpg", before_img)

        cur_p, cur_t = ff_pan, ff_tilt
        last_img = last_match = final_pos = None
        trace = []
        guardrail = regression = False
        for idx, (stage, ref_img) in enumerate(zip(stages, refs)):
            is_final = idx == len(stages) - 1
            # Lower zoom and diagnostics cannot consume the reserved final-stage budget.
            if not is_final and self.remaining() <= self.min_servo_budget:
                continue
            z = zoom if is_final and set_zoom else float(stage["zoom_cmd"])
            ref_pt = tuple(stage["ref_point_px"])
            final_pos = self._move(control, cur_p, cur_t, z)
            cur_p, cur_t = float(final_pos["pan"]), float(final_pos["tilt"])
            guard = AlignmentGuard(ff_pan, ff_tilt, ServoConfig(
                revert_on_regression=is_final and bool(self.cfg.get("revert_on_regression", True)),
                regression_margin_px=float(self.cfg.get("regression_margin_px", 15.0)),
                max_servo_correction_deg=self.cfg.get("max_servo_correction_deg", 6.0),
            ))
            last_img = last_match = None
            dirty = True

            def verify(*, required=False):
                nonlocal last_img, last_match, dirty
                last_img = self._grab(control, required=required)
                last_match = self.loc.locate_target(ref_img, last_img, ref_pt)
                dirty = False
                return guard.observe(cur_p, cur_t, last_match)

            def revert():
                nonlocal final_pos, cur_p, cur_t
                # Safety recovery gets a complete service timeout even if the
                # optional-work deadline expired during the preceding correction.
                final_pos = self._move(control, *guard.revert_pose(), z, timeout=self.move_timeout_cap)
                cur_p, cur_t = float(final_pos["pan"]), float(final_pos["tilt"])
                verify(required=True)

            iterations = max(1, int(self.cfg.get("max_iters_final" if is_final else "max_iters_low", 2 if is_final else 1)))
            for it in range(iterations):
                if self.remaining() <= 0:
                    break
                # Even a very small positive budget permits the first final measurement.
                regressed = verify()
                m = last_match
                trace.append({"z": z, "it": it, "ok": m.ok,
                              "px": round(m.err_px, 1) if m.ok else None, "inl": m.inliers})
                if regressed:
                    regression = True
                    revert()
                    break
                if not m.ok or m.err_px <= (35.0 if is_final else 55.0) or self.remaining() <= 0:
                    break
                if self.cfg.get("driver_mode", "point_to_image") == "point_to_image":
                    h, w = last_img.shape[:2]
                    self._settled_frame = None
                    final_pos = self.p2i(control, m.target_u, m.target_v, w, h,
                                         settle_sec=min(0.9, max(0.0, self.remaining())),
                                         timeout_sec=max(0.1, min(5.0, self.remaining())))
                    cp, ct = float(final_pos["pan"]), float(final_pos["tilt"])
                else:
                    fx, fy = interpolate_focal_px(float(final_pos["zoom"]), self.focal)
                    dp, dt = pixel_error_to_ptz_delta(m.err_u, m.err_v, fx, fy,
                                                     camera_roll_deg=roll, gain_kp=0.85,
                                                     extrinsics=self.extrinsics)
                    cp, ct = wrap_deg_360(cur_p + dp), max(-90.0, min(90.0, cur_t + dt))
                if guard.exceeds(cp, ct):
                    guardrail = True
                    revert()
                    break
                if self.cfg.get("driver_mode", "point_to_image") != "point_to_image":
                    final_pos = self._move(control, cp, ct, None)
                cur_p, cur_t = float(final_pos["pan"]), float(final_pos["tilt"])
                dirty = True
            # A correction must be verified even if it was the last allowed step.
            # Converged/stationary frames are reused without another service call.
            if dirty and verify(required=True):
                regression = True
                revert()

        final_zoom = zoom if set_zoom else float(stages[-1]["zoom_cmd"])
        if not zoom_in_tolerance(float(final_pos["zoom"]), final_zoom, self.zoom_settle_cfg.zoom_tolerance):
            final_pos = self._move(control, cur_p, cur_t, final_zoom, timeout=self.move_timeout_cap)
            last_img = self._grab(control, required=True)
            last_match = self.loc.locate_target(refs[-1], last_img, tuple(stages[-1]["ref_point_px"]))
            if guard.observe(cur_p, cur_t, last_match):
                regression = True
                final_pos = self._move(control, *guard.revert_pose(), final_zoom, timeout=self.move_timeout_cap)
                last_img = self._grab(control, required=True)
                last_match = self.loc.locate_target(refs[-1], last_img, tuple(stages[-1]["ref_point_px"]))
        after = last_match.err_px if last_match.ok else None
        outcome = ("guardrail_reverted" if guardrail else "regression_reverted" if regression else
                   "target_not_found" if not last_match.ok else "aligned" if after <= 35 else "out_of_tolerance")
        record.update(route="registry_hit_visual_servo", outcome=outcome, point_id=entry.point_id,
                      fp_score=metrics.get("score"), slam_ff_delta_deg=delta,
                      guardrail_triggered=guardrail, regression_reverted=regression,
                      before_err_px=round(before_match.err_px, 1) if before_match and before_match.ok else None,
                      after_err_px=round(after, 1) if after is not None else None,
                      final_match_ok=last_match.ok, final_match_reason=last_match.reason,
                      final_ptz=final_pos, trace=trace)
        self._maybe_refresh_template(
            entry, spec_dir, spec, stages, refs, last_img,
            outcome, after, guardrail, regression, save, record,
        )
        if save:
            self._save(out / "02_after_visual_servo.jpg", last_img)
            if before_img is not None:
                grid = make_comparison_grid([
                    ("before", draw_annotated_frame(before_img, "Open-loop", "Diagnostic", match=before_match)),
                    ("after", draw_annotated_frame(last_img, "Visual servo", outcome, match=last_match)),
                ], cols=2, panel_width=960)
                self._save(out / "compare_before_after.jpg", grid)

    def _maybe_refresh_template(
        self, entry, spec_dir, spec, stages, refs, last_img,
        outcome, after, guardrail, regression, save, record,
    ):
        if not (
            bool(self.cfg.get("template_refresh_on_sharp_align", True))
            and save
            and outcome == "aligned"
            and after is not None
            and after <= float(self.cfg.get("template_refresh_max_err_px", 25.0))
            and not guardrail
            and not regression
            and str(entry.note or "").startswith("auto-learned")
            and self._focus_reason != "grab_error_fallback"
            and last_img is not None
        ):
            return
        try:
            ref_sharp, _ = compute_roi_sharpness(refs[-1])
            cur_sharp, _ = compute_roi_sharpness(last_img)
            min_sharp = float(self.cfg.get("template_refresh_min_sharpness", 500.0))
            sharp_ratio = float(self.cfg.get("template_refresh_sharpness_ratio", 2.0))
            if cur_sharp < max(min_sharp, ref_sharp * sharp_ratio):
                return
            sharp_pair = [round(ref_sharp, 1), round(cur_sharp, 1)]
            updated_spec = dict(spec)
            updated_stages = []
            with template_generation(spec_dir) as (images, manifest):
                for idx, stage in enumerate(stages):
                    stage_copy = dict(stage)
                    if idx < len(stages) - 1:
                        suffix = Path(stage["image_file"]).suffix or ".jpg"
                        filename = f"{idx:02d}_ref{suffix}"
                        shutil.copy2(spec_dir / stage["image_file"], images / filename)
                        stage_copy["image_file"] = (Path(images.name) / filename).as_posix()
                    else:
                        filename = f"{idx:02d}_ref.jpg"
                        write_image(images / filename, last_img)
                        h, w = last_img.shape[:2]
                        stage_copy["image_file"] = (Path(images.name) / filename).as_posix()
                        stage_copy["image_width"] = w
                        stage_copy["image_height"] = h
                        stage_copy["ref_point_px"] = [w / 2, h / 2]
                    updated_stages.append(stage_copy)
                updated_spec["stages"] = updated_stages
                updated_spec["refreshed_at"] = record["timestamp"]
                updated_spec["refreshed_sharpness"] = sharp_pair
                manifest.write_text(json.dumps(updated_spec, indent=2, ensure_ascii=False), encoding="utf-8")
            record["template_refreshed"] = True
            record["template_refresh_sharpness"] = sharp_pair
        except Exception as exc:
            _logger.warning("Template auto-refresh failed for %s: %s", entry.point_id, exc)

    def _new(self, control, registry, hit, query, pose, nominal, valid, dist, yaw_err, roll, pitch,
             pan, tilt, zoom, set_zoom, servo_min, save, save_before, out, record):
        if valid:
            cp, ct, delta = self._feedforward(nominal, pose, pan, tilt, min(6.0, float(self.cfg.get("max_feedforward_deg", 8.0))))
        else:
            cp, ct, delta = wrap_deg_360(pan), max(-90.0, min(90.0, tilt)), [0.0, 0.0]
        learn = (self.cfg.get("auto_learn", True) and hit is None and save and set_zoom and zoom >= servo_min
                 and valid and dist <= float(self.cfg.get("learn_max_nav_dist_m", 0.15))
                 and abs(yaw_err) <= float(self.cfg.get("learn_max_yaw_err_deg", 3.5))
                 and max(abs(roll), abs(pitch)) <= float(self.cfg.get("learn_max_tilt_deg", 4.0)))
        low = low_pos = None
        if learn and zoom >= 3.0 and self._before_allowed():
            low_z = round(max(1.5, min(2.0, zoom / 2.0)), 1)
            low_pos = self._move(control, cp, ct, low_z)
            low = self._grab(control)
        before = None
        if save_before and max(abs(d) for d in delta) >= 0.25 and self._before_allowed():
            self._move(control, pan, tilt, zoom if set_zoom else None)
            before = self._grab(control)
            self._save(out / "01_before_open_loop.jpg", before)
        final_pos = self._move(control, cp, ct, zoom if set_zoom else None)
        after = self._grab(control) if save or learn else None
        if after is not None and save:
            self._save(out / "02_after_slam_ff.jpg", after)
        shift = None
        if before is not None and after is not None:
            match = self.loc.locate_target(after, before)
            shift = round(match.err_px, 1) if match.ok else None
        learned_id = None
        if learn and after is not None:
            learned_id = "pt_" + record["tag"].replace("/", "_")
            spec_dir = self.root / "captures" / "live_specs" / learned_id
            spec_dir.mkdir(parents=True, exist_ok=True)
            spec = {"target_name": learned_id, "created_at": record["timestamp"],
                    "ref_slam_pose": pose.to_dict(),
                    "ref_ptz": {"pan": final_pos["pan"], "tilt": final_pos["tilt"], "target_zoom": zoom},
                    "stages": []}
            with template_generation(spec_dir) as (images, manifest):
                frames = [(low, low_pos)] if low is not None else []
                frames.append((after, final_pos))
                for idx, (img, pos) in enumerate(frames):
                    filename = f"{idx:02d}_ref.jpg"
                    write_image(images / filename, img)
                    h, w = img.shape[:2]
                    spec["stages"].append({"zoom": float(pos["zoom"]),
                        "zoom_cmd": zoom if idx == len(frames) - 1 else low_z,
                        "pan": pos["pan"], "tilt": pos["tilt"],
                        "image_file": (Path(images.name) / filename).as_posix(),
                        "image_width": w, "image_height": h, "ref_point_px": [w / 2, h / 2]})
                manifest.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
            # The registry never points at an unpublished/partially written template.
            registry.register(RegistryEntry(learned_id, str(spec_dir), query,
                                            f"auto-learned nav_dist={dist:.3f}m yaw_err={yaw_err:+.2f}deg"))
        route = "slam_ff_autolearn" if learned_id else "slam_ff_only"
        record.update(route=route, outcome=route, point_id=learned_id,
                      slam_ff_delta_deg=delta, ff_shift_px=shift, final_ptz=final_pos)


def handle_move_to_angle(ops, input_data: Dict[str, Any], **dependencies) -> Optional[bool]:
    """Drop-in scheduler entry point; optional keyword dependencies enable offline tests."""
    with _hook_lock:
        return LiveInspectionHook(**dependencies).handle(ops, input_data)


