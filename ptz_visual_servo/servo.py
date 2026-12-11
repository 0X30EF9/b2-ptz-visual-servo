"""Hardware-agnostic SLAM 6DoF feedforward + staged-zoom depth-free RGB visual servo controller."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .geometry import (
    GimbalExtrinsics,
    SlamPose6DoF,
    compensate_ptz_attitude,
    compensate_ptz_from_target_3d,
    compensate_ptz_with_depth,
    interpolate_focal_px,
    pan_diff_deg,
    pixel_error_to_ptz_delta,
    wrap_deg_360,
)
from .interfaces import ImageProvider, PtzActuator, PtzState
from .storage import template_generation, write_image
from .vision import MatchResult, VisualLocalizer


@dataclass
class ServoConfig:
    """Optional reliability controls; legacy configuration values retain their defaults."""

    attitude_mode: str = "full_3d"
    roll_pitch_gain: float = 1.0
    revert_on_regression: bool = True
    regression_margin_px: float = 15.0
    max_servo_correction_deg: Optional[float] = None

    @classmethod
    def from_dict(cls, data: dict) -> "ServoConfig":
        return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})


class AlignmentGuard:
    """Track verified states at one zoom, using wrapped pan for the angular limit."""

    def __init__(self, pan: float, tilt: float, config: ServoConfig):
        self.anchor = (pan, tilt)
        self.config = config
        self.best: Optional[Tuple[float, float, float]] = None

    def exceeds(self, pan: float, tilt: float) -> bool:
        limit = self.config.max_servo_correction_deg
        return limit is not None and (
            abs(pan_diff_deg(pan, self.anchor[0])) > limit or abs(tilt - self.anchor[1]) > limit
        )

    def observe(self, pan: float, tilt: float, match: MatchResult) -> bool:
        """Return True for a failed/regressed measurement after a verified best state."""
        if self.best is not None and self.config.revert_on_regression and (
            not match.ok or match.err_px > self.best[2] + self.config.regression_margin_px
        ):
            return True
        if match.ok and (self.best is None or match.err_px < self.best[2]):
            self.best = (pan, tilt, match.err_px)
        return False

    def revert_pose(self) -> Tuple[float, float]:
        return self.best[:2] if self.best is not None else self.anchor


class SlamVisualServoController:
    """Generic controller operating strictly against PtzActuator + ImageProvider interfaces."""

    def __init__(self, ptz: PtzActuator, image: ImageProvider, cfg: dict) -> None:
        self.ptz = ptz
        self.image = image
        self.cfg = cfg
        self.extrinsics = GimbalExtrinsics.from_dict(cfg.get("extrinsics", {}))
        cam_cfg = cfg.get("camera", {})
        self.focal_curve = cam_cfg.get("focal_curve_px", {"1.0": [2588.0, 2613.0]})
        osd_boxes = cam_cfg.get("osd_mask_boxes_norm", [])
        servo_cfg = cfg.get("servo", {})
        self.servo_config = ServoConfig.from_dict(servo_cfg)
        self.attitude_mode = self.servo_config.attitude_mode
        self.roll_pitch_gain = self.servo_config.roll_pitch_gain
        self.driver_mode = str(servo_cfg.get("driver_mode", "angle_ibvs"))
        self.gain_kp = float(servo_cfg.get("gain_kp", 0.85))
        self.max_iters = int(servo_cfg.get("max_iters_per_stage", 4))
        self.converge_px_high = float(servo_cfg.get("converge_px_high_zoom", 35.0))
        self.converge_px_low = float(servo_cfg.get("converge_px_low_zoom", 55.0))
        self.max_step_deg = float(servo_cfg.get("max_step_deg", 18.0))
        self.move_tol_deg = float(cfg.get("ptz", {}).get("move_tolerance_deg", 0.15))
        self.localizer = VisualLocalizer(
            osd_boxes_norm=osd_boxes,
            work_scale=float(servo_cfg.get("work_scale", 0.5)),
            min_inliers=int(servo_cfg.get("min_homography_inliers", 14)),
            detector=str(servo_cfg.get("detector", "sift")),
            max_features=int(servo_cfg.get("max_features", 2000)),
        )

    def _resolve_driver(self, requested: Optional[str]) -> str:
        mode = str(requested or self.driver_mode).lower()
        if mode == "point_to_image" and not self.ptz.supports_point_to_image():
            # Graceful fallback for generic ROS2 / non-Hikvision gimbals
            return "angle_ibvs"
        return mode

    def _move_for_stage(self, pan: float, tilt: float, zoom: float) -> PtzState:
        state = self.ptz.move_to_position(pan, tilt, zoom=zoom, tolerance_deg=self.move_tol_deg)
        if not math.isclose(state.zoom, zoom, rel_tol=0, abs_tol=0.15):
            raise RuntimeError(f"Zoom feedback {state.zoom}x does not match requested {zoom}x")
        return state

    def teach_target(
        self,
        save_dir: Path,
        target_name: str,
        ref_pose: SlamPose6DoF,
        ref_pan: float,
        ref_tilt: float,
        zoom_stages: Sequence[float] = (1.0,),
        *,
        estimated_depth_m: Optional[float] = None,
        target_map_xyz: Optional[Sequence[float]] = None,
        frame_id: Optional[str] = None,
    ) -> dict:
        """Capture single- or multi-zoom reference templates at the ground-truth PTZ angle."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        sorted_zooms = sorted(float(v) for v in (zoom_stages or [1.0]))
        spec = {
            "target_name": target_name,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ref_slam_pose": ref_pose.to_dict(),
            "ref_ptz": {
                "pan": round(ref_pan, 2),
                "tilt": round(ref_tilt, 2),
                "target_zoom": round(max(sorted_zooms), 2),
            },
            "estimated_depth_m": estimated_depth_m,
            "target_map_xyz": list(target_map_xyz) if target_map_xyz is not None else None,
            "stages": [],
        }
        if frame_id:
            spec["frame_id"] = frame_id
        with template_generation(save_dir) as (images, manifest):
            for index, z in enumerate(sorted_zooms):
                state = self._move_for_stage(ref_pan, ref_tilt, z)
                img = self.image.grab_bgr_image()
                fname = f"{index:02d}_ref_z{z:.1f}x.jpg"
                write_image(images / fname, img)
                h, w = img.shape[:2]
                spec["stages"].append({
                    "zoom": round(state.zoom, 2),
                    "zoom_cmd": round(z, 2),
                    "pan": round(state.pan, 2),
                    "tilt": round(state.tilt, 2),
                    "image_file": (Path(images.name) / fname).as_posix(),
                    "image_width": w,
                    "image_height": h,
                    "ref_point_px": [w / 2.0, h / 2.0],
                })
            manifest.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
        return spec

    def compute_slam_feedforward(
        self,
        spec: dict,
        cur_pose: SlamPose6DoF,
        slam_mode: str = "attitude_only",
        override_depth_m: Optional[float] = None,
    ) -> Tuple[float, float, str]:
        ref_pose = SlamPose6DoF.from_dict(spec["ref_slam_pose"])
        ref_pan = float(spec["ref_ptz"]["pan"])
        ref_tilt = float(spec["ref_ptz"]["tilt"])

        if slam_mode == "none":
            return ref_pan, ref_tilt, "open_loop_no_slam"
        if slam_mode == "target_3d" and spec.get("target_map_xyz") is not None:
            p, t = compensate_ptz_from_target_3d(cur_pose, spec["target_map_xyz"], self.extrinsics)
            return p, t, "slam_6dof_target_3d"
        if slam_mode == "estimated_depth":
            depth = override_depth_m if override_depth_m is not None else spec.get("estimated_depth_m")
            if depth is not None and float(depth) > 0.1:
                p, t = compensate_ptz_with_depth(ref_pose, cur_pose, ref_pan, ref_tilt, float(depth), self.extrinsics)
                return p, t, f"slam_6dof_est_depth_{float(depth):.2f}m"
        mode = "yaw_only" if slam_mode == "yaw_only" else self.attitude_mode
        p, t = compensate_ptz_attitude(
            ref_pose, cur_pose, ref_pan, ref_tilt, self.extrinsics, mode, self.roll_pitch_gain
        )
        label = "slam_yaw_only" if mode == "yaw_only" else "slam_6dof_attitude_only"
        return p, t, label

    def aim_and_capture(
        self,
        spec_dir: Path,
        cur_pose: SlamPose6DoF,
        *,
        slam_mode: str = "attitude_only",
        enable_visual_servo: bool = True,
        driver_mode: Optional[str] = None,
        initial_ptz_bias_deg: Tuple[float, float] = (0.0, 0.0),
        camera_roll_override_deg: Optional[float] = None,
        override_depth_m: Optional[float] = None,
        frame_id: Optional[str] = None,
        source_frame: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        spec_dir = Path(spec_dir)
        spec = json.loads((spec_dir / "target_spec.json").read_text(encoding="utf-8"))
        if slam_mode != "none" and frame_id:
            reference_frame = spec.get("frame_id")
            if reference_frame and reference_frame != frame_id:
                raise ValueError(f"Reference frame {reference_frame!r} differs from current frame {frame_id!r}")
            if not reference_frame and source_frame and source_frame != frame_id:
                raise ValueError(
                    f"Legacy reference has no frame_id; current pose was transformed from {source_frame!r} "
                    f"to {frame_id!r}. Verify the reference frame or re-teach in {frame_id!r}."
                )
        stages = sorted(spec["stages"], key=lambda s: float(s["zoom_cmd"]))
        for stage in stages:
            zoom_cmd = float(stage["zoom_cmd"])
            if not math.isclose(float(stage.get("zoom", zoom_cmd)), zoom_cmd, rel_tol=0, abs_tol=0.15):
                raise ValueError(f"Re-teach {stage['image_file']}: recorded zoom differs from {zoom_cmd}x")
        final_stage = stages[-1]
        final_ref_img = cv2.imread(str(spec_dir / final_stage["image_file"]))
        if final_ref_img is None:
            raise RuntimeError(f"Cannot load reference image: {final_stage['image_file']}")

        t_start = time.monotonic()
        ff_pan, ff_tilt, ff_label = self.compute_slam_feedforward(
            spec, cur_pose, slam_mode=slam_mode, override_depth_m=override_depth_m
        )
        start_pan = wrap_deg_360(ff_pan + float(initial_ptz_bias_deg[0]))
        start_tilt = max(-90.0, min(90.0, ff_tilt + float(initial_ptz_bias_deg[1])))
        active_driver = self._resolve_driver(driver_mode)

        if camera_roll_override_deg is not None:
            cam_roll_deg = float(camera_roll_override_deg)
        else:
            cam_roll_deg, _, _ = cur_pose.rpy_deg()

        trace: List[Dict[str, Any]] = []

        if not enable_visual_servo:
            target_zoom = float(final_stage["zoom_cmd"])
            st = self._move_for_stage(start_pan, start_tilt, target_zoom)
            final_img = self.image.grab_bgr_image()
            final_match = self.localizer.locate_target(
                final_ref_img, final_img, tuple(final_stage["ref_point_px"])
            )
            elapsed = time.monotonic() - t_start
            meta = {
                "feedforward_mode": ff_label,
                "visual_servo": False,
                "driver_mode": "none",
                "initial_cmd": {"pan": round(start_pan, 2), "tilt": round(start_tilt, 2)},
                "final_ptz": {"pan": round(st.pan, 2), "tilt": round(st.tilt, 2), "zoom": round(st.zoom, 2)},
                "elapsed_sec": round(elapsed, 2),
                "final_match": _match_to_dict(final_match),
                "outcome": _capture_outcome(final_match, self.converge_px_high, require_alignment=False),
                "trace": trace,
            }
            return final_img, meta

        cur_pan, cur_tilt = start_pan, start_tilt
        last_img = None
        last_state = None
        fallback_used = False
        regression_reverted = False
        guardrail_triggered = False
        final_match = None

        for stage_idx, stage in enumerate(stages):
            z_cmd = float(stage["zoom_cmd"])
            ref_img = cv2.imread(str(spec_dir / stage["image_file"]))
            ref_pt = tuple(stage["ref_point_px"])
            is_final_stage = stage_idx == len(stages) - 1
            conv_px = self.converge_px_high if is_final_stage else self.converge_px_low

            st = self._move_for_stage(cur_pan, cur_tilt, z_cmd)
            cur_pan, cur_tilt = st.pan, st.tilt
            last_state = st

            prev_err_px: Optional[float] = None
            adaptive_gain = self.gain_kp
            guard = AlignmentGuard(cur_pan, cur_tilt, self.servo_config)
            moved_since_frame = True

            def revert_best():
                nonlocal st, cur_pan, cur_tilt, last_state, last_img, final_match, moved_since_frame
                st = self._move_for_stage(*guard.revert_pose(), z_cmd)
                cur_pan, cur_tilt = st.pan, st.tilt
                last_state = st
                last_img = self.image.grab_bgr_image()
                final_match = self.localizer.locate_target(ref_img, last_img, ref_pt)
                moved_since_frame = False

            for it in range(self.max_iters):
                frame = self.image.grab_bgr_image()
                last_img = frame
                match = self.localizer.locate_target(ref_img, frame, ref_pt)
                moved_since_frame = False
                if is_final_stage:
                    final_match = match
                    if guard.observe(cur_pan, cur_tilt, match):
                        regression_reverted = True
                        fallback_used = fallback_used or not match.ok
                        trace.append({"stage_zoom": z_cmd, "iter": it, "action": "regression_reverted",
                                      "match": _match_to_dict(match)})
                        revert_best()
                        break
                step_rec: Dict[str, Any] = {
                    "stage_zoom": z_cmd,
                    "iter": it,
                    "ptz_before": [round(cur_pan, 2), round(cur_tilt, 2), round(st.zoom, 2)],
                    "match": _match_to_dict(match),
                }

                if not match.ok:
                    step_rec["action"] = "match_failed"
                    trace.append(step_rec)
                    fallback_used = True
                    break

                if match.err_px <= conv_px:
                    step_rec["action"] = "converged"
                    trace.append(step_rec)
                    break

                if prev_err_px is not None and match.err_px > prev_err_px * 0.9:
                    adaptive_gain = max(0.35, adaptive_gain * 0.6)
                prev_err_px = match.err_px

                if active_driver == "point_to_image":
                    h_im, w_im = frame.shape[:2]
                    tx = max(0, min(w_im - 1, int(round(match.target_u))))
                    ty = max(0, min(h_im - 1, int(round(match.target_v))))
                    st = self.ptz.point_to_image(tx, ty, w_im, h_im, box_width=0, box_height=0, settle_sec=1.2)
                    d_pan = pan_diff_deg(st.pan, cur_pan)
                    d_tilt = st.tilt - cur_tilt
                    cur_pan, cur_tilt = st.pan, st.tilt
                    step_rec["action"] = "point_to_image"
                    step_rec["delta_deg"] = [round(d_pan, 2), round(d_tilt, 2)]
                    step_rec["ptz_after"] = [round(st.pan, 2), round(st.tilt, 2), round(st.zoom, 2)]
                else:
                    fx, fy = interpolate_focal_px(st.zoom, self.focal_curve)
                    d_pan, d_tilt = pixel_error_to_ptz_delta(
                        match.err_u,
                        match.err_v,
                        fx,
                        fy,
                        camera_roll_deg=cam_roll_deg,
                        gain_kp=adaptive_gain,
                        max_step_deg=self.max_step_deg,
                        extrinsics=self.extrinsics,
                    )
                    if abs(d_pan) < 0.05 and abs(d_tilt) < 0.05:
                        step_rec["action"] = "sub_resolution_stop"
                        trace.append(step_rec)
                        break
                    target_p = wrap_deg_360(cur_pan + d_pan)
                    target_t = max(-90.0, min(90.0, cur_tilt + d_tilt))
                    if is_final_stage and guard.exceeds(target_p, target_t):
                        guardrail_triggered = True
                        step_rec["action"] = "guardrail_reverted"
                        trace.append(step_rec)
                        revert_best()
                        break
                    st = self.ptz.move_to_position(target_p, target_t, zoom=None, tolerance_deg=self.move_tol_deg)
                    cur_pan, cur_tilt = st.pan, st.tilt
                    step_rec["action"] = "angle_ibvs"
                    step_rec["delta_deg"] = [round(d_pan, 2), round(d_tilt, 2)]
                    step_rec["ptz_after"] = [round(st.pan, 2), round(st.tilt, 2), round(st.zoom, 2)]

                last_state = st
                moved_since_frame = True
                trace.append(step_rec)
                if is_final_stage and guard.exceeds(cur_pan, cur_tilt):
                    guardrail_triggered = True
                    revert_best()
                    break

            if is_final_stage and (moved_since_frame or last_img is None):
                last_img = self.image.grab_bgr_image()
                last_state = self.ptz.get_position()
                final_match = self.localizer.locate_target(ref_img, last_img, ref_pt)
                if guard.observe(last_state.pan, last_state.tilt, final_match):
                    regression_reverted = True
                    fallback_used = fallback_used or not final_match.ok
                    revert_best()

        assert last_img is not None and last_state is not None
        if final_match is None:
            final_match = self.localizer.locate_target(
                final_ref_img, last_img, tuple(final_stage["ref_point_px"])
            )
        elapsed = time.monotonic() - t_start
        meta = {
            "feedforward_mode": ff_label,
            "visual_servo": True,
            "driver_mode": active_driver,
            "fallback_used": fallback_used,
            "regression_reverted": regression_reverted,
            "guardrail_triggered": guardrail_triggered,
            "initial_cmd": {"pan": round(start_pan, 2), "tilt": round(start_tilt, 2)},
            "final_ptz": {
                "pan": round(last_state.pan, 2),
                "tilt": round(last_state.tilt, 2),
                "zoom": round(last_state.zoom, 2),
            },
            "elapsed_sec": round(elapsed, 2),
            "final_match": _match_to_dict(final_match),
            "outcome": _capture_outcome(final_match, self.converge_px_high, require_alignment=True),
            "trace": trace,
        }
        return last_img, meta


def _capture_outcome(match: MatchResult, tolerance_px: float, *, require_alignment: bool) -> Dict[str, Any]:
    within_tolerance = match.err_px <= tolerance_px if match.ok else None
    if not require_alignment:
        status = "captured"
    elif not match.ok:
        status = "target_not_found"
    elif within_tolerance:
        status = "aligned"
    else:
        status = "out_of_tolerance"
    return {
        "ok": not require_alignment or within_tolerance is True,
        "captured": True,
        "localized": match.ok,
        "within_tolerance": within_tolerance,
        "tolerance_px": tolerance_px,
        "status": status,
    }


def _match_to_dict(m: MatchResult) -> Dict[str, Any]:
    return {
        "ok": m.ok,
        "method": m.method,
        "target_u": round(m.target_u, 1) if m.ok else None,
        "target_v": round(m.target_v, 1) if m.ok else None,
        "err_u": round(m.err_u, 1) if m.ok else None,
        "err_v": round(m.err_v, 1) if m.ok else None,
        "err_px": round(m.err_px, 1) if m.ok else None,
        "inliers": m.inliers,
        "total_good": m.total_good,
        "confidence": round(m.confidence, 3),
        "scale_ratio": round(m.scale_ratio, 3),
        "reason": m.reason,
    }
