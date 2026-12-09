"""SLAM 6DoF feedforward + staged-zoom depth-free RGB visual servo controller."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .geometry import (
    GimbalExtrinsics,
    SlamPose6DoF,
    compensate_ptz_attitude_only,
    compensate_ptz_from_target_3d,
    compensate_ptz_with_depth,
    interpolate_focal_px,
    pan_diff_deg,
    pixel_error_to_ptz_delta,
    wrap_deg_360,
)
from .ptz_ros_client import PtzRosClient, PtzState
from .vision import MatchResult, VisualLocalizer


class SlamVisualServoController:
    def __init__(self, ptz: PtzRosClient, cfg: dict) -> None:
        self.ptz = ptz
        self.cfg = cfg
        self.extrinsics = GimbalExtrinsics.from_dict(cfg.get("extrinsics", {}))
        cam_cfg = cfg.get("camera", {})
        self.focal_curve = cam_cfg.get("focal_curve_px", {"1.0": [2588.0, 2613.0]})
        osd_boxes = cam_cfg.get("osd_mask_boxes_norm", [])
        servo_cfg = cfg.get("servo", {})
        self.driver_mode = str(servo_cfg.get("driver_mode", "angle_ibvs"))
        self.gain_kp = float(servo_cfg.get("gain_kp", 0.85))
        self.max_iters = int(servo_cfg.get("max_iters_per_stage", 4))
        self.converge_px_high = float(servo_cfg.get("converge_px_high_zoom", 35.0))
        self.converge_px_low = float(servo_cfg.get("converge_px_low_zoom", 55.0))
        self.max_step_deg = float(servo_cfg.get("max_step_deg", 18.0))
        self.localizer = VisualLocalizer(
            osd_boxes_norm=osd_boxes,
            work_scale=float(servo_cfg.get("work_scale", 0.5)),
            min_inliers=int(servo_cfg.get("min_homography_inliers", 14)),
        )

    def teach_target(
        self,
        save_dir: Path,
        target_name: str,
        ref_pose: SlamPose6DoF,
        ref_pan: float,
        ref_tilt: float,
        zoom_stages: Sequence[float],
        *,
        estimated_depth_m: Optional[float] = None,
        target_map_xyz: Optional[Sequence[float]] = None,
    ) -> dict:
        """Capture multi-zoom reference templates at the ground-truth PTZ pointing direction."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        stages_meta = []

        for z in sorted(float(v) for v in zoom_stages):
            state = self.ptz.move_to_position(ref_pan, ref_tilt, zoom=z, tolerance_deg=0.15)
            img = self.ptz.grab_visible_image()
            fname = f"ref_z{z:.1f}x.jpg"
            fpath = save_dir / fname
            cv2.imwrite(str(fpath), img)
            h, w = img.shape[:2]
            stages_meta.append(
                {
                    "zoom": round(state.zoom, 2),
                    "zoom_cmd": round(z, 2),
                    "pan": round(state.pan, 2),
                    "tilt": round(state.tilt, 2),
                    "image_file": fname,
                    "image_width": w,
                    "image_height": h,
                    "ref_point_px": [w / 2.0, h / 2.0],
                }
            )

        spec = {
            "target_name": target_name,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ref_slam_pose": ref_pose.to_dict(),
            "ref_ptz": {
                "pan": round(ref_pan, 2),
                "tilt": round(ref_tilt, 2),
                "target_zoom": round(max(float(z) for z in zoom_stages), 2),
            },
            "estimated_depth_m": estimated_depth_m,
            "target_map_xyz": list(target_map_xyz) if target_map_xyz is not None else None,
            "stages": stages_meta,
        }
        (save_dir / "target_spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
        return spec

    def compute_slam_feedforward(
        self,
        spec: dict,
        cur_pose: SlamPose6DoF,
        slam_mode: str = "attitude_only",
        override_depth_m: Optional[float] = None,
    ) -> Tuple[float, float, str]:
        """Compute feedforward PTZ (pan, tilt) from SLAM 6DoF pose."""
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
        p, t = compensate_ptz_attitude_only(ref_pose, cur_pose, ref_pan, ref_tilt, self.extrinsics)
        return p, t, "slam_6dof_attitude_only"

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
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Execute SLAM feedforward + optional staged-zoom RGB visual servoing, then capture."""
        spec_dir = Path(spec_dir)
        spec = json.loads((spec_dir / "target_spec.json").read_text(encoding="utf-8"))
        stages = sorted(spec["stages"], key=lambda s: float(s["zoom_cmd"]))
        final_stage = stages[-1]
        final_ref_img = cv2.imread(str(spec_dir / final_stage["image_file"]))
        if final_ref_img is None:
            raise RuntimeError(f"Cannot load reference image: {final_stage['image_file']}")

        t_start = time.monotonic()
        ff_pan, ff_tilt, ff_label = self.compute_slam_feedforward(
            spec, cur_pose, slam_mode=slam_mode, override_depth_m=override_depth_m
        )
        # Apply optional bias (used in stationary benchmarks to represent unmodeled translation/extrinsic error)
        start_pan = wrap_deg_360(ff_pan + float(initial_ptz_bias_deg[0]))
        start_tilt = max(-90.0, min(90.0, ff_tilt + float(initial_ptz_bias_deg[1])))
        active_driver = driver_mode or self.driver_mode

        if camera_roll_override_deg is not None:
            cam_roll_deg = float(camera_roll_override_deg)
        else:
            cam_roll_deg, _, _ = cur_pose.rpy_deg()

        trace: List[Dict[str, Any]] = []

        if not enable_visual_servo:
            target_zoom = float(final_stage["zoom_cmd"])
            st = self.ptz.move_to_position(start_pan, start_tilt, zoom=target_zoom, tolerance_deg=0.15)
            final_img = self.ptz.grab_visible_image()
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
                "trace": trace,
            }
            return final_img, meta

        # Staged-zoom depth-free RGB visual servoing
        cur_pan, cur_tilt = start_pan, start_tilt
        last_img = None
        last_state = None
        fallback_used = False

        for stage_idx, stage in enumerate(stages):
            z_cmd = float(stage["zoom_cmd"])
            ref_img = cv2.imread(str(spec_dir / stage["image_file"]))
            ref_pt = tuple(stage["ref_point_px"])
            is_final_stage = stage_idx == len(stages) - 1
            conv_px = self.converge_px_high if is_final_stage else self.converge_px_low

            st = self.ptz.move_to_position(cur_pan, cur_tilt, zoom=z_cmd, tolerance_deg=0.15)
            cur_pan, cur_tilt = st.pan, st.tilt
            last_state = st

            stage_converged = False
            prev_err_px: Optional[float] = None
            adaptive_gain = self.gain_kp

            for it in range(self.max_iters):
                frame = self.ptz.grab_visible_image()
                last_img = frame
                match = self.localizer.locate_target(ref_img, frame, ref_pt)
                step_rec = {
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
                    stage_converged = True
                    break

                # Adaptive damping if error increased vs previous iteration
                if prev_err_px is not None and match.err_px > prev_err_px * 0.9:
                    adaptive_gain = max(0.35, adaptive_gain * 0.6)
                prev_err_px = match.err_px

                if active_driver == "point_to_image":
                    h_im, w_im = frame.shape[:2]
                    # Clamp target point inside frame for SDK call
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
                    # Skip sub-resolution commands (<0.1 deg)
                    if abs(d_pan) < 0.08 and abs(d_tilt) < 0.08:
                        step_rec["action"] = "sub_resolution_stop"
                        trace.append(step_rec)
                        stage_converged = True
                        break
                    target_p = wrap_deg_360(cur_pan + d_pan)
                    target_t = max(-90.0, min(90.0, cur_tilt + d_tilt))
                    st = self.ptz.move_to_position(target_p, target_t, zoom=None, tolerance_deg=0.15)
                    cur_pan, cur_tilt = st.pan, st.tilt
                    step_rec["action"] = "angle_ibvs"
                    step_rec["delta_deg"] = [round(d_pan, 2), round(d_tilt, 2)]
                    step_rec["ptz_after"] = [round(st.pan, 2), round(st.tilt, 2), round(st.zoom, 2)]

                last_state = st
                trace.append(step_rec)

            # After last control step in final stage, grab verification frame if not already converged on latest frame
            if is_final_stage and not stage_converged:
                last_img = self.ptz.grab_visible_image()
                last_state = self.ptz.get_position()

        assert last_img is not None and last_state is not None
        final_match = self.localizer.locate_target(
            final_ref_img, last_img, tuple(final_stage["ref_point_px"])
        )
        elapsed = time.monotonic() - t_start
        meta = {
            "feedforward_mode": ff_label,
            "visual_servo": True,
            "driver_mode": active_driver,
            "fallback_used": fallback_used,
            "initial_cmd": {"pan": round(start_pan, 2), "tilt": round(start_tilt, 2)},
            "final_ptz": {
                "pan": round(last_state.pan, 2),
                "tilt": round(last_state.tilt, 2),
                "zoom": round(last_state.zoom, 2),
            },
            "elapsed_sec": round(elapsed, 2),
            "final_match": _match_to_dict(final_match),
            "trace": trace,
        }
        return last_img, meta


def _match_to_dict(m: MatchResult) -> Dict[str, Any]:
    return {
        "ok": m.ok,
        "method": m.method,
        "target_u": round(m.target_u, 1),
        "target_v": round(m.target_v, 1),
        "err_u": round(m.err_u, 1),
        "err_v": round(m.err_v, 1),
        "err_px": round(m.err_px, 1),
        "inliers": m.inliers,
        "total_good": m.total_good,
        "confidence": round(m.confidence, 3),
        "scale_ratio": round(m.scale_ratio, 3),
        "reason": m.reason,
    }
