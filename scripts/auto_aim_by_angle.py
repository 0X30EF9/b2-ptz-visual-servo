#!/usr/bin/env python3
"""Debug CLI demonstrating zero-point-ID aiming when only (pan, tilt, zoom) is received.

Workflow:
1. Read live 6DoF SLAM pose AND nominal `ctrl_info.targetPose` from read-only WS.
2. Build 6D spatial fingerprint `(nav_x, nav_y, nav_yaw_deg, pan, tilt, zoom)`.
3. Query `PointFingerprintRegistry`:
   - HIT  -> load matched multi-zoom template and run SLAM 6DoF + RGB visual servo.
   - MISS -> automatically fall back to template-free SLAM 6DoF feedforward compensation
             (`targetPose` -> `currentPose`) and capture photo.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from ptz_visual_servo.geometry import (
    GimbalExtrinsics,
    compensate_ptz_attitude_only,
    compensate_ptz_with_depth,
)
from ptz_visual_servo.ptz_ros_client import PtzRosClient
from ptz_visual_servo.registry import PointFingerprint, PointFingerprintRegistry
from ptz_visual_servo.servo import SlamVisualServoController
from ptz_visual_servo.slam_client import ReadOnlySlamClient


def main() -> None:
    ap = argparse.ArgumentParser(description="Aim PTZ from raw (pan, tilt, zoom) via spatial fingerprint lookup.")
    ap.add_argument("--config", default="/home/unitree/jushi/ptz_visual_servo/config/default_config.json")
    ap.add_argument("--registry", default="/home/unitree/jushi/ptz_visual_servo/captures/point_registry.json")
    ap.add_argument("--out-dir", default="/home/unitree/jushi/ptz_visual_servo/captures/auto_aim")
    ap.add_argument("--pan", type=float, required=True, help="Nominal PTZ pan from scheduler")
    ap.add_argument("--tilt", type=float, required=True, help="Nominal PTZ tilt from scheduler")
    ap.add_argument("--zoom", type=float, required=True, help="Nominal PTZ zoom from scheduler")
    ap.add_argument("--driver", default="point_to_image", choices=["point_to_image", "angle_ibvs"])
    ap.add_argument("--fallback-depth", type=float, default=None, help="Optional depth (m) for unmatched fallback")
    ap.add_argument("--restore", action="store_true", help="Restore initial PTZ pose after capture")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    slam = ReadOnlySlamClient(cfg["slam_ws_url"])
    cur_pose, nav_target, _ = slam.get_idle_state()

    # Use ctrl_info.targetPose when available, else fall back to current SLAM XY/yaw
    if nav_target is not None:
        nav_x, nav_y, nav_yaw_deg = nav_target.x, nav_target.y, nav_target.yaw_deg
        ref_pose_nominal = nav_target.to_slam_pose()
    else:
        _, _, cur_yaw = cur_pose.rpy_deg()
        nav_x, nav_y, nav_yaw_deg = cur_pose.x, cur_pose.y, cur_yaw
        ref_pose_nominal = cur_pose

    query = PointFingerprint(
        nav_x=nav_x,
        nav_y=nav_y,
        nav_yaw_deg=nav_yaw_deg,
        pan_cmd=args.pan,
        tilt_cmd=args.tilt,
        zoom_cmd=args.zoom,
    )
    registry = PointFingerprintRegistry(Path(args.registry))
    hit = registry.lookup(query)

    ptz = PtzRosClient(cfg["ptz_ros"], node_name="ptz_vs_auto_aim")
    orig = ptz.get_position()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")

    try:
        if hit is not None:
            entry, metrics = hit
            ctrl = SlamVisualServoController(ptz, cfg)
            img, meta = ctrl.aim_and_capture(
                Path(entry.spec_dir),
                cur_pose,
                slam_mode="attitude_only",
                enable_visual_servo=True,
                driver_mode=args.driver,
            )
            result = {
                "route": "registry_hit_visual_servo",
                "matched_point_id": entry.point_id,
                "fingerprint_metrics": metrics,
                "servo_meta": meta,
            }
        else:
            ext = GimbalExtrinsics.from_dict(cfg.get("extrinsics", {}))
            if args.fallback_depth is not None and args.fallback_depth > 0.1:
                corr_pan, corr_tilt = compensate_ptz_with_depth(
                    ref_pose_nominal, cur_pose, args.pan, args.tilt, args.fallback_depth, ext
                )
                mode_label = f"fallback_slam_6dof_depth_{args.fallback_depth:.2f}m"
            else:
                corr_pan, corr_tilt = compensate_ptz_attitude_only(
                    ref_pose_nominal, cur_pose, args.pan, args.tilt, ext
                )
                mode_label = "fallback_slam_6dof_attitude_only"

            st = ptz.move_to_position(corr_pan, corr_tilt, zoom=args.zoom, tolerance_deg=0.15)
            img = ptz.grab_visible_image()
            result = {
                "route": mode_label,
                "query_fingerprint": query.to_dict(),
                "nominal_cmd": {"pan": args.pan, "tilt": args.tilt, "zoom": args.zoom},
                "compensated_cmd": {"pan": round(corr_pan, 2), "tilt": round(corr_tilt, 2), "zoom": args.zoom},
                "final_ptz": {"pan": round(st.pan, 2), "tilt": round(st.tilt, 2), "zoom": round(st.zoom, 2)},
            }

        img_path = out_dir / f"auto_{ts}.jpg"
        cv2.imwrite(str(img_path), img)
        result["saved_image"] = str(img_path)
        (out_dir / f"auto_{ts}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    finally:
        if args.restore:
            ptz.move_to_position(orig.pan, orig.tilt, zoom=orig.zoom, tolerance_deg=0.2)
        ptz.close()


if __name__ == "__main__":
    main()
