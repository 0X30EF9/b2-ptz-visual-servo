#!/usr/bin/env python3
"""Generic CLI demonstrating zero-point-ID aiming when only (pan, tilt, zoom) is received."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from ptz_visual_servo.adapters import build_adapters
from ptz_visual_servo.geometry import (
    GimbalExtrinsics,
    compensate_ptz_attitude_only,
    compensate_ptz_with_depth,
)
from ptz_visual_servo.registry import PointFingerprint, PointFingerprintRegistry
from ptz_visual_servo.servo import SlamVisualServoController

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description="Aim PTZ from raw (pan, tilt, zoom) via spatial fingerprint lookup.")
    ap.add_argument("--config", default=str(PROJECT_ROOT / "config" / "ros_generic.json"))
    ap.add_argument("--registry", default=str(PROJECT_ROOT / "captures" / "point_registry.json"))
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "captures" / "auto_aim"))
    ap.add_argument("--pan", type=float, required=True, help="Nominal PTZ pan from scheduler")
    ap.add_argument("--tilt", type=float, required=True, help="Nominal PTZ tilt from scheduler")
    ap.add_argument("--zoom", type=float, default=1.0, help="Nominal PTZ zoom from scheduler")
    ap.add_argument("--driver", default=None, choices=["point_to_image", "angle_ibvs"])
    ap.add_argument("--fallback-depth", type=float, default=None, help="Optional depth (m) for unmatched fallback")
    ap.add_argument("--allow-moving", action="store_true", help="Skip robot idle safety check")
    ap.add_argument("--restore", action="store_true", help="Restore initial PTZ pose after capture")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    bundle = build_adapters(cfg, node_name="ptz_vs_auto_aim")
    orig = bundle.ptz.get_position()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")

    try:
        snap = bundle.pose.get_snapshot() if args.allow_moving else bundle.pose.assert_idle()
        cur_pose = snap.pose
        if snap.nav_target is not None:
            nav_x, nav_y, nav_yaw_deg = snap.nav_target.x, snap.nav_target.y, snap.nav_target.yaw_deg
            ref_pose_nominal = snap.nav_target.to_slam_pose()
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

        if hit is not None:
            entry, metrics = hit
            ctrl = SlamVisualServoController(bundle.ptz, bundle.image, cfg)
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

            st = bundle.ptz.move_to_position(corr_pan, corr_tilt, zoom=args.zoom)
            img = bundle.image.grab_bgr_image()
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
            bundle.ptz.move_to_position(orig.pan, orig.tilt, zoom=orig.zoom, tolerance_deg=0.2)
        bundle.close()


if __name__ == "__main__":
    main()
