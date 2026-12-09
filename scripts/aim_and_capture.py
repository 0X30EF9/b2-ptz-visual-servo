#!/usr/bin/env python3
"""Standalone CLI to run SLAM 6DoF feedforward + staged-zoom RGB visual servo and capture photo."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from ptz_visual_servo.ptz_ros_client import PtzRosClient
from ptz_visual_servo.servo import SlamVisualServoController
from ptz_visual_servo.slam_client import ReadOnlySlamClient
from ptz_visual_servo.vision import MatchResult, draw_annotated_frame


def main() -> None:
    ap = argparse.ArgumentParser(description="Aim PTZ using SLAM feedforward + RGB visual servo and capture.")
    ap.add_argument("--config", default="/home/unitree/jushi/ptz_visual_servo/config/default_config.json")
    ap.add_argument("--spec-dir", required=True, help="Directory containing target_spec.json")
    ap.add_argument("--out-dir", required=True, help="Directory to save captured photo and metadata")
    ap.add_argument("--slam-mode", default="attitude_only", choices=["none", "attitude_only", "estimated_depth", "target_3d"])
    ap.add_argument("--no-servo", action="store_true", help="Disable visual servo (feedforward/open-loop only)")
    ap.add_argument("--driver", default="angle_ibvs", choices=["angle_ibvs", "point_to_image"])
    ap.add_argument("--restore", action="store_true", help="Restore initial PTZ pose after capture")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    slam = ReadOnlySlamClient(cfg["slam_ws_url"])
    cur_pose = slam.assert_robot_idle()

    ptz = PtzRosClient(cfg["ptz_ros"], node_name="ptz_vs_aim")
    orig = ptz.get_position()
    try:
        ctrl = SlamVisualServoController(ptz, cfg)
        img, meta = ctrl.aim_and_capture(
            Path(args.spec_dir),
            cur_pose,
            slam_mode=args.slam_mode,
            enable_visual_servo=not args.no_servo,
            driver_mode=args.driver,
        )
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        raw_path = out_dir / f"capture_{ts}.jpg"
        ann_path = out_dir / f"capture_{ts}_annotated.jpg"
        cv2.imwrite(str(raw_path), img)

        fm = meta["final_match"]
        m_obj = MatchResult(
            ok=fm["ok"], method=fm["method"], target_u=fm["target_u"], target_v=fm["target_v"],
            err_u=fm["err_u"], err_v=fm["err_v"], err_px=fm["err_px"],
            inliers=fm["inliers"], total_good=fm["total_good"],
        )
        ann = draw_annotated_frame(
            img,
            f"Mode: {meta['feedforward_mode']} | VS={meta['visual_servo']} ({meta['driver_mode']})",
            f"Err={fm['err_px']:.1f}px (du={fm['err_u']:+.1f}, dv={fm['err_v']:+.1f}) | inliers={fm['inliers']} | {meta['elapsed_sec']:.1f}s",
            m_obj,
        )
        cv2.imwrite(str(ann_path), ann)
        (out_dir / f"capture_{ts}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(meta, indent=2, ensure_ascii=False))
    finally:
        if args.restore:
            ptz.move_to_position(orig.pan, orig.tilt, zoom=orig.zoom, tolerance_deg=0.2)
        ptz.close()


if __name__ == "__main__":
    main()
