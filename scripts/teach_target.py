#!/usr/bin/env python3
"""Standalone CLI to teach a target (multi-zoom RGB templates + current SLAM 6DoF pose)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ptz_visual_servo.ptz_ros_client import PtzRosClient
from ptz_visual_servo.servo import SlamVisualServoController
from ptz_visual_servo.slam_client import ReadOnlySlamClient


def main() -> None:
    ap = argparse.ArgumentParser(description="Teach multi-zoom templates for standalone PTZ visual servo.")
    ap.add_argument("--config", default="/home/unitree/jushi/ptz_visual_servo/config/default_config.json")
    ap.add_argument("--name", required=True, help="Target identifier")
    ap.add_argument("--out-dir", required=True, help="Directory to store target_spec.json and templates")
    ap.add_argument("--pan", type=float, default=None, help="Optional pan override (default: current PTZ pan)")
    ap.add_argument("--tilt", type=float, default=None, help="Optional tilt override (default: current PTZ tilt)")
    ap.add_argument("--zooms", default="2.0,5.0,10.0", help="Comma-separated zoom stages")
    ap.add_argument("--depth", type=float, default=None, help="Optional estimated target distance in meters")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    slam = ReadOnlySlamClient(cfg["slam_ws_url"])
    ref_pose = slam.assert_robot_idle()

    ptz = PtzRosClient(cfg["ptz_ros"], node_name="ptz_vs_teach")
    orig = ptz.get_position()
    try:
        pan = orig.pan if args.pan is None else args.pan
        tilt = orig.tilt if args.tilt is None else args.tilt
        zooms = [float(x.strip()) for x in args.zooms.split(",") if x.strip()]
        ctrl = SlamVisualServoController(ptz, cfg)
        spec = ctrl.teach_target(
            Path(args.out_dir), args.name, ref_pose, pan, tilt, zooms, estimated_depth_m=args.depth
        )
        print(json.dumps(spec, indent=2, ensure_ascii=False))
    finally:
        ptz.move_to_position(orig.pan, orig.tilt, zoom=orig.zoom, tolerance_deg=0.2)
        ptz.close()


if __name__ == "__main__":
    main()
