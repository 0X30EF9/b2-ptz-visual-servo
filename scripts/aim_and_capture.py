#!/usr/bin/env python3
"""Generic CLI to run SLAM 6DoF feedforward + RGB visual servo and capture a photo."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from ptz_visual_servo.adapters import build_adapters
from ptz_visual_servo.servo import SlamVisualServoController
from ptz_visual_servo.vision import MatchResult, draw_annotated_frame

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description="Aim PTZ using SLAM feedforward + RGB visual servo and capture.")
    ap.add_argument("--config", default=str(PROJECT_ROOT / "config" / "ros_generic.json"))
    ap.add_argument("--spec-dir", required=True, help="Directory containing target_spec.json")
    ap.add_argument("--out-dir", required=True, help="Directory to save captured photo and metadata")
    ap.add_argument("--slam-mode", default="attitude_only", choices=["none", "attitude_only", "estimated_depth", "target_3d"])
    ap.add_argument("--no-servo", action="store_true", help="Disable visual servo (feedforward/open-loop only)")
    ap.add_argument("--driver", default=None, choices=["angle_ibvs", "point_to_image"])
    ap.add_argument("--allow-moving", action="store_true", help="Skip robot idle safety check")
    ap.add_argument("--restore", action="store_true", help="Restore initial PTZ pose after capture")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    bundle = build_adapters(cfg, node_name="ptz_vs_aim")
    orig = bundle.ptz.get_position()
    try:
        snap = bundle.pose.get_snapshot() if args.allow_moving else bundle.pose.assert_idle()
        ctrl = SlamVisualServoController(bundle.ptz, bundle.image, cfg)
        img, meta = ctrl.aim_and_capture(
            Path(args.spec_dir),
            snap.pose,
            slam_mode=args.slam_mode,
            enable_visual_servo=not args.no_servo,
            driver_mode=args.driver,
        )
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(str(out_dir / f"capture_{ts}.jpg"), img)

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
        cv2.imwrite(str(out_dir / f"capture_{ts}_annotated.jpg"), ann)
        (out_dir / f"capture_{ts}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(meta, indent=2, ensure_ascii=False))
    finally:
        if args.restore:
            bundle.ptz.move_to_position(orig.pan, orig.tilt, zoom=orig.zoom, tolerance_deg=0.2)
        bundle.close()


if __name__ == "__main__":
    main()
