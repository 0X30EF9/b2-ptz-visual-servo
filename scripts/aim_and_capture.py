#!/usr/bin/env python3
"""Generic CLI to run SLAM 6DoF feedforward + RGB visual servo and capture a photo."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

from ptz_visual_servo.adapters import build_adapters
from ptz_visual_servo.servo import SlamVisualServoController
from ptz_visual_servo.storage import write_image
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
    with ExitStack() as cleanup:
        bundle = build_adapters(cfg, node_name="ptz_vs_aim")
        cleanup.callback(bundle.close)
        snap = bundle.pose.get_snapshot() if args.allow_moving else bundle.pose.assert_idle()
        ctrl = SlamVisualServoController(bundle.ptz, bundle.image, cfg)
        if args.restore:
            cleanup.enter_context(bundle.restore_position())
        img, meta = ctrl.aim_and_capture(
            Path(args.spec_dir),
            snap.pose,
            slam_mode=args.slam_mode,
            enable_visual_servo=not args.no_servo,
            driver_mode=args.driver,
            frame_id=snap.frame_id,
            source_frame=snap.meta.get("source_frame"),
        )
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        write_image(out_dir / f"capture_{ts}.jpg", img)

        fm = meta["final_match"]
        measurement = (
            f"Err={fm['err_px']:.1f}px (du={fm['err_u']:+.1f}, dv={fm['err_v']:+.1f})"
            if fm["ok"] else f"Match failed: {fm['reason']}"
        )
        ann = draw_annotated_frame(
            img,
            f"Mode: {meta['feedforward_mode']} | VS={meta['visual_servo']} ({meta['driver_mode']})",
            f"{measurement} | inliers={fm['inliers']} | {meta['elapsed_sec']:.1f}s",
            MatchResult(**fm) if fm["ok"] else None,
        )
        write_image(out_dir / f"capture_{ts}_annotated.jpg", ann)
        (out_dir / f"capture_{ts}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        if not meta["outcome"]["ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
