#!/usr/bin/env python3
"""Generic CLI to teach a target (single- or multi-zoom RGB templates + 6DoF pose)."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from ptz_visual_servo.adapters import build_adapters
from ptz_visual_servo.registry import PointFingerprint, PointFingerprintRegistry, RegistryEntry
from ptz_visual_servo.servo import SlamVisualServoController

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description="Teach reference templates for generic PTZ visual servo.")
    ap.add_argument("--config", default=str(PROJECT_ROOT / "config" / "ros_generic.json"))
    ap.add_argument("--name", required=True, help="Target identifier")
    ap.add_argument("--out-dir", required=True, help="Directory to store target_spec.json and templates")
    ap.add_argument("--pan", type=float, default=None, help="Optional pan override (default: current PTZ pan)")
    ap.add_argument("--tilt", type=float, default=None, help="Optional tilt override (default: current PTZ tilt)")
    ap.add_argument("--zooms", default="1.0", help="Comma-separated zoom stages (e.g. 2.0,5.0,10.0 or 1.0)")
    ap.add_argument("--depth", type=float, default=None, help="Optional estimated target distance in meters")
    ap.add_argument("--register", default="", help="Optional point_registry.json path to auto-register fingerprint")
    ap.add_argument("--allow-moving", action="store_true", help="Skip robot idle safety check")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    with ExitStack() as cleanup:
        bundle = build_adapters(cfg, node_name="ptz_vs_teach")
        cleanup.callback(bundle.close)
        snap = bundle.pose.get_snapshot() if args.allow_moving else bundle.pose.assert_idle()
        orig = bundle.ptz.get_position()
        pan = orig.pan if args.pan is None else args.pan
        tilt = orig.tilt if args.tilt is None else args.tilt
        zooms = [float(x.strip()) for x in args.zooms.split(",") if x.strip()]
        ctrl = SlamVisualServoController(bundle.ptz, bundle.image, cfg)
        cleanup.enter_context(bundle.restore_position(orig))
        spec = ctrl.teach_target(
            Path(args.out_dir), args.name, snap.pose, pan, tilt, zooms,
            estimated_depth_m=args.depth, frame_id=snap.frame_id,
        )
        if args.register:
            if snap.nav_target is not None:
                nx, ny, nyaw = snap.nav_target.x, snap.nav_target.y, snap.nav_target.yaw_deg
            else:
                _, _, nyaw = snap.pose.rpy_deg()
                nx, ny = snap.pose.x, snap.pose.y
            reg = PointFingerprintRegistry(Path(args.register))
            reg.register(
                RegistryEntry(
                    point_id=args.name,
                    spec_dir=str(Path(args.out_dir).resolve()),
                    fingerprint=PointFingerprint(nx, ny, nyaw, pan, tilt, max(zooms), snap.frame_id),
                )
            )
        print(json.dumps(spec, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
