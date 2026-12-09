#!/usr/bin/env python3
"""Safe stationary comparison benchmark for any configured PTZ + Pose + Image backend."""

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
    pan_diff_deg,
    perturb_slam_pose,
)
from ptz_visual_servo.servo import SlamVisualServoController
from ptz_visual_servo.vision import MatchResult, draw_annotated_frame, make_comparison_grid

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def to_match_obj(d: dict) -> MatchResult:
    return MatchResult(
        ok=bool(d["ok"]),
        method=str(d["method"]),
        target_u=float(d["target_u"]),
        target_v=float(d["target_v"]),
        err_u=float(d["err_u"]),
        err_v=float(d["err_v"]),
        err_px=float(d["err_px"]),
        inliers=int(d["inliers"]),
        total_good=int(d["total_good"]),
        confidence=float(d.get("confidence", 0.0)),
        scale_ratio=float(d.get("scale_ratio", 1.0)),
        reason=str(d.get("reason", "")),
    )


def run_benchmark(
    cfg_path: Path,
    out_root: Path,
    target_pan: float,
    target_tilt: float,
    zoom_stages: list[float],
) -> Path:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    bundle = build_adapters(cfg, node_name="ptz_vs_benchmark")
    snap = bundle.pose.assert_idle()
    live_pose = snap.pose

    run_id = time.strftime("exp_%Y%m%d_%H%M%S")
    run_dir = out_root / run_id
    spec_dir = run_dir / "reference"
    run_dir.mkdir(parents=True, exist_ok=True)

    orig = bundle.ptz.get_position()
    extrinsics = GimbalExtrinsics.from_dict(cfg.get("extrinsics", {}))
    ctrl = SlamVisualServoController(bundle.ptz, bundle.image, cfg)

    summary = {
        "run_id": run_id,
        "config": str(cfg_path),
        "live_slam_pose": live_pose.to_dict(),
        "initial_ptz": {"pan": orig.pan, "tilt": orig.tilt, "zoom": orig.zoom},
        "target_gt_ptz": {"pan": target_pan, "tilt": target_tilt, "zoom_stages": zoom_stages},
        "scenarios": [],
    }

    try:
        spec = ctrl.teach_target(spec_dir, "benchmark_target", live_pose, target_pan, target_tilt, zoom_stages)
        ref_high_stage = sorted(spec["stages"], key=lambda s: float(s["zoom_cmd"]))[-1]
        ref_high_img = cv2.imread(str(spec_dir / ref_high_stage["image_file"]))
        ref_high_ann = draw_annotated_frame(
            ref_high_img,
            f"Ground Truth Reference ({ref_high_stage['zoom']:.1f}x)",
            f"pan={ref_high_stage['pan']:.2f}, tilt={ref_high_stage['tilt']:.2f}",
        )
        cv2.imwrite(str(run_dir / "ref_ground_truth_annotated.jpg"), ref_high_ann)

        scenarios = [
            {
                "name": "scene1_typical_nav_error",
                "desc": "Typical nav attitude error (yaw=+2.4, pitch=+2.2, roll=-2.5) + unknown-depth residual (pan=+1.3, tilt=-1.1)",
                "slam_attitude_err_deg": {"droll": -2.5, "dpitch": 2.2, "dyaw": 2.4},
                "unmodeled_residual_deg": (1.3, -1.1),
            },
            {
                "name": "scene2_large_nav_error_off_frame",
                "desc": "Large slope/yaw error (yaw=-3.5, pitch=-3.2, roll=+3.5) + unknown-depth residual (pan=-1.8, tilt=+1.4)",
                "slam_attitude_err_deg": {"droll": 3.5, "dpitch": -3.2, "dyaw": -3.5},
                "unmodeled_residual_deg": (-1.8, 1.4),
            },
        ]

        for sc in scenarios:
            att = sc["slam_attitude_err_deg"]
            unm_p, unm_t = sc["unmodeled_residual_deg"]
            cur_pose_sim = perturb_slam_pose(
                live_pose, droll_deg=att["droll"], dpitch_deg=att["dpitch"], dyaw_deg=att["dyaw"]
            )
            comp_pan, comp_tilt = compensate_ptz_attitude_only(
                live_pose, cur_pose_sim, target_pan, target_tilt, extrinsics
            )
            att_shift_pan = pan_diff_deg(target_pan, comp_pan)
            att_shift_tilt = target_tilt - comp_tilt

            open_loop_bias = (att_shift_pan + unm_p, att_shift_tilt + unm_t)
            after_slam_bias = (unm_p, unm_t)

            sc_dir = run_dir / sc["name"]
            sc_dir.mkdir(parents=True, exist_ok=True)
            sc_result = {
                "name": sc["name"],
                "desc": sc["desc"],
                "open_loop_bias_deg": [round(open_loop_bias[0], 2), round(open_loop_bias[1], 2)],
                "post_slam_residual_deg": [round(after_slam_bias[0], 2), round(after_slam_bias[1], 2)],
                "cases": {},
            }

            cases = [
                ("A_open_loop", "A. Open-Loop (Baseline)", {"slam_mode": "none", "enable_visual_servo": False, "initial_ptz_bias_deg": open_loop_bias}),
                ("B_slam_6dof_only", "B. SLAM 6DoF Feedforward Only (No Depth)", {"slam_mode": "none", "enable_visual_servo": False, "initial_ptz_bias_deg": after_slam_bias}),
                ("C_slam_plus_ibvs", "C. SLAM + RGB Visual Servo (angle_ibvs)", {"slam_mode": "none", "enable_visual_servo": True, "driver_mode": "angle_ibvs", "initial_ptz_bias_deg": after_slam_bias, "camera_roll_override_deg": 0.0}),
            ]
            if bundle.ptz.supports_point_to_image():
                cases.append(
                    ("D_slam_plus_p2i", "D. SLAM + RGB Visual Servo (point_to_image)", {"slam_mode": "none", "enable_visual_servo": True, "driver_mode": "point_to_image", "initial_ptz_bias_deg": after_slam_bias})
                )

            grid_panels = []
            for key, label, kwargs in cases:
                bundle.pose.assert_idle()
                img, meta = ctrl.aim_and_capture(spec_dir, live_pose, **kwargs)
                cv2.imwrite(str(sc_dir / f"{key}.jpg"), img)

                fm = meta["final_match"]
                pan_err_gt = pan_diff_deg(meta["final_ptz"]["pan"], target_pan)
                tilt_err_gt = meta["final_ptz"]["tilt"] - target_tilt
                meta["gt_angle_err_deg"] = {"dpan": round(pan_err_gt, 2), "dtilt": round(tilt_err_gt, 2)}

                err_str = f"Err={fm['err_px']:.1f}px ({fm['method']}, inliers={fm['inliers']})" if fm["ok"] else f"MATCH FAILED ({fm['reason']})"
                sub = f"{err_str} | AngleErr=({pan_err_gt:+.2f}, {tilt_err_gt:+.2f})deg | {meta['elapsed_sec']:.1f}s"
                ann = draw_annotated_frame(img, label, sub, to_match_obj(fm))
                cv2.imwrite(str(sc_dir / f"{key}_annotated.jpg"), ann)
                grid_panels.append((label, ann))
                sc_result["cases"][key] = meta

            grid = make_comparison_grid(grid_panels, cols=2, panel_width=960)
            cv2.imwrite(str(run_dir / f"comparison_{sc['name']}.jpg"), grid)
            summary["scenarios"].append(sc_result)

        (run_dir / "experiment_report.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return run_dir
    finally:
        bundle.ptz.move_to_position(orig.pan, orig.tilt, zoom=orig.zoom, tolerance_deg=0.2)
        bundle.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run safe PTZ precision comparison experiment.")
    ap.add_argument("--config", default=str(PROJECT_ROOT / "config" / "unitree_b2_hikmicro.json"))
    ap.add_argument("--out-root", default=str(PROJECT_ROOT / "captures"))
    ap.add_argument("--pan", type=float, default=24.0)
    ap.add_argument("--tilt", type=float, default=6.8)
    ap.add_argument("--zooms", default="2.0,5.0,10.0")
    args = ap.parse_args()

    zooms = [float(x.strip()) for x in args.zooms.split(",") if x.strip()]
    run_benchmark(Path(args.config), Path(args.out_root), args.pan, args.tilt, zooms)


if __name__ == "__main__":
    main()
