#!/usr/bin/env python3
"""Safe stationary comparison benchmark on real Hikmicro PTZ + live Unitree B2 SLAM.

Guarantees:
1. NEVER sends any command to robot locomotion or navigation.
2. Verifies robot is stationary/idle via read-only SLAM WS before moving PTZ.
3. Uses in-memory /hikmicro/get_images only (never writes to production pictures dir).
4. Always restores PTZ to its exact initial (pan, tilt, zoom) in finally block.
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
    pan_diff_deg,
    perturb_slam_pose,
)
from ptz_visual_servo.ptz_ros_client import PtzRosClient
from ptz_visual_servo.servo import SlamVisualServoController
from ptz_visual_servo.slam_client import ReadOnlySlamClient
from ptz_visual_servo.vision import MatchResult, draw_annotated_frame, make_comparison_grid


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
    slam = ReadOnlySlamClient(cfg["slam_ws_url"])
    live_pose = slam.assert_robot_idle()

    run_id = time.strftime("exp_%Y%m%d_%H%M%S")
    run_dir = out_root / run_id
    spec_dir = run_dir / "reference"
    run_dir.mkdir(parents=True, exist_ok=True)

    ptz = PtzRosClient(cfg["ptz_ros"], node_name="ptz_vs_benchmark")
    orig = ptz.get_position()
    print(f"[INIT] Live SLAM pose: {live_pose.to_dict()}")
    print(f"[INIT] Initial PTZ saved for restore: pan={orig.pan:.2f}, tilt={orig.tilt:.2f}, zoom={orig.zoom:.2f}")

    extrinsics = GimbalExtrinsics.from_dict(cfg.get("extrinsics", {}))
    ctrl = SlamVisualServoController(ptz, cfg)
    summary = {
        "run_id": run_id,
        "live_slam_pose": live_pose.to_dict(),
        "initial_ptz": {"pan": orig.pan, "tilt": orig.tilt, "zoom": orig.zoom},
        "target_gt_ptz": {"pan": target_pan, "tilt": target_tilt, "zoom_stages": zoom_stages},
        "scenarios": [],
    }

    try:
        # Step 1: Teach ground-truth reference templates at target_pan, target_tilt
        print(f"\n[TEACH] Recording reference templates at pan={target_pan:.2f}, tilt={target_tilt:.2f}, zooms={zoom_stages}")
        spec = ctrl.teach_target(spec_dir, "industrial_valve_target", live_pose, target_pan, target_tilt, zoom_stages)
        ref_high_stage = sorted(spec["stages"], key=lambda s: float(s["zoom_cmd"]))[-1]
        ref_high_img = cv2.imread(str(spec_dir / ref_high_stage["image_file"]))
        ref_high_ann = draw_annotated_frame(
            ref_high_img,
            f"Ground Truth Reference ({ref_high_stage['zoom']:.1f}x)",
            f"pan={ref_high_stage['pan']:.2f}, tilt={ref_high_stage['tilt']:.2f}",
        )
        cv2.imwrite(str(run_dir / "ref_ground_truth_annotated.jpg"), ref_high_ann)

        # Scenarios derived directly from 2026-12-09 unitree-nav.log error distribution:
        # Since the robot body stays safely stationary, injecting an equivalent pointing error
        # equals the physical angular error experienced when the dog stops off-target:
        #   - Attitude error (dyaw, dpitch, droll) is KNOWN to SLAM and canceled by SLAM 6DoF feedforward.
        #   - Unmodeled error (unknown depth translation + extrinsic residual) is NOT known to depth-free SLAM
        #     and must be removed by pure RGB staged-zoom visual servoing!
        scenarios = [
            {
                "name": "scene1_typical_nav_error",
                "desc": "Typical B2 nav error (yaw=+2.4, pitch=+2.2, roll=-2.5) + unmodeled unknown-depth residual (pan=+1.3, tilt=-1.1)",
                "slam_attitude_err_deg": {"droll": -2.5, "dpitch": 2.2, "dyaw": 2.4},
                "unmodeled_residual_deg": (1.3, -1.1),
            },
            {
                "name": "scene2_large_nav_error_off_frame",
                "desc": "Large B2 slope/yaw error (yaw=-3.5, pitch=-3.2, roll=+3.5) + unmodeled residual (pan=-1.8, tilt=+1.4)",
                "slam_attitude_err_deg": {"droll": 3.5, "dpitch": -3.2, "dyaw": -3.5},
                "unmodeled_residual_deg": (-1.8, 1.4),
            },
        ]

        for sc in scenarios:
            print(f"\n================ {sc['name']} ================")
            att = sc["slam_attitude_err_deg"]
            unm_p, unm_t = sc["unmodeled_residual_deg"]

            # Compute exact PTZ angular error induced on the gimbal by the robot's 3D attitude error.
            # If the robot stops at perturbed pose `cur_pose_sim`, sending the uncompensated `target_pan, target_tilt`
            # shifts the optical ray away from ground truth by `(-d_att_pan, -d_att_tilt)`.
            cur_pose_sim = perturb_slam_pose(
                live_pose,
                droll_deg=att["droll"],
                dpitch_deg=att["dpitch"],
                dyaw_deg=att["dyaw"],
            )
            comp_pan, comp_tilt = compensate_ptz_attitude_only(
                live_pose, cur_pose_sim, target_pan, target_tilt, extrinsics
            )
            att_shift_pan = pan_diff_deg(target_pan, comp_pan)
            att_shift_tilt = target_tilt - comp_tilt

            # Total physical pointing error if open-loop (neither SLAM nor visual servo):
            open_loop_bias = (att_shift_pan + unm_p, att_shift_tilt + unm_t)
            # Residual pointing error remaining after depth-free SLAM 6DoF attitude feedforward:
            # (SLAM cancels attitude error, leaving only unknown-depth translation/extrinsic residual)
            after_slam_bias = (unm_p, unm_t)

            print(
                f"  Simulated attitude-induced PTZ shift: dpan={att_shift_pan:+.2f} deg, dtilt={att_shift_tilt:+.2f} deg"
            )
            print(f"  Total open-loop bias (no SLAM, no VS): dpan={open_loop_bias[0]:+.2f}, dtilt={open_loop_bias[1]:+.2f}")
            print(f"  Post-SLAM residual (unknown depth):    dpan={after_slam_bias[0]:+.2f}, dtilt={after_slam_bias[1]:+.2f}")

            sc_dir = run_dir / sc["name"]
            sc_dir.mkdir(parents=True, exist_ok=True)
            sc_result = {
                "name": sc["name"],
                "desc": sc["desc"],
                "attitude_induced_shift_deg": [round(att_shift_pan, 2), round(att_shift_tilt, 2)],
                "open_loop_bias_deg": [round(open_loop_bias[0], 2), round(open_loop_bias[1], 2)],
                "post_slam_residual_deg": [round(after_slam_bias[0], 2), round(after_slam_bias[1], 2)],
                "cases": {},
            }

            cases = [
                (
                    "A_open_loop",
                    "A. Open-Loop (Baseline)",
                    {"slam_mode": "none", "enable_visual_servo": False, "initial_ptz_bias_deg": open_loop_bias},
                ),
                (
                    "B_slam_6dof_only",
                    "B. SLAM 6DoF Feedforward Only (No Depth)",
                    {"slam_mode": "none", "enable_visual_servo": False, "initial_ptz_bias_deg": after_slam_bias},
                ),
                (
                    "C_slam_plus_ibvs",
                    "C. SLAM + RGB Visual Servo (angle_ibvs, No Depth)",
                    {
                        "slam_mode": "none",
                        "enable_visual_servo": True,
                        "driver_mode": "angle_ibvs",
                        "initial_ptz_bias_deg": after_slam_bias,
                        "camera_roll_override_deg": 0.0,
                    },
                ),
                (
                    "D_slam_plus_p2i",
                    "D. SLAM + RGB Visual Servo (point_to_image, No Depth)",
                    {
                        "slam_mode": "none",
                        "enable_visual_servo": True,
                        "driver_mode": "point_to_image",
                        "initial_ptz_bias_deg": after_slam_bias,
                    },
                ),
            ]

            grid_panels = []
            for key, label, kwargs in cases:
                # Re-check robot safety before each case
                slam.assert_robot_idle()
                print(f"  -> Running {label} ...")
                img, meta = ctrl.aim_and_capture(spec_dir, live_pose, **kwargs)
                raw_f = sc_dir / f"{key}.jpg"
                ann_f = sc_dir / f"{key}_annotated.jpg"
                cv2.imwrite(str(raw_f), img)

                fm = meta["final_match"]
                pan_err_gt = pan_diff_deg(meta["final_ptz"]["pan"], target_pan)
                tilt_err_gt = meta["final_ptz"]["tilt"] - target_tilt
                meta["gt_angle_err_deg"] = {"dpan": round(pan_err_gt, 2), "dtilt": round(tilt_err_gt, 2)}

                err_str = (
                    f"Err={fm['err_px']:.1f}px ({fm['method']}, inliers={fm['inliers']})"
                    if fm["ok"]
                    else f"TARGET LOST / MATCH FAILED ({fm['reason']})"
                )
                sub = (
                    f"{err_str} | AngleErr=({pan_err_gt:+.2f}, {tilt_err_gt:+.2f})deg | {meta['elapsed_sec']:.1f}s"
                )
                ann = draw_annotated_frame(img, label, sub, to_match_obj(fm))
                cv2.imwrite(str(ann_f), ann)
                grid_panels.append((label, ann))
                sc_result["cases"][key] = meta
                print(
                    f"     Result: match_ok={fm['ok']} err_px={fm['err_px']:.1f} "
                    f"angle_err=({pan_err_gt:+.2f},{tilt_err_gt:+.2f})deg elapsed={meta['elapsed_sec']:.1f}s"
                )

            grid = make_comparison_grid(grid_panels, cols=2, panel_width=960)
            cv2.imwrite(str(run_dir / f"comparison_{sc['name']}.jpg"), grid)
            summary["scenarios"].append(sc_result)

        (run_dir / "experiment_report.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\n[DONE] Saved all photos and report to: {run_dir}")
        return run_dir
    finally:
        print(f"\n[RESTORE] Returning PTZ to initial: pan={orig.pan:.2f}, tilt={orig.tilt:.2f}, zoom={orig.zoom:.2f}")
        ptz.move_to_position(orig.pan, orig.tilt, zoom=orig.zoom, tolerance_deg=0.2)
        ptz.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run safe PTZ precision comparison experiment.")
    ap.add_argument("--config", default="/home/unitree/jushi/ptz_visual_servo/config/default_config.json")
    ap.add_argument("--out-root", default="/home/unitree/jushi/ptz_visual_servo/captures")
    ap.add_argument("--pan", type=float, default=24.0, help="Target GT pan angle (deg)")
    ap.add_argument("--tilt", type=float, default=6.8, help="Target GT tilt angle (deg)")
    ap.add_argument("--zooms", default="2.0,5.0,10.0", help="Comma-separated staged zoom levels")
    args = ap.parse_args()

    zooms = [float(x.strip()) for x in args.zooms.split(",") if x.strip()]
    run_benchmark(Path(args.config), Path(args.out_root), args.pan, args.tilt, zooms)


if __name__ == "__main__":
    main()
