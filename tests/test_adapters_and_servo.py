"""End-to-end closed-loop visual servoing & compatibility tests (zero ROS2/vendor dependency)."""

from __future__ import annotations

import math
import tempfile
import unittest
from unittest.mock import Mock
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import cv2
import numpy as np

from ptz_visual_servo.adapters.ros_generic import decode_ros_image_msg
from ptz_visual_servo.geometry import SlamPose6DoF, interpolate_focal_px, pan_diff_deg, wrap_deg_360, perturb_slam_pose
from ptz_visual_servo.interfaces import ImageProvider, PtzActuator, PtzState
from ptz_visual_servo.servo import SlamVisualServoController
from ptz_visual_servo.vision import MatchResult


class SyntheticCameraAndGimbal(PtzActuator, ImageProvider):
    """Deterministic virtual 2-DoF zoom PTZ viewing a textured synthetic wall."""

    def __init__(self, focal_curve: dict, gt_pan: float = 30.0, gt_tilt: float = 5.0) -> None:
        self.focal_curve = focal_curve
        self.gt_pan = gt_pan
        self.gt_tilt = gt_tilt
        self.pan = gt_pan
        self.tilt = gt_tilt
        self.zoom = 1.0
        self.w = 640
        self.h = 360

        # Build a rich high-contrast canvas (2400x1600) with geometric inspection features
        rng = np.random.default_rng(42)
        canvas = np.full((1600, 2400, 3), 210, dtype=np.uint8)
        for _ in range(180):
            x, y = int(rng.integers(50, 2350)), int(rng.integers(50, 1550))
            r = int(rng.integers(12, 65))
            color = tuple(int(c) for c in rng.integers(20, 190, size=3))
            if rng.random() > 0.5:
                cv2.rectangle(canvas, (x - r, y - r), (x + r, y + r), color, -1)
                cv2.rectangle(canvas, (x - r, y - r), (x + r, y + r), (20, 20, 20), 2)
            else:
                cv2.circle(canvas, (x, y), r, color, -1)
                cv2.circle(canvas, (x, y), r, (10, 10, 10), 2)
        # Draw a crisp gauge/valve target at canvas center (1200, 800)
        cv2.circle(canvas, (1200, 800), 90, (245, 245, 245), -1)
        cv2.circle(canvas, (1200, 800), 90, (30, 30, 30), 6)
        cv2.line(canvas, (1200, 800), (1260, 750), (0, 0, 220), 6)
        cv2.putText(canvas, "GAUGE-01", (1120, 865), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)
        self.canvas = canvas

    def get_position(self) -> PtzState:
        return PtzState(self.pan, self.tilt, self.zoom)

    def move_to_position(
        self,
        pan: float,
        tilt: float,
        zoom: Optional[float] = None,
        *,
        tolerance_deg: Optional[float] = None,
        settle_sec: Optional[float] = None,
    ) -> PtzState:
        del tolerance_deg, settle_sec
        self.pan = wrap_deg_360(pan)
        self.tilt = max(-90.0, min(90.0, float(tilt)))
        if zoom is not None:
            self.zoom = max(1.0, float(zoom))
        return self.get_position()

    def grab_bgr_image(self, timeout_sec: float = 5.0) -> np.ndarray:
        del timeout_sec
        fx, fy = interpolate_focal_px(self.zoom, self.focal_curve)
        # World pixel scale at 1x -> 1 px/px; zoom scales crop window inversely
        dpan = pan_diff_deg(self.pan, self.gt_pan)
        dtilt = self.tilt - self.gt_tilt
        # When pan increases (+right), camera views rightward (+x on canvas)
        # When tilt increases (+up), camera views upward (-y on canvas)
        cx = 1200.0 + fx * math.tan(math.radians(dpan)) / self.zoom
        cy = 800.0 - fy * math.tan(math.radians(dtilt)) / self.zoom
        half_w = (self.w / 2.0) / self.zoom
        half_h = (self.h / 2.0) / self.zoom
        src = np.float32(
            [
                [cx - half_w, cy - half_h],
                [cx + half_w, cy - half_h],
                [cx + half_w, cy + half_h],
                [cx - half_w, cy + half_h],
            ]
        )
        dst = np.float32([[0, 0], [self.w - 1, 0], [self.w - 1, self.h - 1], [0, self.h - 1]])
        M = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(self.canvas, M, (self.w, self.h))


class TestGenericServoAndRosCompatibility(unittest.TestCase):
    def test_ros_image_decoder_encodings(self) -> None:
        bgr = np.zeros((10, 12, 3), dtype=np.uint8)
        bgr[:, :] = (10, 20, 30)
        msg_bgr = SimpleNamespace(encoding="bgr8", height=10, width=12, step=36, data=bgr.tobytes())
        out_bgr = decode_ros_image_msg(msg_bgr)
        self.assertEqual(out_bgr.shape, (10, 12, 3))
        self.assertTrue(np.array_equal(out_bgr[0, 0], [10, 20, 30]))

        rgb = bgr[:, :, ::-1].copy()
        msg_rgb = SimpleNamespace(encoding="rgb8", height=10, width=12, step=36, data=rgb.tobytes())
        out_rgb = decode_ros_image_msg(msg_rgb)
        self.assertTrue(np.array_equal(out_rgb[0, 0], [10, 20, 30]))

        mono = np.full((10, 12), 128, dtype=np.uint8)
        msg_mono = SimpleNamespace(encoding="mono8", height=10, width=12, step=12, data=mono.tobytes())
        out_mono = decode_ros_image_msg(msg_mono)
        self.assertEqual(out_mono.shape, (10, 12, 3))
        self.assertEqual(int(out_mono[0, 0, 0]), 128)

    def test_closed_loop_ibvs_and_point_to_image_fallback(self) -> None:
        focal_curve = {"1.0": [600.0, 600.0], "2.0": [1200.0, 1200.0], "4.0": [2400.0, 2400.0]}
        cfg = {
            "ptz": {"move_tolerance_deg": 0.1},
            "camera": {"focal_curve_px": focal_curve, "osd_mask_boxes_norm": []},
            "servo": {
                "driver_mode": "point_to_image",  # generic actuator lacks p2i -> must auto-fallback to angle_ibvs
                "detector": "akaze",
                "gain_kp": 0.9,
                "max_iters_per_stage": 4,
                "converge_px_high_zoom": 8.0,
                "converge_px_low_zoom": 15.0,
                "work_scale": 1.0,
                "min_homography_inliers": 10,
            },
        }
        sim = SyntheticCameraAndGimbal(focal_curve, gt_pan=30.0, gt_tilt=5.0)
        ctrl = SlamVisualServoController(sim, sim, cfg)
        pose = SlamPose6DoF(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

        with tempfile.TemporaryDirectory() as td:
            spec_dir = Path(td) / "spec"
            ctrl.teach_target(spec_dir, "sim_gauge", pose, 30.0, 5.0, zoom_stages=[1.0, 2.0, 4.0])

            # Inject large unknown-depth pointing bias (pan=+4.5 deg, tilt=-3.2 deg)
            _, meta = ctrl.aim_and_capture(
                spec_dir,
                pose,
                slam_mode="none",
                enable_visual_servo=True,
                initial_ptz_bias_deg=(4.5, -3.2),
            )
            self.assertEqual(meta["driver_mode"], "angle_ibvs")
            self.assertTrue(meta["final_match"]["ok"])
            self.assertLess(meta["final_match"]["err_px"], 10.0)
            self.assertLess(abs(pan_diff_deg(meta["final_ptz"]["pan"], 30.0)), 0.3)
            self.assertLess(abs(meta["final_ptz"]["tilt"] - 5.0), 0.3)

    def test_yaw_feedforward_against_uncompensated_capture(self) -> None:
        focal_curve = {"1.0": [600.0, 600.0], "2.0": [1200.0, 1200.0]}
        cfg = {
            "extrinsics": {"base_to_gimbal_translation_m": [0, 0, 0]},
            "camera": {"focal_curve_px": focal_curve},
            "servo": {"work_scale": 1.0},
        }
        sim = SyntheticCameraAndGimbal(focal_curve)
        ctrl = SlamVisualServoController(sim, sim, cfg)
        reference_pose = SlamPose6DoF(0, 0, 0, 0, 0, 0, 1)
        yaw_change_deg = 6.0
        half_yaw = math.radians(yaw_change_deg) / 2
        rotated_pose = SlamPose6DoF(0, 0, 0, 0, 0, math.sin(half_yaw), math.cos(half_yaw))

        with tempfile.TemporaryDirectory() as td:
            ctrl.teach_target(Path(td), "gauge", reference_pose, sim.pan, sim.tilt, zoom_stages=[2.0])
            # A base turning left requires the camera to turn right to keep viewing the same gauge.
            sim.gt_pan += yaw_change_deg
            _, baseline = ctrl.aim_and_capture(Path(td), rotated_pose, slam_mode="none", enable_visual_servo=False)
            _, compensated = ctrl.aim_and_capture(
                Path(td), rotated_pose, slam_mode="attitude_only", enable_visual_servo=False,
            )

        self.assertEqual(baseline["feedforward_mode"], "open_loop_no_slam")
        self.assertEqual(compensated["feedforward_mode"], "slam_6dof_attitude_only")
        self.assertTrue(baseline["final_match"]["ok"])
        self.assertTrue(compensated["final_match"]["ok"])
        expected_err_px = focal_curve["2.0"][0] * math.tan(math.radians(yaw_change_deg))
        self.assertAlmostEqual(baseline["final_match"]["err_px"], expected_err_px, delta=4)
        self.assertLess(compensated["final_match"]["err_px"], 2.0)

    def test_single_one_x_stage_resets_zoom_for_teaching_and_capture(self) -> None:
        focal_curve = {"1.0": [600.0, 600.0], "4.0": [2400.0, 2400.0]}
        sim = SyntheticCameraAndGimbal(focal_curve)
        ctrl = SlamVisualServoController(sim, sim, {"camera": {"focal_curve_px": focal_curve}})
        pose = SlamPose6DoF(0, 0, 0, 0, 0, 0, 1)
        reference = sim.grab_bgr_image()
        with tempfile.TemporaryDirectory() as td:
            sim.move_to_position(sim.pan, sim.tilt, zoom=4.0)
            spec = ctrl.teach_target(Path(td), "gauge", pose, sim.pan, sim.tilt, zoom_stages=[1.0])
            self.assertEqual(spec["stages"][0]["zoom"], 1.0)
            self.assertEqual(sim.get_position().zoom, 1.0)
            for visual_servo in (False, True):
                with self.subTest(visual_servo=visual_servo):
                    sim.move_to_position(sim.pan, sim.tilt, zoom=4.0)
                    frame, meta = ctrl.aim_and_capture(
                        Path(td), pose, slam_mode="none", enable_visual_servo=visual_servo,
                    )
                    self.assertEqual(meta["final_ptz"]["zoom"], 1.0)
                    np.testing.assert_array_equal(frame, reference)


class TestFinalStageReliability(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.pose = SlamPose6DoF(0, 0, 0, 0, 0, 0, 1)
        self.state = PtzState(359, -17.2, 5.5)
        self.ptz, self.image = Mock(), Mock()
        self.ptz.move_to_position.side_effect = self.move
        self.ptz.get_position.side_effect = lambda: self.state
        self.ptz.supports_point_to_image.return_value = True
        self.ptz.point_to_image.side_effect = self.point
        self.point_delta = 0.5
        self.image.grab_bgr_image.return_value = np.zeros((180, 320, 3), np.uint8)

    def move(self, pan, tilt, zoom=None, **kwargs):
        self.state = PtzState(wrap_deg_360(pan), tilt, self.state.zoom if zoom is None else zoom)
        return self.state

    def point(self, *args, **kwargs):
        return self.move(self.state.pan + self.point_delta, self.state.tilt)

    def controller(self, *, errors=(260, 332, 260), **servo):
        cfg = {"servo": {"driver_mode": "point_to_image", "max_iters_per_stage": 2, **servo}}
        ctrl = SlamVisualServoController(self.ptz, self.image, cfg)
        ctrl.teach_target(self.directory, "field", self.pose, 359, -17.2, [5.5])
        ctrl.localizer.locate_target = Mock(side_effect=[
            MatchResult(False, "failed") if err is None else MatchResult(
                True, "offline", err_px=err, err_u=err, target_u=160 + err, target_v=90,
            ) for err in errors
        ])
        self.image.grab_bgr_image.reset_mock()
        self.ptz.move_to_position.reset_mock()
        return ctrl

    def test_field_regression_and_failed_match_revert_both_next_iter_and_final_verification(self):
        for iterations, errors, margin in ((2, (260, 332, 260), 15), (1, (260, 332, 260), 15),
                                            (2, (260, None, 260), 15), (1, (182, 194, 182), 10)):
            with self.subTest(iterations=iterations, errors=errors):
                ctrl = self.controller(errors=errors, max_iters_per_stage=iterations, regression_margin_px=margin)
                _, report = ctrl.aim_and_capture(self.directory, self.pose)
                self.assertTrue(report["regression_reverted"])
                self.assertEqual(report["final_ptz"], {"pan": 359, "tilt": -17.2, "zoom": 5.5})
                self.assertEqual(report["final_match"]["err_px"], errors[0])
                self.assertEqual(self.image.grab_bgr_image.call_count, 3)

    def test_best_state_updates_across_wrap_and_is_restored(self):
        ctrl = self.controller(errors=(260, 180, 210, 180), max_iters_per_stage=3)
        _, report = ctrl.aim_and_capture(self.directory, self.pose)
        self.assertTrue(report["regression_reverted"])
        self.assertEqual(report["final_ptz"]["pan"], 359.5)
        self.assertEqual(report["final_match"]["err_px"], 180)

    def test_guardrail_both_drivers_retains_zoom_and_reverifies(self):
        for driver in ("point_to_image", "angle_ibvs"):
            with self.subTest(driver=driver):
                ctrl = self.controller(errors=(260, 260), driver_mode=driver, max_servo_correction_deg=0.1)
                _, report = ctrl.aim_and_capture(self.directory, self.pose)
                self.assertTrue(report["guardrail_triggered"])
                self.assertFalse(report["regression_reverted"])
                self.assertEqual(report["final_ptz"], {"pan": 359, "tilt": -17.2, "zoom": 5.5})

    def test_guardrail_uses_shortest_pan_difference_across_zero(self):
        self.point_delta = 2
        ctrl = self.controller(errors=(260, 20), max_iters_per_stage=1, max_servo_correction_deg=3)
        _, report = ctrl.aim_and_capture(self.directory, self.pose)
        self.assertFalse(report["guardrail_triggered"])
        self.assertEqual(report["final_ptz"]["pan"], 1)
        self.assertEqual(report["outcome"]["status"], "aligned")

    def test_submargin_and_opt_out_do_not_revert(self):
        for errors, opt in (((182, 194), True), ((260, 332), False)):
            ctrl = self.controller(errors=errors, max_iters_per_stage=1, revert_on_regression=opt)
            _, report = ctrl.aim_and_capture(self.directory, self.pose)
            self.assertFalse(report["regression_reverted"])
            self.assertEqual(report["final_match"]["err_px"], errors[-1])

    def test_converged_frame_is_reused(self):
        ctrl = self.controller(errors=(20,))
        _, report = ctrl.aim_and_capture(self.directory, self.pose)
        self.assertEqual(report["outcome"]["status"], "aligned")
        self.image.grab_bgr_image.assert_called_once()

    def test_configurable_attitude_and_direct_yaw_alias(self):
        import json
        ctrl = self.controller(errors=(), attitude_mode="yaw_only", roll_pitch_gain=0)
        spec = json.loads((self.directory / "target_spec.json").read_text())
        cur = perturb_slam_pose(self.pose, droll_deg=4, dpitch_deg=6, dyaw_deg=3)
        for mode in ("attitude_only", "yaw_only"):
            pan, tilt, label = ctrl.compute_slam_feedforward(spec, cur, slam_mode=mode)
            self.assertAlmostEqual(pan, 2)
            self.assertEqual(tilt, -17.2)
            self.assertEqual(label, "slam_yaw_only")
        ctrl = self.controller(errors=())
        self.assertEqual(ctrl.compute_slam_feedforward(spec, cur, "yaw_only")[1], -17.2)
        full = ctrl.compute_slam_feedforward(spec, cur)[1]
        self.assertGreater(abs(full + 17.2), 4)


if __name__ == "__main__":
    unittest.main()
