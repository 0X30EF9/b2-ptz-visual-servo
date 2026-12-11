"""Unit tests for 6DoF SLAM compensation, dual-view triangulation, and depth-free IBVS."""

import math
import unittest
from dataclasses import replace

import numpy as np

from ptz_visual_servo.geometry import (
    GimbalExtrinsics,
    SlamPose6DoF,
    compensate_ptz_attitude_only,
    compensate_ptz_attitude,
    compensate_ptz_yaw_only,
    compensate_ptz_from_target_3d,
    compensate_ptz_with_depth,
    pan_diff_deg,
    perturb_slam_pose,
    pixel_error_to_ptz_delta,
    ptz_to_ray_gimbal,
    ray_gimbal_to_ptz,
    triangulate_rays,
)


class TestGeometry(unittest.TestCase):
    def test_yaw_only_ignores_field_roll_pitch_and_wraps_both_signs(self):
        ref = perturb_slam_pose(SlamPose6DoF(0, 0, 0, 0, 0, 0, 1), dyaw_deg=179)
        cur = perturb_slam_pose(SlamPose6DoF(20, 30, 2, 0, 0, 0, 1),
                                droll_deg=4, dpitch_deg=6, dyaw_deg=-179)
        self.assertEqual(compensate_ptz_yaw_only(ref, cur, 359, -17.2), (1.0, -17.2))
        ext = replace(GimbalExtrinsics(), pan_clockwise_positive=False)
        self.assertEqual(compensate_ptz_yaw_only(ref, cur, 1, 99, ext), (359.0, 90.0))
        self.assertEqual(compensate_ptz_yaw_only(ref, cur, 1, -99, ext)[1], -90.0)

    def test_attitude_dispatch_gain_endpoints_and_invalid_modes(self):
        ref = self.base_pose
        cur = perturb_slam_pose(ref, dpitch_deg=6)
        yaw = compensate_ptz_yaw_only(ref, cur, 0, -17.2)
        full = compensate_ptz_attitude_only(ref, cur, 0, -17.2)
        self.assertEqual(compensate_ptz_attitude(ref, cur, 0, -17.2), full)
        self.assertEqual(compensate_ptz_attitude(ref, cur, 0, -17.2, attitude_mode="yaw_only"), yaw)
        for gain in (0, -1):
            self.assertEqual(compensate_ptz_attitude(ref, cur, 0, -17.2, roll_pitch_gain=gain), yaw)
        values = [compensate_ptz_attitude(ref, cur, 0, -17.2, roll_pitch_gain=g)[1]
                  for g in (0, 0.25, 0.5, 0.75, 1)]
        np.testing.assert_allclose(values, [-17.2, -15.7, -14.2, -12.7, -11.2], atol=1e-6)
        for mode in ("bad", "", "YAW_ONLY"):
            with self.assertRaises(ValueError):
                compensate_ptz_attitude(ref, cur, 0, 0, attitude_mode=mode, roll_pitch_gain=0)
        for gain in (float("nan"), float("inf"), 1.1):
            with self.assertRaises(ValueError):
                compensate_ptz_attitude(ref, cur, 0, 0, roll_pitch_gain=gain)

    def setUp(self) -> None:
        self.ext = GimbalExtrinsics(
            t_base_to_gimbal=(0.22, 0.0, 0.28),
            rpy_deg=(0.0, 0.0, 0.0),
            pan_clockwise_positive=True,
            tilt_up_positive=True,
        )
        self.base_pose = SlamPose6DoF(x=1.0, y=2.0, z=0.1, q_x=0.0, q_y=0.0, q_z=0.0, q_w=1.0)

    def test_ptz_ray_roundtrip(self) -> None:
        for pan, tilt in [(0.0, 0.0), (24.5, 6.8), (180.0, -15.2), (355.0, 42.0)]:
            v = ptz_to_ray_gimbal(pan, tilt, self.ext)
            p2, t2 = ray_gimbal_to_ptz(v, self.ext)
            self.assertAlmostEqual(pan_diff_deg(p2, pan), 0.0, places=6)
            self.assertAlmostEqual(t2, tilt, places=6)

    def test_yaw_attitude_compensation_sign(self) -> None:
        # Robot yaws left (+5 deg CCW). Since PTZ pan is clockwise-positive, pan must increase by +5 deg to keep aiming at same world ray.
        cur = perturb_slam_pose(self.base_pose, dyaw_deg=5.0)
        p, t = compensate_ptz_attitude_only(self.base_pose, cur, ref_pan_deg=20.0, ref_tilt_deg=0.0, extrinsics=self.ext)
        self.assertAlmostEqual(pan_diff_deg(p, 25.0), 0.0, places=4)
        self.assertAlmostEqual(t, 0.0, places=4)

    def test_pitch_and_roll_compensation(self) -> None:
        # Nose tilts down (+4 deg pitch about +Y right-hand rule), so gimbal must tilt UP (+4 deg) when facing forward (pan=0).
        cur = perturb_slam_pose(self.base_pose, dpitch_deg=4.0)
        p, t = compensate_ptz_attitude_only(self.base_pose, cur, ref_pan_deg=0.0, ref_tilt_deg=10.0, extrinsics=self.ext)
        self.assertAlmostEqual(pan_diff_deg(p, 0.0), 0.0, places=4)
        self.assertAlmostEqual(t, 14.0, places=4)

    def test_dual_view_triangulation_and_full_6dof_recovery(self) -> None:
        target_world = np.array([6.5, 0.8, 1.4], dtype=np.float64)
        pose1 = self.base_pose
        pose2 = perturb_slam_pose(self.base_pose, dx=-0.2, dy=1.1, dz=0.05, droll_deg=2.0, dpitch_deg=-3.0, dyaw_deg=8.0)

        p1, t1 = compensate_ptz_from_target_3d(pose1, target_world, self.ext)
        p2, t2 = compensate_ptz_from_target_3d(pose2, target_world, self.ext)

        tri = triangulate_rays([(pose1, p1, t1), (pose2, p2, t2)], self.ext)
        est = np.array(tri["target_map_xyz"])
        self.assertLess(float(np.linalg.norm(est - target_world)), 1e-6)
        self.assertLess(tri["mean_residual_m"], 1e-6)

        # Verify depth-based compensation matches exact 3D inverse kinematics
        p2_est, t2_est = compensate_ptz_with_depth(pose1, pose2, p1, t1, tri["depths_m"][0], self.ext)
        self.assertAlmostEqual(pan_diff_deg(p2_est, p2), 0.0, places=4)
        self.assertAlmostEqual(t2_est, t2, places=4)

    def test_ibvs_pixel_error_and_roll_decoupling(self) -> None:
        # Target right of center (+200 px) and above center (-100 px) -> pan+, tilt+
        dp, dt = pixel_error_to_ptz_delta(200.0, -100.0, fx_px=4716.0, fy_px=4580.0, camera_roll_deg=0.0, gain_kp=1.0)
        self.assertGreater(dp, 2.0)
        self.assertGreater(dt, 1.0)

        # With 90 deg roll, image +u maps to vertical axis
        dp90, dt90 = pixel_error_to_ptz_delta(200.0, 0.0, fx_px=4000.0, fy_px=4000.0, camera_roll_deg=90.0, gain_kp=1.0)
        self.assertAlmostEqual(dp90, 0.0, places=5)
        self.assertLess(dt90, -2.0)


if __name__ == "__main__":
    unittest.main()
