"""Field regressions exercised through the production hook, with no ROS or hardware."""

import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from ptz_visual_servo import live_inspection_hook as live
from ptz_visual_servo.geometry import GimbalExtrinsics, NavTargetPose, compensate_ptz_attitude, wrap_deg_360
from ptz_visual_servo.registry import MatchTolerances, PointFingerprint, PointFingerprintRegistry, RegistryEntry
from ptz_visual_servo.vision import MatchResult


def matched(error):
    return MatchResult(ok=True, method="offline", err_u=error, err_px=error,
                       target_u=160 + error, target_v=90, inliers=30)


class TestLiveInspectionHook(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "config").mkdir()
        self.config_path = self.root / "config/live_hook.json"
        self.config = {"enabled": True, "auto_learn": False, "min_free_disk_gb": 0}
        self.write_config()
        (self.root / "config/unitree_b2_hikmicro.json").write_text(json.dumps({
            "camera": {"focal_curve_px": {"1": [1000, 1000], "5.5": [5500, 5500]}}
        }), encoding="utf-8")
        self.pose = NavTargetPose(0, 0, 0, 0).to_slam_pose()
        self.safety = {"target_pose": {"x": 0, "y": 0, "z": 0, "yaw_deg": 0, "yaw_rad": 0}}
        self.slam = Mock()
        self.slam.get_pose_and_safety.side_effect = lambda: (self.pose, self.safety)
        self.ops = SimpleNamespace(control=object())
        self.command = {"pan": 4.1, "tilt": -17.2, "zoom": 5.5, "set_zoom": True}
        self.pos = {"pan": 0.0, "tilt": 0.0, "zoom": 1.0}
        self.moves = []
        self.move_timeouts = []
        self.grab_timeouts = []
        self.grabs = 0
        self.now = 0.0
        self.move_cost = self.grab_cost = 0
        self.p2i_delta = 0.5
        self.p2i_calls = 0
        self.frame = np.random.default_rng(42).integers(0, 256, (180, 320, 3), dtype=np.uint8)
        self.localizer = Mock()
        self.localizer.locate_target.return_value = matched(20)
        self.logger_patch = patch.object(live, "_ensure_file_logger")
        self.logger_patch.start()
        self.addCleanup(self.logger_patch.stop)

    def write_config(self, **updates):
        self.config.update(updates)
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")

    def move(self, control, pan, tilt, zoom, **kwargs):
        self.assertIs(control, self.ops.control)
        self.now += self.move_cost
        self.pos.update(pan=wrap_deg_360(pan), tilt=tilt)
        if zoom is not None:
            self.pos["zoom"] = zoom
        self.moves.append(self.pos.copy())
        self.move_timeouts.append(kwargs.get("timeout"))
        return self.pos.copy()

    def grab(self, control, **kwargs):
        self.grabs += 1
        self.grab_timeouts.append(kwargs.get("timeout_sec"))
        self.now += self.grab_cost
        return self.frame.copy()

    def p2i(self, control, *args, **kwargs):
        self.p2i_calls += 1
        return self.move(control, self.pos["pan"] + self.p2i_delta, self.pos["tilt"], None)

    def hook(self, **overrides):
        kwargs = dict(project_root=self.root, slam_client=self.slam, grab_visible=self.grab,
                      move_ptz=self.move, call_point_to_image=self.p2i, localizer=self.localizer,
                      clock=lambda: self.now)
        kwargs.update(overrides)
        return live.LiveInspectionHook(**kwargs)

    def invoke(self, **overrides):
        hook = self.hook(**overrides)
        self.assertTrue(hook.handle(self.ops, self.command))
        self.assertEqual(json.loads((self.root / "captures/live_runs/summary.jsonl").read_text().splitlines()[-1]), hook.record)
        return hook.record

    def known(self, zooms=(5.5,)):
        directory = self.root / "captures/spec"
        directory.mkdir(parents=True, exist_ok=True)
        stages = []
        for idx, zoom in enumerate(zooms):
            filename = f"ref{idx}.jpg"
            cv2.imwrite(str(directory / filename), self.frame)
            stages.append({"zoom": zoom, "zoom_cmd": zoom, "image_file": filename, "ref_point_px": [160, 90]})
        spec = {"ref_slam_pose": NavTargetPose(0, 0, 0, 0).to_slam_pose().to_dict(),
                "ref_ptz": {"pan": self.command["pan"], "tilt": self.command["tilt"]}, "stages": stages}
        (directory / "target_spec.json").write_text(json.dumps(spec), encoding="utf-8")
        query = PointFingerprint(0, 0, 0, self.command["pan"], self.command["tilt"], self.command["zoom"])
        reg = PointFingerprintRegistry(self.root / "captures/live_point_registry.json")
        reg.register(RegistryEntry("known", str(directory), query))
        return directory

    def matches(self, *errors):
        self.localizer.locate_target.side_effect = [matched(e) if e is not None else MatchResult(False, "failed") for e in errors]

    def test_native_fallback_disabled_missing_home_and_min_zoom(self):
        self.write_config(enabled=False)
        self.assertIsNone(self.hook().handle(self.ops, self.command))
        self.write_config(enabled=True)
        self.assertIsNone(self.hook().handle(self.ops, {}))
        self.write_config(min_zoom_to_intercept=2)
        self.assertIsNone(self.hook().handle(self.ops, dict(self.command, zoom=1)))
        self.config_path.unlink()
        self.assertIsNone(self.hook().handle(self.ops, self.command))
        self.slam.get_pose_and_safety.assert_not_called()
        self.assertEqual(self.moves, [])

    def test_paths_environment_root_config_precedence_and_wrapper(self):
        self.assertEqual(self.hook().hook_path, self.config_path)
        top_config = self.root / "live_hook.json"
        top_config.write_text('{"enabled":false}')
        self.assertIsNone(self.hook().handle(self.ops, self.command))
        with patch.dict(os.environ, {"PTZ_VS_PROJECT_ROOT": str(self.root), "PTZ_VS_HOOK_CONFIG": str(self.config_path)}):
            hook = live.LiveInspectionHook(slam_client=self.slam, move_ptz=self.move, grab_visible=self.grab,
                                           localizer=self.localizer)
            self.assertEqual(hook.root, self.root.resolve())
            self.assertTrue(hook.handle(self.ops, self.command))
        self.assertIsNone(live.handle_move_to_angle(self.ops, self.command, project_root=self.root))

    def test_new_default_yaw_only_avoids_4_to_6_degree_tilt_overcompensation(self):
        self.pose = NavTargetPose(0, 0, 0, 0.02, roll_rad=0.07, pitch_rad=0.10).to_slam_pose()
        record = self.invoke()
        self.assertEqual(record["outcome"], "slam_ff_only")
        self.assertEqual(record["final_ptz"]["tilt"], -17.2)
        self.assertAlmostEqual(record["slam_ff_delta_deg"][0], 1.15)
        self.assertEqual(self.grabs, 1)
        self.assertEqual(len(self.moves), 1)

    def test_full_3d_opt_in_in_new_and_hit_branches(self):
        self.write_config(attitude_mode="full_3d", roll_pitch_gain=0.5)
        self.pose = NavTargetPose(0, 0, 0, 0, pitch_rad=0.08).to_slam_pose()
        expected = compensate_ptz_attitude(NavTargetPose(0, 0, 0, 0).to_slam_pose(), self.pose,
                                           4.1, -17.2, GimbalExtrinsics(), "full_3d", 0.5)
        self.assertAlmostEqual(self.invoke()["final_ptz"]["tilt"], expected[1])
        self.known()
        self.assertAlmostEqual(self.invoke()["final_ptz"]["tilt"], expected[1])

    def test_no_target_and_distant_target_disable_learning_and_feedforward(self):
        self.write_config(auto_learn=True)
        for target in (None, {"x": 5, "y": 0, "yaw_deg": 0}):
            with self.subTest(target=target):
                self.safety["target_pose"] = target
                record = self.invoke()
                self.assertFalse(record["nav_target_valid"])
                self.assertEqual(record["slam_ff_delta_deg"], [0, 0])
                self.assertEqual(record["outcome"], "slam_ff_only")

    def test_invalid_nav_skips_known_template_and_learning(self):
        self.known()
        self.write_config(auto_learn=True, save_before_comparison=True, max_hook_budget_sec=30)
        self.pose = NavTargetPose(3.75, 0, 0, -3.11).to_slam_pose()
        with patch.object(live.LiveInspectionHook, "_hit") as hit:
            record = self.invoke()
        hit.assert_not_called()
        self.localizer.locate_target.assert_not_called()
        self.assertFalse(record["nav_target_valid"])
        self.assertEqual(record["outcome"], "slam_ff_only")
        self.assertEqual(record["slam_ff_delta_deg"], [0.0, 0.0])
        self.assertIsNone(record["point_id"])
        self.assertEqual(self.moves, [{"pan": 4.1, "tilt": -17.2, "zoom": 5.5}])

    def test_large_slew_uses_shipped_move_timeout_and_budget(self):
        config_path = Path(live.__file__).resolve().parents[1] / "config/live_hook.json"
        self.command.update(pan=150.8, timeout=15)
        self.move_cost = 8.5
        # Avoid teaching a low-zoom stage, regardless of available disk space.
        self.pose = NavTargetPose(0.25, 0, 0, 0).to_slam_pose()
        record = self.invoke(hook_config_path=config_path)
        self.assertEqual(self.move_timeouts, [12.0])
        self.assertEqual(record["final_ptz"]["pan"], 150.8)
        self.assertFalse(record["budget_exceeded"])

    def test_move_timeout_respects_caller_config_and_remaining_budget(self):
        self.write_config(max_hook_budget_sec=20)
        self.invoke()
        self.assertEqual(self.move_timeouts[-1], 12)
        for caller, expected in ((12.5, 10.5), (5, 8), (0, 12), (-1, 12), ("10", 12), (True, 12)):
            with self.subTest(timeout=caller):
                self.command["timeout"] = caller
                self.invoke()
                self.assertEqual(self.move_timeouts[-1], expected)
        self.command["timeout"] = 15
        self.write_config(move_timeout_cap_sec=9)
        self.invoke()
        self.assertEqual(self.move_timeouts[-1], 9)
        self.write_config(max_hook_budget_sec=2)
        self.invoke()
        self.assertEqual(self.move_timeouts[-1], 2)

    def test_autolearn_publishes_readable_generation_before_registry(self):
        self.write_config(auto_learn=True)
        record = self.invoke()
        self.assertEqual(record["outcome"], "slam_ff_autolearn")
        entries = PointFingerprintRegistry(self.root / "captures/live_point_registry.json").entries
        self.assertEqual(entries[0].point_id, record["point_id"])
        spec_dir = Path(entries[0].spec_dir)
        spec = json.loads((spec_dir / "target_spec.json").read_text())
        self.assertEqual(len(spec["stages"]), 1)
        for stage in spec["stages"]:
            self.assertIsNotNone(cv2.imread(str(spec_dir / stage["image_file"])))
        self.assertEqual(spec["ref_ptz"]["tilt"], -17.2)
        self.assertEqual(self.invoke()["route"], "registry_hit_visual_servo")

    def test_low_zoom_learning_optional_before_comparison_and_real_stage_feedback(self):
        self.write_config(auto_learn=True, max_hook_budget_sec=40, save_before_comparison=True)
        self.pose = NavTargetPose(0, 0, 0, 0.02).to_slam_pose()
        record = self.invoke()
        spec = json.loads(next((self.root / "captures/live_specs").glob("*/target_spec.json")).read_text())
        self.assertEqual([s["zoom_cmd"] for s in spec["stages"]], [2, 5.5])
        self.assertEqual(record["ff_shift_px"], 20)
        self.assertTrue((self.root / "captures/live_runs" / record["tag"] / "01_before_open_loop.jpg").exists())

    def test_strict_learning_quality_gates(self):
        self.write_config(auto_learn=True)
        for x, yaw, roll, pitch in ((0.16, 0, 0, 0), (0, 0.07, 0, 0),
                                    (0, 0, 0.08, 0), (0, 0, 0, 0.08)):
            self.pose = NavTargetPose(x, 0, 0, yaw, roll_rad=roll, pitch_rad=pitch).to_slam_pose()
            self.assertEqual(self.invoke()["outcome"], "slam_ff_only")
        self.pose = NavTargetPose(0, 0, 0, 0).to_slam_pose()
        self.command["set_zoom"] = False
        self.assertEqual(self.invoke()["outcome"], "slam_ff_only")

    def test_disk_guard_logs_without_images_or_autolearn(self):
        self.write_config(auto_learn=True, save_before_comparison=True)
        with patch.object(live, "_has_disk_budget", return_value=False):
            record = self.invoke()
        self.assertFalse(record["disk_save_enabled"])
        self.assertEqual(record["route"], "slam_ff_only")
        self.assertEqual(self.grabs, 0)
        self.assertFalse((self.root / "captures/live_point_registry.json").exists())

    def test_default_ignores_rtsp_url_and_auto_without_url_uses_ros(self):
        grab_rtsp = Mock()
        with patch.dict(os.environ, PTZ_VS_RTSP_URL="rtsp://example.invalid/visible"):
            self.assertEqual(self.invoke(grab_rtsp=grab_rtsp)["image_source_used"], "ros_service")
        self.write_config(image_source="auto", rtsp_url="")
        with patch.dict(os.environ, PTZ_VS_RTSP_URL=""):
            self.assertEqual(self.invoke(grab_rtsp=grab_rtsp)["image_source_used"], "ros_service")
        grab_rtsp.assert_not_called()
        self.assertEqual(self.grab_timeouts, [6, 6])

    def test_auto_rtsp_prefers_environment_and_passes_drain_count(self):
        self.known()
        self.write_config(image_source="auto", rtsp_url="rtsp://example.invalid/config", rtsp_drain_frames=2)
        grab_rtsp = Mock(return_value=self.frame)
        url = "rtsp://example.invalid/environment"
        with patch.dict(os.environ, PTZ_VS_RTSP_URL=url):
            record = self.invoke(grab_rtsp=grab_rtsp)
        grab_rtsp.assert_called_once_with(url, timeout_sec=3.0, drain_frames=2)
        self.assertEqual(self.grabs, 0)
        self.assertEqual(record["outcome"], "aligned")
        self.assertEqual(record["image_source_used"], "rtsp")
        self.assertNotIn(url, json.dumps(record))

    def test_auto_rtsp_falls_back_with_remaining_time_without_logging_url(self):
        url = "rtsp://example.invalid/visible"
        self.write_config(image_source="auto", rtsp_url=url, max_hook_budget_sec=4)

        def failed_grab(source, **kwargs):
            self.now += 1.5
            raise TimeoutError(source)

        grab_rtsp = Mock(side_effect=failed_grab)
        with patch.dict(os.environ, PTZ_VS_RTSP_URL=""), self.assertLogs(live._logger, "WARNING") as logs:
            record = self.invoke(grab_rtsp=grab_rtsp)
        grab_rtsp.assert_called_once_with(url, timeout_sec=3.0, drain_frames=4)
        self.assertEqual(self.grab_timeouts, [2.5])
        self.assertEqual(record["image_source_used"], "rtsp_fallback_ros_service")
        self.assertNotIn(url, str(logs.output) + json.dumps(record))

    def test_rtsp_requires_url_before_motion_and_does_not_fall_back(self):
        self.write_config(image_source="rtsp")
        with patch.dict(os.environ, PTZ_VS_RTSP_URL=""):
            with self.assertRaisesRegex(ValueError, "rtsp_url"):
                self.invoke()
            self.assertEqual(self.moves, [])
            self.write_config(rtsp_url="rtsp://example.invalid/visible")
            with self.assertRaises(TimeoutError):
                self.invoke(grab_rtsp=Mock(side_effect=TimeoutError))
        self.assertEqual(self.grabs, 0)

    def test_known_wide_angle_takes_feedforward_without_relearning(self):
        self.command["zoom"] = 1
        self.write_config(auto_learn=True)
        self.known((1,))
        self.assertEqual(self.invoke()["route"], "slam_ff_only")

    def test_strict_hook_fingerprints_reject_field_collisions(self):
        self.command.update(pan=4.2, tilt=-15.7, zoom=3.5)
        self.known((3.5,))
        self.command.update(pan=4.1, tilt=-17.2, zoom=2.5)
        self.assertEqual(self.invoke()["route"], "slam_ff_only")
        self.command.update(pan=4.2, tilt=-15.7, zoom=5.8)
        reg = PointFingerprintRegistry(self.root / "captures/live_point_registry.json")
        reg.register(RegistryEntry("z55", "unused", PointFingerprint(0, 0, 0, 4.2, -15.7, 5.5)))
        self.assertEqual(self.invoke()["route"], "slam_ff_only")

    def test_converged_hit_reuses_last_frame_and_yaw_only_tilt(self):
        self.known()
        self.pose = NavTargetPose(0, 0, 0, 0.02, roll_rad=0.07, pitch_rad=0.10).to_slam_pose()
        record = self.invoke()
        self.assertEqual(record["outcome"], "aligned")
        self.assertEqual(record["final_ptz"]["tilt"], -17.2)
        self.assertEqual(self.grabs, 1)
        self.localizer.locate_target.assert_called_once()
        self.assertEqual(len(record["trace"]), 1)
        self.assertEqual(self.p2i_calls, 0)

    def test_real_localizer_is_used_by_default_without_ros(self):
        self.known()
        record = self.invoke(localizer=None)
        self.assertEqual(record["outcome"], "aligned")
        self.assertLess(record["after_err_px"], 1)
        self.assertEqual(self.grabs, 1)

    def test_known_command_without_zoom_uses_template_zoom(self):
        self.command["zoom"] = 1
        self.known((5.5,))
        self.command["set_zoom"] = False
        record = self.invoke()
        self.assertEqual(record["route"], "registry_hit_visual_servo")
        self.assertEqual(record["final_ptz"]["zoom"], 5.5)

    def test_requested_nearby_zoom_is_commanded_directly_at_final_stage(self):
        self.known()
        self.command["zoom"] = 5.6
        record = self.invoke()
        self.assertEqual(record["final_ptz"]["zoom"], 5.6)
        self.assertEqual(self.grabs, 1)

    def test_zoom_change_during_point_to_image_is_restored_and_verified(self):
        self.known()
        self.write_config(max_iters_final=1)
        self.matches(260, 20, 20)
        def changed_zoom(control, *args, **kwargs):
            return self.move(control, self.pos["pan"] + 0.5, self.pos["tilt"], 4)
        record = self.invoke(call_point_to_image=changed_zoom)
        self.assertEqual(record["final_ptz"]["zoom"], 5.5)
        self.assertEqual(record["outcome"], "aligned")
        self.assertEqual(self.grabs, 3)

    def test_improvement_includes_post_step_verification(self):
        self.known()
        self.matches(260, 180, 25)
        record = self.invoke()
        self.assertEqual(record["after_err_px"], 25)
        self.assertEqual(self.grabs, 3)
        self.assertEqual(self.p2i_calls, 2)
        self.assertFalse(record["regression_reverted"])

    def test_omitted_final_limit_keeps_two_corrections(self):
        self.known()
        self.matches(540, 130, 42)
        record = self.invoke()
        self.assertEqual(self.p2i_calls, 2)
        self.assertEqual(record["after_err_px"], 42)
        self.assertEqual(record["outcome"], "out_of_tolerance")

    def test_third_final_correction_converges_when_budget_allows(self):
        self.known()
        self.write_config(max_iters_final=3, max_hook_budget_sec=14)
        self.matches(540, 130, 42, 18)
        self.grab_cost = 2
        record = self.invoke()
        self.assertEqual([step["px"] for step in record["trace"]], [540, 130, 42])
        self.assertEqual(self.p2i_calls, 3)
        self.assertEqual(record["after_err_px"], 18)
        self.assertEqual(record["outcome"], "aligned")

    def test_deadline_after_second_correction_still_verifies_without_a_third(self):
        self.known()
        self.write_config(max_iters_final=3, max_hook_budget_sec=3)
        self.move_cost = 1  # Initial slew and two corrections consume the entire budget.
        self.matches(540, 130, 42)
        record = self.invoke()
        self.assertEqual(self.p2i_calls, 2)
        self.assertEqual(self.grab_timeouts, [2, 1, 6])
        self.assertEqual(record["after_err_px"], 42)
        self.assertEqual(record["outcome"], "out_of_tolerance")

    def test_field_260_to_332_regression_reverts_on_next_iteration(self):
        self.known()
        self.matches(260, 332, 260)
        record = self.invoke()
        self.assertTrue(record["regression_reverted"])
        self.assertEqual(record["outcome"], "regression_reverted")
        self.assertEqual(record["final_ptz"], {"pan": 4.1, "tilt": -17.2, "zoom": 5.5})
        self.assertEqual(record["after_err_px"], 260)
        self.assertEqual(self.move_timeouts[-1], 12)

    def test_field_182_to_194_regression_uses_configured_margin_post_step(self):
        self.known()
        self.write_config(max_iters_final=1, regression_margin_px=10)
        self.matches(182, 194, 182)
        record = self.invoke()
        self.assertTrue(record["regression_reverted"])
        self.assertEqual(record["after_err_px"], 182)

    def test_best_is_updated_after_improvement_then_reverted(self):
        self.known()
        self.write_config(max_iters_final=3)
        self.matches(260, 180, 210, 180)
        record = self.invoke()
        self.assertTrue(record["regression_reverted"])
        self.assertEqual(record["final_ptz"]["pan"], 4.6)

    def test_failed_match_after_step_reverts_and_reverifies(self):
        self.known()
        self.matches(260, None, 260)
        record = self.invoke()
        self.assertTrue(record["regression_reverted"])
        self.assertTrue(record["final_match_ok"])

    def test_failed_initial_match_reports_target_not_found(self):
        self.known()
        self.matches(None)
        record = self.invoke()
        self.assertEqual(record["outcome"], "target_not_found")
        self.assertIsNone(record["after_err_px"])
        self.assertEqual(self.grabs, 1)

    def test_regression_disabled_and_submargin_errors_do_not_revert(self):
        self.known()
        self.write_config(max_iters_final=1, revert_on_regression=False)
        self.matches(260, 332)
        self.assertFalse(self.invoke()["regression_reverted"])
        self.write_config(revert_on_regression=True)
        self.matches(182, 194)
        self.assertFalse(self.invoke()["regression_reverted"])

    def test_both_drivers_guardrail_revert_at_target_zoom(self):
        self.known()
        self.p2i_delta = 7
        self.matches(260, 260)
        record = self.invoke()
        self.assertTrue(record["guardrail_triggered"])
        self.assertEqual(record["outcome"], "guardrail_reverted")
        self.assertEqual(record["final_ptz"]["pan"], 4.1)
        self.assertEqual(record["final_ptz"]["zoom"], 5.5)
        self.write_config(driver_mode="angle_ibvs", max_servo_correction_deg=0.1)
        self.matches(260, 260)
        self.assertTrue(self.invoke()["guardrail_triggered"])

    def test_angle_driver_can_converge(self):
        self.known()
        self.write_config(driver_mode="angle_ibvs")
        self.matches(260, 10)
        record = self.invoke()
        self.assertEqual(record["outcome"], "aligned")
        self.assertGreater(record["final_ptz"]["pan"], 4.1)
        self.assertEqual(self.p2i_calls, 0)

    def test_before_diagnostic_reserves_budget_and_final_gets_iteration(self):
        self.known((2, 5.5))
        self.write_config(save_before_comparison=True, max_hook_budget_sec=6)
        record = self.invoke()
        self.assertEqual([m["zoom"] for m in self.moves], [5.5])
        self.assertEqual([t["z"] for t in record["trace"]], [5.5])
        self.assertIsNone(record["before_err_px"])

    def test_before_diagnostic_enabled_with_ample_budget(self):
        self.known()
        self.write_config(save_before_comparison=True, max_hook_budget_sec=30)
        record = self.invoke()
        self.assertEqual(record["before_err_px"], 20)
        self.assertEqual(self.grabs, 2)
        self.assertTrue((self.root / "captures/live_runs" / record["tag"] / "compare_before_after.jpg").exists())

    def test_tiny_positive_budget_and_zero_config_iters_still_measure_once(self):
        self.known()
        self.write_config(max_hook_budget_sec=0.01, max_iters_final=0)
        self.grab_cost = 0.1
        record = self.invoke()
        self.assertEqual(len(record["trace"]), 1)
        self.assertEqual(self.p2i_calls, 0)

    def test_already_exceeded_budget_skips_loop_but_captures_actual_final_state(self):
        self.known()
        self.write_config(max_hook_budget_sec=0.01)
        self.move_cost = 0.1
        record = self.invoke()
        self.assertEqual(record["trace"], [])
        self.assertTrue(record["budget_exceeded"])
        self.assertEqual(record["after_err_px"], 20)

    def test_last_correction_is_verified_after_deadline(self):
        self.known()
        self.write_config(max_hook_budget_sec=1, max_iters_final=1, move_timeout_cap_sec=8)
        self.grab_cost = 0.7
        self.matches(260, 332, 260)
        record = self.invoke()
        self.assertTrue(record["regression_reverted"])
        self.assertTrue(record["budget_exceeded"])
        self.assertEqual(self.move_timeouts[-1], 8)
        self.assertEqual(self.grab_timeouts[-2:], [6, 6])

    def test_low_stage_guardrail_still_attempts_final_stage(self):
        self.known((2, 5.5))
        self.p2i_delta = 7
        self.matches(260, 260, 20)
        record = self.invoke()
        self.assertEqual(record["trace"][-1]["z"], 5.5)
        self.assertEqual(record["final_ptz"]["zoom"], 5.5)

    def test_bad_or_missing_template_fails_before_any_motion(self):
        directory = self.known()
        path = directory / "target_spec.json"
        spec = json.loads(path.read_text())
        spec["stages"][0]["zoom"] = 4
        path.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, "Re-teach"):
            self.invoke()
        spec["stages"][0]["zoom"] = 5.5
        path.write_text(json.dumps(spec))
        (directory / "ref0.jpg").unlink()
        with self.assertRaises(OSError):
            self.invoke()
        self.assertEqual(self.moves, [])

    def test_template_encoder_failure_never_registers_partial_spec(self):
        self.write_config(auto_learn=True, max_hook_budget_sec=30)
        real_write = cv2.imwrite
        def fail_second_template(path, image, *params):
            return False if "01_ref.jpg" in path else real_write(path, image, *params)
        with patch("ptz_visual_servo.storage.cv2.imwrite", side_effect=fail_second_template):
            with self.assertRaisesRegex(OSError, "Cannot write image"):
                self.invoke()
        self.assertFalse((self.root / "captures/live_point_registry.json").exists())
        self.assertEqual(list((self.root / "captures/live_specs").rglob("*.jpg")), [])
        self.assertEqual(list((self.root / "captures/live_specs").rglob("target_spec.json")), [])

    def test_template_manifest_failure_cleans_generation_without_registering(self):
        self.write_config(auto_learn=True)
        with patch.object(Path, "replace", side_effect=OSError("manifest blocked")):
            with self.assertRaisesRegex(OSError, "manifest blocked"):
                self.invoke()
        self.assertFalse((self.root / "captures/live_point_registry.json").exists())
        self.assertEqual(list((self.root / "captures/live_specs").rglob("*.jpg")), [])
        self.assertEqual(list((self.root / "captures/live_specs").rglob("target_spec.json")), [])

    def test_registry_failure_never_publishes_invalid_registry_entry(self):
        self.write_config(auto_learn=True)
        with patch.object(PointFingerprintRegistry, "save", side_effect=OSError("registry blocked")):
            with self.assertRaisesRegex(OSError, "registry blocked"):
                self.invoke()
        self.assertFalse((self.root / "captures/live_point_registry.json").exists())
        spec = next((self.root / "captures/live_specs").glob("*/target_spec.json"))
        self.assertIsNotNone(cv2.imread(str(spec.parent / json.loads(spec.read_text())["stages"][0]["image_file"])))


class TestLiveHardwareBoundaries(unittest.TestCase):
    def test_rtsp_drains_then_decodes_once_and_releases(self):
        frame = np.zeros((12, 20, 3), np.uint8)
        with patch.object(cv2, "VideoCapture") as capture:
            cap = capture.return_value
            cap.retrieve.return_value = (True, frame)
            image = live._grab_rtsp("rtsp://example.invalid/visible", timeout_sec=1.5)
        self.assertIs(image, frame)
        self.assertEqual(cap.open.call_args.args[2], [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 1500, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1500,
        ])
        self.assertEqual(cap.grab.call_count, 4)
        cap.retrieve.assert_called_once_with()
        cap.release.assert_called_once_with()

    def test_rtsp_releases_on_failure_or_timeout(self):
        for failure in ("open", "grab", "retrieve", "timeout"):
            with self.subTest(failure=failure), patch.object(cv2, "VideoCapture") as capture:
                cap = capture.return_value
                cap.open.return_value = failure != "open"
                cap.grab.return_value = failure != "grab"
                cap.retrieve.return_value = (False, None)
                now = 4 if failure == "timeout" else 0
                with patch.object(live.time, "monotonic", side_effect=[0] + [now] * 5):
                    with self.assertRaises(TimeoutError if failure == "timeout" else RuntimeError):
                        live._grab_rtsp("rtsp://example.invalid/visible")
                cap.release.assert_called_once_with()

    def test_precise_move_retries_and_refuses_missing_feedback(self):
        control = Mock()
        control.ptz_control.side_effect = [False, True]
        control.get_current_position.return_value = {"pan": 1, "tilt": 0, "zoom": 5.5}
        pos = live._move_ptz_precise(control, 361, 0, 5.5, settle_sec=0)
        self.assertEqual(pos["pan"], 1)
        self.assertEqual(control.ptz_control.call_count, 2)
        control.ptz_control.side_effect = None
        control.ptz_control.return_value = False
        with self.assertRaisesRegex(RuntimeError, "did not reach"):
            live._move_ptz_precise(control, 1, 0, None, settle_sec=0)
        control.ptz_control.return_value = True
        control.get_current_position.return_value = None
        with self.assertRaisesRegex(RuntimeError, "verify"):
            live._move_ptz_precise(control, 1, 0, None, settle_sec=0)
        control.get_current_position.return_value = {"zoom": 4}
        with self.assertRaisesRegex(RuntimeError, "zoom"):
            live._move_ptz_precise(control, 1, 0, 5.5, settle_sec=0)

    def test_ros_unavailable_timeout_and_success(self):
        node, rclpy, client = Mock(), Mock(), Mock()
        client.srv_name = "offline"
        client.wait_for_service.return_value = False
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            live._call_ros(node, rclpy, client, object())
        client.wait_for_service.return_value = True
        future = client.call_async.return_value
        future.done.return_value = False
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            live._call_ros(node, rclpy, client, object())
        future.cancel.assert_called_once()
        future.done.return_value = True
        future.result.return_value = None
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            live._call_ros(node, rclpy, client, object())
        future.result.return_value = "ok"
        self.assertEqual(live._call_ros(node, rclpy, client, object()), "ok")

    def test_grab_and_point_to_image_use_injected_ros_boundary(self):
        img = np.zeros((12, 20, 3), np.uint8)
        _, encoded = cv2.imencode(".jpg", img)
        service = SimpleNamespace(Request=SimpleNamespace)
        clients = (Mock(), Mock(), (Mock(), service), (Mock(), service))
        response = SimpleNamespace(success=True, image_names=["thermal", "visible"],
                                   images_base64=["bad", base64.b64encode(encoded).decode()])
        control = Mock()
        control.get_current_position.return_value = {"pan": 0, "tilt": 0, "zoom": 1}
        with patch.object(live, "_get_shared_ros_clients", return_value=clients), patch.object(live, "_call_ros", return_value=response) as call:
            self.assertEqual(live._grab_visible(control).shape, img.shape)
            live._call_point_to_image(control, 100, -20, 20, 12, settle_sec=0)
            req = call.call_args.args[3]
            self.assertEqual((req.x, req.y), (19, 0))
            response.success = False
            response.message = "camera offline"
            with self.assertRaises(RuntimeError):
                live._grab_visible(control)
            with self.assertRaises(RuntimeError):
                live._call_point_to_image(control, 0, 0, 20, 12, settle_sec=0)
            response.success = True
            response.image_names = []
            with self.assertRaisesRegex(RuntimeError, "No visible"):
                live._grab_visible(control)
            control.get_current_position.return_value = None
            with self.assertRaisesRegex(RuntimeError, "Cannot read"):
                live._call_point_to_image(control, 0, 0, 20, 12, settle_sec=0)


if __name__ == "__main__":
    unittest.main()
