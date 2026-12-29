"""Field regressions exercised through the production hook, with no ROS or hardware."""

import base64
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import URLError

import cv2
import numpy as np

from ptz_visual_servo import live_inspection_hook as live
from ptz_visual_servo.geometry import GimbalExtrinsics, NavTargetPose, compensate_ptz_attitude, wrap_deg_360
from ptz_visual_servo.registry import MatchTolerances, PointFingerprint, PointFingerprintRegistry, RegistryEntry
from ptz_visual_servo.vision import MatchResult
from ptz_visual_servo.zoom_settle import ZoomSettleConfig


def matched(error):
    return MatchResult(ok=True, method="offline", err_u=error, err_px=error,
                       target_u=160 + error, target_v=90, inliers=30)


class TestLiveInspectionHook(unittest.TestCase):
    def setUp(self):
        # Never use the operator's camera URLs, credentials or live hook config.
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in tuple(os.environ):
            if key.startswith("PTZ_VS_"):
                del os.environ[key]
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

    def known(self, zooms=(5.5,), *, note="", frame=None):
        directory = self.root / "captures/spec"
        directory.mkdir(parents=True, exist_ok=True)
        stages = []
        ref_frame = self.frame if frame is None else frame
        for idx, zoom in enumerate(zooms):
            filename = f"ref{idx}.jpg"
            cv2.imwrite(str(directory / filename), ref_frame)
            stages.append({"zoom": zoom, "zoom_cmd": zoom, "image_file": filename, "ref_point_px": [160, 90]})
        spec = {"ref_slam_pose": NavTargetPose(0, 0, 0, 0).to_slam_pose().to_dict(),
                "ref_ptz": {"pan": self.command["pan"], "tilt": self.command["tilt"]}, "stages": stages}
        (directory / "target_spec.json").write_text(json.dumps(spec), encoding="utf-8")
        query = PointFingerprint(0, 0, 0, self.command["pan"], self.command["tilt"], self.command["zoom"])
        reg = PointFingerprintRegistry(self.root / "captures/live_point_registry.json")
        reg.register(RegistryEntry("known", str(directory), query, note))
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

    def test_default_ignores_camera_urls_and_auto_without_urls_uses_ros(self):
        snapshot, grab_rtsp = Mock(), Mock()
        with patch.dict(os.environ, PTZ_VS_RTSP_URL="rtsp://example.invalid/visible",
                        PTZ_VS_SNAPSHOT_URL="http://example.invalid/picture"):
            record = self.invoke(grab_http_snapshot=snapshot, grab_rtsp=grab_rtsp)
            self.assertEqual(record["image_source_used"], "ros_service")
        self.write_config(image_source="auto")
        record = self.invoke(grab_http_snapshot=snapshot, grab_rtsp=grab_rtsp)
        self.assertEqual(record["image_source_used"], "ros_service")
        snapshot.assert_not_called()
        grab_rtsp.assert_not_called()
        self.assertEqual(self.grab_timeouts, [6, 6])

    def test_unknown_image_source_rejected_before_motion(self):
        self.write_config(image_source="unsupported")
        with self.assertRaisesRegex(ValueError, "image_source"):
            self.invoke()
        self.assertEqual(self.moves, [])

    def test_http_snapshot_config_and_environment_precedence(self):
        url = "http://example.invalid/config"
        env_url = "http://example.invalid/environment"
        self.write_config(image_source="http_snapshot", snapshot_url=f" {url} ",
                          snapshot_username="config-user", snapshot_password="config-pass",
                          http_snapshot_timeout_sec=1.25, rtsp_url="rtsp://example.invalid/visible")
        grab_rtsp = Mock()
        for env, expected_url, username, password in (
            ({}, url, "config-user", "config-pass"),
            (dict(PTZ_VS_SNAPSHOT_URL=f" {env_url} ", PTZ_VS_SNAPSHOT_USERNAME="env-user",
                  PTZ_VS_SNAPSHOT_PASSWORD="env-pass"), env_url, "env-user", "env-pass"),
            (dict(PTZ_VS_SNAPSHOT_URL="", PTZ_VS_SNAPSHOT_USERNAME="", PTZ_VS_SNAPSHOT_PASSWORD=""),
             url, "", ""),
        ):
            with self.subTest(env=env), patch.dict(os.environ, env):
                snapshot = Mock(return_value=self.frame)
                record = self.invoke(grab_http_snapshot=snapshot, grab_rtsp=grab_rtsp)
                snapshot.assert_called_once_with(expected_url, username=username, password=password, timeout_sec=1.25)
                self.assertEqual(record["image_source_used"], "http_snapshot")
        grab_rtsp.assert_not_called()
        self.assertEqual(self.grabs, 0)

    def test_http_snapshot_requires_url_before_motion_and_does_not_fall_back(self):
        self.write_config(image_source="http_snapshot", snapshot_url="  ", rtsp_url="rtsp://example.invalid/visible")
        with self.assertRaisesRegex(ValueError, "http_snapshot requires PTZ_VS_SNAPSHOT_URL or snapshot_url"):
            self.invoke()
        self.assertEqual(self.moves, [])
        self.write_config(snapshot_url="http://example.invalid/picture")
        grab_rtsp = Mock()
        with self.assertRaises(TimeoutError):
            self.invoke(grab_http_snapshot=Mock(side_effect=TimeoutError), grab_rtsp=grab_rtsp)
        grab_rtsp.assert_not_called()
        self.assertEqual(self.grabs, 0)

    def test_auto_prefers_http_snapshot_for_visual_servo(self):
        self.known()
        url = "http://example.invalid/picture"
        self.write_config(image_source="auto", snapshot_url=url, rtsp_url="rtsp://example.invalid/visible")
        snapshot, grab_rtsp = Mock(return_value=self.frame), Mock()
        record = self.invoke(grab_http_snapshot=snapshot, grab_rtsp=grab_rtsp)
        snapshot.assert_called_once_with(url, username="", password="", timeout_sec=3.0)
        grab_rtsp.assert_not_called()
        self.assertEqual(self.grabs, 0)
        self.assertEqual(record["outcome"], "aligned")
        self.assertEqual(record["image_source_used"], "http_snapshot")
        self.assertNotIn(url, json.dumps(record))

    def use_precise_move(self, **config):
        """Exercise the real move helper with instantaneous angle and zoom feedback."""
        self.write_config(zoom_poll_interval_sec=0.01, focus_poll_interval_sec=0.01,
                          focus_min_wait_sec=0, focus_fixed_fallback_sec=0.001, **config)

        def advance(seconds):
            self.now += seconds

        timer = patch.object(live, "time", wraps=live.time)
        clock = timer.start()
        self.addCleanup(timer.stop)
        clock.perf_counter.side_effect = lambda: self.now
        clock.sleep.side_effect = advance
        control = self.ops.control = Mock()
        control.get_current_position.side_effect = self.pos.copy

        def send(**cmd):
            self.move(control, cmd["pan"], cmd["tilt"], cmd["zoom"] if cmd["set_zoom"] else None)
            return True

        control.ptz_control.side_effect = send

    def test_http_focus_frame_reused_once_then_fresh_verification_after_point_to_image(self):
        self.known()
        self.matches(260, 20)
        self.use_precise_move(image_source="http_snapshot", snapshot_url="http://camera.invalid/picture",
                              max_hook_budget_sec=2, move_timeout_cap_sec=1.5)
        # One jump in sharpness and two stable comparisons, then a new view after correction.
        settled, corrected = self.frame.copy(), self.frame.copy()
        snapshot = Mock(side_effect=[self.frame // 4, self.frame, self.frame, settled, corrected])
        record = self.invoke(move_ptz=None, grab_http_snapshot=snapshot)
        self.assertEqual(record["focus_reason"], "af_converged")
        self.assertGreater(record["zoom_wait_sec"], 0)
        self.assertGreater(record["focus_wait_sec"], 0)
        self.assertEqual(record["image_source_used"], "http_snapshot")
        self.assertEqual(self.grabs, 0)
        self.assertEqual(snapshot.call_count, 5)
        self.assertTrue(all(0 < call.kwargs["timeout_sec"] <= 1.5 for call in snapshot.call_args_list[:4]))
        self.assertEqual(self.p2i_calls, 1)
        first, second = self.localizer.locate_target.call_args_list
        self.assertIs(first.args[1], settled)
        self.assertIs(second.args[1], corrected)

    def test_focus_metrics_accumulate_across_stages_and_reset_on_next_handle(self):
        self.known((2, 5.5))
        self.use_precise_move(image_source="auto", snapshot_url="http://camera.invalid/picture",
                              focus_no_sweep_exit_sec=0)
        snapshot = Mock(return_value=self.frame)
        hook = self.hook(move_ptz=None, grab_http_snapshot=snapshot)
        self.assertTrue(hook.handle(self.ops, self.command))
        self.assertEqual(hook.record["focus_reason"], "stable_no_sweep")
        self.assertEqual(hook.record["focus_frames_checked"], 6)
        self.assertAlmostEqual(hook.record["zoom_wait_sec"], 0.02)
        self.assertAlmostEqual(hook.record["focus_wait_sec"], 0.04)
        self.assertEqual(snapshot.call_count, 6)

        # Skip the optional low stage so the lens stays at the same zoom.
        self.write_config(max_hook_budget_sec=5)
        self.assertTrue(hook.handle(self.ops, self.command))
        self.assertEqual(hook.record["focus_reason"], "skipped_no_zoom_change")
        for field in ("focus_frames_checked", "zoom_wait_sec", "focus_wait_sec"):
            self.assertEqual(hook.record[field], 0)
        self.assertEqual(snapshot.call_count, 7)

    def test_snapshot_uses_only_budget_left_after_angles_and_zoom(self):
        self.use_precise_move(image_source="http_snapshot", snapshot_url="http://camera.invalid/picture",
                              max_hook_budget_sec=0.5)
        self.move_cost = 0.45

        def snapshot(url, *, timeout_sec, **kwargs):
            self.now += timeout_sec
            return self.frame

        grab = Mock(side_effect=snapshot)
        record = self.invoke(move_ptz=None, grab_http_snapshot=grab)
        grab.assert_called_once()
        self.assertAlmostEqual(grab.call_args.kwargs["timeout_sec"], 0.04)
        self.assertEqual(record["focus_reason"], "timeout_cap")
        self.assertEqual(record["focus_frames_checked"], 1)
        self.assertAlmostEqual(self.now, 0.5)

    def test_ros_focus_uses_fixed_wait_then_grabs_only_one_final_image(self):
        self.use_precise_move(image_source="ros_service", snapshot_url="http://camera.invalid/picture")
        snapshot = Mock()
        record = self.invoke(move_ptz=None, grab_http_snapshot=snapshot)
        self.assertEqual(record["focus_reason"], "fixed_wait")
        self.assertEqual(record["image_source_used"], "ros_service")
        self.assertEqual(self.grabs, 1)
        snapshot.assert_not_called()

    def test_auto_http_focus_failure_only_falls_back_to_ros_for_final_image(self):
        self.use_precise_move(image_source="auto", snapshot_url="http://camera.invalid/picture")
        snapshot = Mock(side_effect=TimeoutError)
        with self.assertLogs(live._logger, "WARNING"):
            record = self.invoke(move_ptz=None, grab_http_snapshot=snapshot)
        self.assertEqual(record["focus_reason"], "grab_error_fallback")
        self.assertEqual(record["image_source_used"], "http_snapshot_fallback_ros_service")
        self.assertEqual(snapshot.call_count, 3)  # Two focus attempts plus the final image.
        self.assertEqual(self.grabs, 1)

    def test_custom_move_needs_only_existing_keywords_and_invalidates_pending_frame(self):
        def legacy_move(control, pan, tilt, zoom, *, timeout):
            return self.move(control, pan, tilt, zoom, timeout=timeout)

        hook = self.hook(move_ptz=legacy_move)
        self.assertTrue(hook.handle(self.ops, self.command))
        hook._settled_frame = self.frame
        hook._move(self.ops.control, 3, 4, None)
        self.assertIsNone(hook._settled_frame)

    def test_auto_retries_snapshot_for_required_verification_via_wrapper(self):
        self.known()
        self.matches(260, 20)
        url = "http://example.invalid/picture"
        self.write_config(image_source="auto", snapshot_url=url, http_snapshot_timeout_sec=2,
                          max_hook_budget_sec=1, max_iters_final=1)
        self.move_cost = 0.5  # Initial slew plus correction exhaust the optional budget.
        snapshot = Mock(side_effect=[TimeoutError, self.frame])
        with self.assertLogs(live._logger, "WARNING"):
            handled = live.handle_move_to_angle(
                self.ops, self.command, project_root=self.root, slam_client=self.slam, localizer=self.localizer,
                move_ptz=self.move, call_point_to_image=self.p2i, grab_http_snapshot=snapshot,
                grab_visible=self.grab, clock=lambda: self.now,
            )
        self.assertTrue(handled)
        self.assertEqual([call.kwargs["timeout_sec"] for call in snapshot.call_args_list], [0.5, 2.0])
        self.assertEqual(self.grab_timeouts, [0.5])
        record = json.loads((self.root / "captures/live_runs/summary.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(record["image_source_used"], "http_snapshot")
        self.assertEqual(record["outcome"], "aligned")

    def test_auto_snapshot_fallback_recomputes_time_and_redacts_failures(self):
        url = "http://camera.invalid/picture?token=private-token"
        rtsp_url = "rtsp://video-user:video-pass@stream.invalid/visible"
        self.move_cost = 1

        def failed_snapshot(source, **kwargs):
            self.now += 1.25
            raise TimeoutError(f"{source} {kwargs}")

        def failed_rtsp(source, **kwargs):
            self.now += 0.5
            raise RuntimeError(source)

        for rtsp, expected, ros_timeouts in (
            ("ok", "http_snapshot_fallback_rtsp", []),
            ("missing", "http_snapshot_fallback_ros_service", [1.25]),
            ("failed", "http_snapshot_fallback_ros_service", [0.75]),
        ):
            with self.subTest(rtsp=rtsp):
                self.grab_timeouts.clear()
                self.write_config(image_source="auto", max_hook_budget_sec=3.5, snapshot_url=url,
                                  snapshot_username="photo-user", snapshot_password="photo-pass",
                                  rtsp_url="" if rtsp == "missing" else rtsp_url)
                snapshot = Mock(side_effect=failed_snapshot)
                grab_rtsp = Mock(side_effect=failed_rtsp if rtsp == "failed" else None, return_value=self.frame)
                with self.assertLogs(live._logger, "WARNING") as logs:
                    record = self.invoke(grab_http_snapshot=snapshot, grab_rtsp=grab_rtsp)
                snapshot.assert_called_once_with(url, username="photo-user", password="photo-pass", timeout_sec=2.5)
                if rtsp == "missing":
                    grab_rtsp.assert_not_called()
                else:
                    grab_rtsp.assert_called_once_with(rtsp_url, timeout_sec=1.25, drain_frames=4)
                self.assertEqual(self.grab_timeouts, ros_timeouts)
                self.assertEqual(record["image_source_used"], expected)
                self.assertIn("TimeoutError", logs.output[0])
                if rtsp == "failed":
                    self.assertIn("RuntimeError", logs.output[1])
                output = str(logs.output) + json.dumps(record)
                for secret in ("camera.invalid", "private-token", "photo-user", "photo-pass",
                               "stream.invalid", "video-user", "video-pass"):
                    self.assertNotIn(secret, output)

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
        self.write_config(image_source="rtsp", snapshot_url="http://example.invalid/picture")
        snapshot = Mock()
        with self.assertRaisesRegex(ValueError, "rtsp_url"):
            self.invoke(grab_http_snapshot=snapshot)
        self.assertEqual(self.moves, [])
        self.write_config(rtsp_url="rtsp://example.invalid/visible")
        with self.assertRaises(TimeoutError):
            self.invoke(grab_http_snapshot=snapshot, grab_rtsp=Mock(side_effect=TimeoutError))
        snapshot.assert_not_called()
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

    def test_stage_validation_accepts_same_zoom_tolerance_as_arrival(self):
        path = self.known() / "target_spec.json"
        spec = json.loads(path.read_text())
        for tolerance in (0.15, 0.2):
            with self.subTest(tolerance=tolerance):
                self.write_config(zoom_tolerance=tolerance)
                spec["stages"][0]["zoom"] = self.command["zoom"] + tolerance
                path.write_text(json.dumps(spec))
                self.assertEqual(self.invoke()["outcome"], "aligned")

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

    def test_template_refresh_atomically_updates_blurry_autolearned_multistage_template(self):
        blurry = cv2.GaussianBlur(self.frame, (21, 21), 6.0)
        directory = self.known((2.0, 5.5), note="auto-learned nav_dist=0.020m yaw_err=+0.10deg", frame=blurry)
        orig_spec = json.loads((directory / "target_spec.json").read_text(encoding="utf-8"))
        orig_stage0_bytes = (directory / orig_spec["stages"][0]["image_file"]).read_bytes()

        self.matches(20, 15)
        record = self.invoke()
        self.assertEqual(record["outcome"], "aligned")
        self.assertTrue(record["template_refreshed"])
        ref_sharp, cur_sharp = record["template_refresh_sharpness"]
        self.assertGreaterEqual(cur_sharp, max(500.0, ref_sharp * 2.0))

        new_spec = json.loads((directory / "target_spec.json").read_text(encoding="utf-8"))
        self.assertEqual(new_spec["refreshed_at"], record["timestamp"])
        self.assertEqual(new_spec["refreshed_sharpness"], [ref_sharp, cur_sharp])
        self.assertEqual(new_spec["ref_slam_pose"], orig_spec["ref_slam_pose"])
        self.assertEqual(new_spec["ref_ptz"], orig_spec["ref_ptz"])
        self.assertEqual(len(new_spec["stages"]), 2)
        s0, s1 = new_spec["stages"]
        self.assertEqual((s0["zoom"], s0["zoom_cmd"]), (2.0, 2.0))
        self.assertEqual((s1["zoom"], s1["zoom_cmd"]), (5.5, 5.5))
        self.assertTrue(s0["image_file"].startswith("refs-") and "/" in s0["image_file"])
        self.assertTrue(s1["image_file"].startswith("refs-") and "/" in s1["image_file"])
        self.assertEqual((directory / s0["image_file"]).read_bytes(), orig_stage0_bytes)
        self.assertEqual((s1["image_width"], s1["image_height"]), (320, 180))
        self.assertEqual(s1["ref_point_px"], [160.0, 90.0])
        refreshed_img = cv2.imread(str(directory / s1["image_file"]))
        self.assertIsNotNone(refreshed_img)
        new_sharp, _ = live.compute_roi_sharpness(refreshed_img)
        self.assertGreaterEqual(new_sharp, 500.0)

        # Subsequent run loads the new generation cleanly and does not re-refresh.
        self.matches(10, 10)
        next_record = self.invoke()
        self.assertEqual(next_record["outcome"], "aligned")
        self.assertNotIn("template_refreshed", next_record)

    def test_template_refresh_never_overwrites_manual_template(self):
        blurry = cv2.GaussianBlur(self.frame, (21, 21), 6.0)
        for note in ("", "manual teaching", "operator-verified"):
            with self.subTest(note=note):
                directory = self.known((5.5,), note=note, frame=blurry)
                self.matches(10)
                record = self.invoke()
                self.assertEqual(record["outcome"], "aligned")
                self.assertNotIn("template_refreshed", record)
                spec = json.loads((directory / "target_spec.json").read_text(encoding="utf-8"))
                self.assertNotIn("refreshed_at", spec)
                self.assertEqual(spec["stages"][0]["image_file"], "ref0.jpg")

    def test_template_refresh_respects_error_sharpness_focus_and_config_gates(self):
        blurry = cv2.GaussianBlur(self.frame, (21, 21), 6.0)
        note = "auto-learned nav_dist=0.010m yaw_err=+0.00deg"

        with self.subTest("err_px_above_threshold"):
            directory = self.known((5.5,), note=note, frame=blurry)
            self.matches(30)  # Aligned (<= 35) but > template_refresh_max_err_px (25).
            record = self.invoke()
            self.assertEqual(record["outcome"], "aligned")
            self.assertNotIn("template_refreshed", record)
            self.assertEqual(json.loads((directory / "target_spec.json").read_text())["stages"][0]["image_file"], "ref0.jpg")

        with self.subTest("insufficient_sharpness_gain"):
            directory = self.known((5.5,), note=note, frame=self.frame)
            self.matches(10)
            record = self.invoke()
            self.assertEqual(record["outcome"], "aligned")
            self.assertNotIn("template_refreshed", record)

        with self.subTest("below_min_sharpness"):
            flat = np.full((180, 320, 3), 120, dtype=np.uint8)
            dim_noise = np.clip(flat.astype(np.int16) + np.random.default_rng(7).integers(-2, 3, flat.shape), 0, 255).astype(np.uint8)
            directory = self.known((5.5,), note=note, frame=flat)
            orig_frame = self.frame
            self.frame = dim_noise
            try:
                self.matches(10)
                record = self.invoke()
            finally:
                self.frame = orig_frame
            self.assertEqual(record["outcome"], "aligned")
            self.assertNotIn("template_refreshed", record)

        with self.subTest("config_disabled"):
            directory = self.known((5.5,), note=note, frame=blurry)
            self.write_config(template_refresh_on_sharp_align=False)
            self.matches(10)
            record = self.invoke()
            self.assertNotIn("template_refreshed", record)
            self.write_config(template_refresh_on_sharp_align=True)

        with self.subTest("disk_guard_save_false"):
            directory = self.known((5.5,), note=note, frame=blurry)
            self.matches(10)
            with patch.object(live, "_has_disk_budget", return_value=False):
                record = self.invoke()
            self.assertEqual(record["outcome"], "aligned")
            self.assertNotIn("template_refreshed", record)
            self.assertEqual(json.loads((directory / "target_spec.json").read_text())["stages"][0]["image_file"], "ref0.jpg")

        with self.subTest("grab_error_fallback"):
            self.pos["zoom"] = 1.0
            directory = self.known((5.5,), note=note, frame=blurry)
            self.use_precise_move(image_source="auto", snapshot_url="http://camera.invalid/picture")
            snapshot = Mock(side_effect=TimeoutError)
            self.matches(10)
            with self.assertLogs(live._logger, "WARNING"):
                record = self.invoke(move_ptz=None, grab_http_snapshot=snapshot)
            self.assertEqual(record["focus_reason"], "grab_error_fallback")
            self.assertEqual(record["outcome"], "aligned")
            self.assertNotIn("template_refreshed", record)
            self.assertEqual(json.loads((directory / "target_spec.json").read_text())["stages"][0]["image_file"], "ref0.jpg")

    def test_template_refresh_oserror_is_non_fatal(self):
        blurry = cv2.GaussianBlur(self.frame, (21, 21), 6.0)
        directory = self.known((5.5,), note="auto-learned nav_dist=0.010m yaw_err=+0.00deg", frame=blurry)
        real_write = live.write_image

        def fail_refresh_write(path, image, params=None):
            if "refs-" in str(path):
                raise OSError("simulated disk error")
            return real_write(path, image, params)

        self.matches(10)
        with patch.object(live, "write_image", side_effect=fail_refresh_write), \
                self.assertLogs(live._logger, "WARNING") as logs:
            record = self.invoke()
        self.assertEqual(record["outcome"], "aligned")
        self.assertNotIn("template_refreshed", record)
        self.assertTrue(any("Template auto-refresh failed" in msg for msg in logs.output))
        spec = json.loads((directory / "target_spec.json").read_text(encoding="utf-8"))
        self.assertEqual(spec["stages"][0]["image_file"], "ref0.jpg")
        self.assertIsNotNone(cv2.imread(str(directory / "ref0.jpg")))


class TestLiveHardwareBoundaries(unittest.TestCase):
    def snapshot_server(self, body, *, challenge=None, status=200, stall=False):
        requests = []
        release = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                auth = self.headers.get("Authorization")
                requests.append((self.path, self.headers["Host"], auth))
                if challenge and not auth:
                    self.send_response(401)
                    self.send_header("WWW-Authenticate", challenge)
                    self.end_headers()
                    return
                self.send_response(status)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if stall:
                    release.wait(2)
                    return
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = False
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.addCleanup(release.set)
        return f"127.0.0.1:{server.server_port}", requests

    def test_http_snapshot_decodes_jpeg_without_proxy_or_rtsp(self):
        image = np.random.default_rng(5).integers(0, 256, (240, 320, 3), dtype=np.uint8)
        _, jpeg = cv2.imencode(".jpg", image)
        host, requests = self.snapshot_server(jpeg.tobytes())
        path = "/ISAPI/Streaming/channels/101/picture?size=full"
        with patch("urllib.request.getproxies", side_effect=AssertionError("system proxies queried")), \
                patch.object(cv2, "VideoCapture") as capture:
            frame = live._grab_http_snapshot(f"http://{host}{path}#ignored")
        np.testing.assert_array_equal(frame, cv2.imdecode(jpeg, cv2.IMREAD_COLOR))
        self.assertEqual(requests, [(path, host, None)])
        capture.assert_not_called()

    def test_http_snapshot_basic_challenge_strips_userinfo_and_resolves_each_credential(self):
        _, jpeg = cv2.imencode(".jpg", np.zeros((12, 20, 3), np.uint8))
        host, requests = self.snapshot_server(jpeg.tobytes(), challenge='Basic realm="snapshot"')
        path = "/channels/101/picture?size=full"
        expected = "Basic " + base64.b64encode(b"viewer@unit:pa:ss%word").decode("ascii")
        for userinfo, username, password in (
            ("", "viewer@unit", "pa:ss%word"),
            ("viewer%40unit:pa%3Ass%25word@", "", ""),
            ("ignored:pa%3Ass%25word@", "viewer@unit", ""),
            ("viewer%40unit:ignored@", "", "pa:ss%word"),
        ):
            with self.subTest(userinfo=userinfo):
                requests.clear()
                live._grab_http_snapshot(f"http://{userinfo}{host}{path}", username=username, password=password)
                self.assertEqual(requests, [(path, host, None), (path, host, expected)])

    def test_http_snapshot_digest_challenge(self):
        _, jpeg = cv2.imencode(".jpg", np.zeros((12, 20, 3), np.uint8))
        challenge = 'Digest realm="snapshot", nonce="test-nonce", qop="auth"'
        host, requests = self.snapshot_server(jpeg.tobytes(), challenge=challenge)
        live._grab_http_snapshot(f"http://{host}/channels/101/picture", username="viewer", password="test-pass")
        self.assertEqual(len(requests), 2)
        self.assertIsNone(requests[0][2])
        auth = requests[1][2]
        self.assertTrue(auth.startswith("Digest "))
        self.assertIn('username="viewer"', auth)
        self.assertIn('uri="/channels/101/picture"', auth)
        self.assertIn('response="', auth)
        self.assertNotIn("test-pass", auth)

    def test_http_snapshot_redacts_http_decode_and_read_timeout_errors(self):
        for name, body, options, expected in (
            ("HTTP error", b"private-token", {"status": 500}, RuntimeError),
            ("invalid JPEG", b"not a JPEG", {}, RuntimeError),
            ("empty JPEG", b"", {}, RuntimeError),
            ("read timeout", b"pending", {"stall": True}, TimeoutError),
        ):
            with self.subTest(name=name):
                host, requests = self.snapshot_server(body, **options)
                url = f"http://private-user:private-pass@{host}/private-path?token=private-token"
                with self.assertRaises(expected) as caught:
                    live._grab_http_snapshot(url, timeout_sec=0.3 if options.get("stall") else 3)
                self.assertEqual(len(requests), 1)
                for secret in ("http://", "127.0.0.1", "private-user", "private-pass", "private-path", "private-token"):
                    self.assertNotIn(secret, str(caught.exception))
                if caught.exception.__context__ is not None:
                    self.assertTrue(caught.exception.__suppress_context__)

    def test_http_snapshot_total_deadline_and_timeout_floor(self):
        with patch("urllib.request.build_opener") as opener, patch.object(live, "time") as clock:
            # Both open and read take less than 0.1 s individually.
            clock.monotonic.side_effect = [0.0, 0.06, 0.12]
            response = opener.return_value.open.return_value.__enter__.return_value
            response.read1.return_value = b"delayed"
            url = "http://camera.invalid/picture"
            with self.assertRaises(TimeoutError):
                live._grab_http_snapshot(url, timeout_sec=0)
            opener.return_value.open.assert_called_once_with(url, timeout=0.1)
            response.read1.assert_called_once()

    def test_http_snapshot_redacts_url_errors_and_wrapped_timeout(self):
        url = "http://private-user:private-pass@camera.invalid/private-path"
        for reason, expected in ((OSError(url), RuntimeError), (TimeoutError(url), TimeoutError)):
            with self.subTest(error=expected), patch("urllib.request.build_opener") as opener:
                opener.return_value.open.side_effect = URLError(reason)
                with self.assertRaises(expected) as caught:
                    live._grab_http_snapshot(url)
                self.assertNotIn("private", str(caught.exception))
                self.assertNotIn("camera.invalid", str(caught.exception))
                self.assertTrue(caught.exception.__suppress_context__)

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

    def test_precise_move_waits_for_ramping_zoom_before_focus(self):
        control = Mock()
        control.ptz_control.return_value = True  # Angles arrived, zoom still moving.
        control.get_current_position.side_effect = [
            dict(pan=1, tilt=2, zoom=z) for z in (1, 1.5, 3, 5.3, 6, 6, 6)
        ]
        frame = np.random.default_rng(5).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        reads_at_grab = []

        def grab(timeout_sec):
            reads_at_grab.append(control.get_current_position.call_count)
            return frame

        cfg = ZoomSettleConfig(zoom_poll_interval_sec=0.001, focus_poll_interval_sec=0.001,
                               focus_min_wait_sec=0, focus_no_sweep_exit_sec=0)
        metrics = {}
        pos = live._move_ptz_precise(control, 1, 2, 6, zoom_settle_cfg=cfg, wait_focus=True,
                                     grab_frame=grab, settle_result_out=metrics)
        self.assertEqual(pos["zoom"], 6)
        control.ptz_control.assert_called_once()
        self.assertEqual(control.get_current_position.call_count, 7)
        self.assertEqual(reads_at_grab, [6, 6, 6])
        self.assertGreater(metrics["zoom_wait_sec"], 0)
        self.assertEqual(metrics["focus_reason"], "stable_no_sweep")
        self.assertEqual(metrics["focus_frames_checked"], 3)
        self.assertIs(metrics["settled_frame"], frame)

    def test_precise_move_after_missing_pre_read_rejects_post_settle_zoom_drift(self):
        control = Mock()
        control.ptz_control.return_value = True
        arrived = dict(pan=1, tilt=2, zoom=6)
        control.get_current_position.side_effect = [OSError(), arrived, arrived, dict(arrived, zoom=4)]
        cfg = ZoomSettleConfig(zoom_poll_interval_sec=0.001, focus_settle_mode="off")
        with self.assertRaisesRegex(RuntimeError, "zoom"):
            live._move_ptz_precise(control, 1, 2, 6, zoom_settle_cfg=cfg, wait_focus=True)
        control.ptz_control.assert_called_once()
        self.assertEqual(control.get_current_position.call_count, 4)

    def test_precise_move_reissues_stalled_zoom_once_with_remaining_budget(self):
        control = Mock()
        control.ptz_control.return_value = True
        control.get_current_position.side_effect = lambda: {
            "pan": 1, "tilt": 2, "zoom": 6 if control.ptz_control.call_count == 2 else 1,
        }
        cfg = ZoomSettleConfig(zoom_poll_interval_sec=0.001, zoom_stall_retry_sec=0.001)
        pos = live._move_ptz_precise(control, 1, 2, 6, timeout=2, settle_sec=0, zoom_settle_cfg=cfg)
        self.assertEqual(pos["zoom"], 6)
        first, retry = control.ptz_control.call_args_list
        self.assertEqual(retry.kwargs["zoom"], 6)
        self.assertTrue(0 < retry.kwargs["timeout"] < first.kwargs["timeout"] <= 2)

    def test_precise_move_unchanged_zoom_skips_polls_and_focus_at_threshold(self):
        control, grab, metrics = Mock(), Mock(), {}
        control.ptz_control.return_value = True
        control.get_current_position.return_value = dict(pan=1, tilt=2, zoom=1)
        cfg = ZoomSettleConfig(no_zoom_settle_sec=0)
        with patch.object(live.time, "sleep") as sleep:
            live._move_ptz_precise(control, 1, 2, 1.12, zoom_settle_cfg=cfg, wait_focus=True,
                                   grab_frame=grab, settle_result_out=metrics)
        sleep.assert_not_called()
        grab.assert_not_called()
        self.assertEqual(control.get_current_position.call_count, 2)  # Pre-read and final verification.
        self.assertEqual(metrics["focus_reason"], "skipped_no_zoom_change")
        self.assertEqual(metrics["zoom_wait_sec"], 0)
        self.assertEqual(metrics["focus_wait_sec"], 0)
        self.assertEqual(metrics["focus_frames_checked"], 0)
        self.assertIsNone(metrics["settled_frame"])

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
