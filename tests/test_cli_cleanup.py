"""Exercise CLI motion recovery and adapter cleanup without ROS or hardware."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from ptz_visual_servo.adapters import AdapterBundle
from ptz_visual_servo.adapters.ros_generic import StaticPoseProvider
from ptz_visual_servo.interfaces import ImageProvider, PoseProvider, PtzActuator, PtzState
from scripts import aim_and_capture, auto_aim_by_angle, run_comparison_exp, teach_target


class TestCliCleanup(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.config = self.path / "config.json"
        self.config.write_text("{}", encoding="utf-8")
        self.bundle = AdapterBundle(Mock(spec=PoseProvider), Mock(spec=ImageProvider), Mock(spec=PtzActuator))
        self.bundle.pose.assert_idle.return_value = StaticPoseProvider().get_snapshot()
        self.orig = PtzState(10, 5, 1)
        self.bundle.ptz.get_position.return_value = self.orig

    def run_cli(self, module):
        commands = {
            teach_target: ["--name", "gauge", "--out-dir", str(self.path)],
            aim_and_capture: ["--spec-dir", str(self.path), "--out-dir", str(self.path), "--restore"],
            auto_aim_by_angle: ["--pan", "32", "--tilt", "0", "--out-dir", str(self.path),
                                "--registry", str(self.path / "points.json"), "--restore"],
            run_comparison_exp: ["--out-root", str(self.path)],
        }
        argv = [module.__name__, "--config", str(self.config), *commands[module]]
        with patch.object(sys, "argv", argv), patch.object(module, "build_adapters", return_value=self.bundle):
            module.main()

    def assert_adapters_closed(self):
        for adapter in (self.bundle.image, self.bundle.ptz, self.bundle.pose):
            adapter.close.assert_called_once_with()
            adapter.close.reset_mock()

    def test_gate_rejection_closes_every_cli_without_commanding_ptz(self):
        self.bundle.pose.assert_idle.side_effect = RuntimeError("moving")
        for module in (teach_target, aim_and_capture, auto_aim_by_angle, run_comparison_exp):
            with self.subTest(module=module.__name__), self.assertRaisesRegex(RuntimeError, "moving"):
                self.run_cli(module)
            self.bundle.ptz.move_to_position.assert_not_called()
            self.bundle.ptz.get_position.assert_not_called()
            self.assert_adapters_closed()

    def test_initial_feedback_failure_closes_every_cli(self):
        self.bundle.ptz.get_position.side_effect = TimeoutError("no initial feedback")
        for module in (teach_target, aim_and_capture, auto_aim_by_angle, run_comparison_exp):
            with self.subTest(module=module.__name__), self.assertRaisesRegex(TimeoutError, "no initial feedback"):
                self.run_cli(module)
            self.bundle.ptz.move_to_position.assert_not_called()
            self.assert_adapters_closed()

    def test_missing_capture_template_does_not_issue_a_restore_move(self):
        with self.assertRaises(FileNotFoundError):
            self.run_cli(aim_and_capture)
        self.bundle.ptz.move_to_position.assert_not_called()
        self.assert_adapters_closed()

    def test_feedback_loss_during_capture_still_attempts_requested_restore(self):
        self.bundle.ptz.get_position.side_effect = [self.orig, TimeoutError("feedback lost")]
        self.bundle.image.grab_bgr_image.side_effect = RuntimeError("camera offline")
        with self.assertRaisesRegex(RuntimeError, "camera offline"):
            self.run_cli(auto_aim_by_angle)
        self.assertEqual(self.bundle.ptz.move_to_position.call_count, 2)
        self.bundle.ptz.move_to_position.assert_called_with(10, 5, zoom=1, tolerance_deg=0.2)
        self.assert_adapters_closed()

    def test_restoration_failure_after_capture_still_closes_adapters(self):
        self.bundle.ptz.get_position.side_effect = [self.orig, PtzState(32, 0, 1)]
        self.bundle.ptz.move_to_position.side_effect = [PtzState(32, 0, 1), TimeoutError("restore failed")]
        self.bundle.image.grab_bgr_image.side_effect = RuntimeError("camera offline")
        with self.assertRaisesRegex(TimeoutError, "restore failed") as failure:
            self.run_cli(auto_aim_by_angle)
        self.assertEqual(str(failure.exception.__context__), "camera offline")
        self.bundle.ptz.move_to_position.assert_called_with(10, 5, zoom=1, tolerance_deg=0.2)
        self.assert_adapters_closed()
