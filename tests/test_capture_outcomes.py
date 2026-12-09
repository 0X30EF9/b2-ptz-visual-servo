"""Request-level regression tests using the ROS handler with in-memory adapters."""

import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ptz_visual_servo.adapters.ros_generic import StaticPoseProvider
from ptz_visual_servo.interfaces import PtzState
from ptz_visual_servo.ros_node import GenericPtzVisualServoNode
from ptz_visual_servo.servo import SlamVisualServoController
from ptz_visual_servo.vision import MatchResult


class TestCaptureOutcomes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.pose = StaticPoseProvider()
        self.ptz = Mock()
        self.ptz.get_position.return_value = PtzState(0, 0, 1)
        self.ptz.move_to_position.return_value = self.ptz.get_position.return_value
        image = Mock()
        image.grab_bgr_image.return_value = np.zeros((180, 320, 3), dtype=np.uint8)
        self.ctrl = SlamVisualServoController(self.ptz, image, {
            "servo": {"max_iters_per_stage": 1, "converge_px_high_zoom": 10.0},
        })
        self.ctrl.teach_target(self.directory, "gauge", self.pose.get_snapshot().pose, 0, 0, frame_id="map")
        self.node = object.__new__(GenericPtzVisualServoNode)
        self.node.bundle = SimpleNamespace(pose=self.pose, image=image, ptz=self.ptz)
        self.node.controller = self.ctrl
        self.node.registry = None
        self.node.extrinsics = self.ctrl.extrinsics
        self.node.save_dir = None
        self.node._busy_lock = threading.Lock()
        self.node._node = Mock()
        self.node._publish_result = Mock()
        self.node._publish_debug_image = Mock()

    def request(self, **request):
        self.node._handle_request(request)
        result = self.node._publish_result.call_args.args[0]
        json.dumps(result, allow_nan=False)
        return result

    def test_unlocalized_capture_keeps_diagnostic_image_and_null_error(self):
        result = self.request(spec_dir=str(self.directory))
        self.assertFalse(result["ok"])
        self.assertTrue(result["captured"])
        self.assertFalse(result["localized"])
        self.assertIsNone(result["within_tolerance"])
        self.assertEqual(result["status"], "target_not_found")
        self.assertIsNone(result["meta"]["final_match"]["err_px"])
        self.assertTrue(result["meta"]["final_match"]["reason"])
        self.node._publish_debug_image.assert_called_once()

    def test_localized_outside_tolerance_is_not_an_aligned_capture(self):
        self.ctrl.localizer.locate_target = Mock(return_value=MatchResult(
            ok=True, method="synthetic", err_u=10.02, err_px=10.02, target_u=170.02, target_v=90,
        ))
        result = self.request(spec_dir=str(self.directory))
        self.assertTrue(result["localized"])
        self.assertFalse(result["within_tolerance"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "out_of_tolerance")
        self.assertEqual(result["tolerance_px"], 10.0)

    def test_encoding_failure_after_capture_reports_save_failure(self):
        self.node.save_dir = self.directory / "captures"
        with patch("ptz_visual_servo.storage.cv2.imwrite", return_value=False):
            result = self.request(pan=0, tilt=0)
        self.assertTrue(result["captured"])
        self.assertFalse(result["saved"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "save_failed")
        self.assertNotIn("saved_image", result)
        self.assertIn("Cannot write image", result["error"])
        saved = self.request(pan=0, tilt=0)
        self.assertTrue(saved["saved"])
        self.assertTrue(Path(saved["saved_image"]).is_file())

    def test_aligned_capture_and_capture_only_requests(self):
        self.ctrl.localizer.locate_target = Mock(return_value=MatchResult(ok=True, method="synthetic"))
        aligned = self.request(spec_dir=str(self.directory))
        self.assertTrue(aligned["ok"])
        self.assertTrue(aligned["within_tolerance"])
        self.assertEqual(aligned["status"], "aligned")
        self.ctrl.localizer.locate_target.return_value = MatchResult(ok=False, method="failed")
        capture_only = self.request(spec_dir=str(self.directory), visual_servo=False)
        self.assertTrue(capture_only["ok"])
        self.assertFalse(capture_only["localized"])
        self.assertEqual(capture_only["status"], "captured")
        without_template = self.request(pan=0, tilt=0)
        self.assertTrue(without_template["ok"])
        self.assertIsNone(without_template["localized"])
        self.assertIsNone(without_template["within_tolerance"])

    def test_known_frame_mismatch_fails_before_motion_and_legacy_spec_loads(self):
        spec_path = self.directory / "target_spec.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        spec["frame_id"] = "odom"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        self.ptz.move_to_position.reset_mock()
        result = self.request(spec_dir=str(self.directory))
        self.assertFalse(result["ok"])
        self.assertIn("odom", result["error"])
        self.ptz.move_to_position.assert_not_called()
        del spec["frame_id"]
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        self.assertTrue(self.request(spec_dir=str(self.directory), visual_servo=False)["ok"])
        before_tf = replace(self.pose.get_snapshot(), meta={"source_frame": "odom"})
        self.node.bundle.pose = Mock(spec=StaticPoseProvider)
        self.node.bundle.pose.assert_idle.return_value = before_tf
        self.ptz.move_to_position.reset_mock()
        result = self.request(spec_dir=str(self.directory))
        self.assertIn("Legacy reference", result["error"])
        self.ptz.move_to_position.assert_not_called()

    def test_wrong_recorded_zoom_rejected_before_replay(self):
        spec_path = self.directory / "target_spec.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        spec["stages"][0]["zoom"] = 4.0
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        self.ptz.move_to_position.reset_mock()
        with self.assertRaisesRegex(ValueError, "Re-teach"):
            self.ctrl.aim_and_capture(self.directory, self.pose.get_snapshot().pose)
        self.ptz.move_to_position.assert_not_called()
