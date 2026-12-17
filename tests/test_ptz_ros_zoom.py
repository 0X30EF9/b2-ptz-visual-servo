"""Standalone Hikmicro client tests without a ROS graph or real delays."""

import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ptz_visual_servo.zoom_settle import ZoomSettleConfig


class TestPtzRosZoom(unittest.TestCase):
    def setUp(self):
        service = SimpleNamespace(Request=SimpleNamespace)
        with patch.dict("sys.modules", {
            "rclpy": Mock(),
            "rclpy.signals": SimpleNamespace(SignalHandlerOptions=Mock()),
            "hikmicro_interfaces.srv": SimpleNamespace(
                GetImages=service, GetPtzPosition=service, MoveToPtzPosition=service, PointToImage=service,
            ),
        }):
            api = importlib.import_module("ptz_visual_servo.ptz_ros_client")
            self.client = api.PtzRosClient({"move_timeout_sec": 3.0, "settle_after_zoom_sec": 1.6})
        self.client._call = Mock(return_value=SimpleNamespace(success=True))
        self.state = api.PtzState
        self.ros = api.rclpy
        self.now = 0.0
        timer = patch.object(api, "time", SimpleNamespace(perf_counter=lambda: self.now, sleep=self.advance))
        timer.start()
        self.addCleanup(timer.stop)

    def advance(self, seconds):
        self.now += seconds

    def feedback(self, *zooms):
        self.client.get_position = Mock(side_effect=[self.state(90, 0, z) for z in zooms])

    def test_adaptive_starts_after_two_consecutive_confirmations(self):
        self.feedback(1, 1.2, 3, 2.5, 3, 3, 3)
        frame = np.tile(np.arange(64, dtype=np.uint8)[None, :, None], (64, 1, 3))
        grabs = []

        def grab(timeout_sec):
            grabs.append((self.now, timeout_sec))
            return frame

        state = self.client.move_to_position(90, 0, 3, focus_grab_frame=grab)
        self.assertEqual(state, self.state(90, 0, 3))
        self.assertGreaterEqual(len(grabs), 3)
        self.assertAlmostEqual(grabs[0][0], 4 * 0.12)
        self.assertAlmostEqual(grabs[0][1], 3.0 - 4 * 0.12)
        cfg = ZoomSettleConfig()
        earliest_exit = grabs[0][0] + cfg.focus_no_sweep_exit_sec
        self.assertGreaterEqual(self.now, earliest_exit)
        self.assertLessEqual(self.now, earliest_exit + cfg.focus_poll_interval_sec)

    def test_legacy_delay_and_explicit_settle_override(self):
        self.feedback(1, 3, 3, 3)
        self.client.move_to_position(90, 0, 3)
        self.assertAlmostEqual(self.now, 0.12 + 1.6)
        self.feedback(3, 6, 6, 6)
        grab = Mock()
        self.client.move_to_position(90, 0, 6, settle_sec=0.4, focus_grab_frame=grab)
        grab.assert_not_called()
        self.assertAlmostEqual(self.now, 0.12 + 1.6 + 0.12 + 0.4)

    def test_threshold_skips_zoom_polling_and_focus(self):
        self.feedback(1, 1.12, 1.12)
        grab = Mock()
        cfg = ZoomSettleConfig()
        self.client.move_to_position(90, 0, 1.12, focus_grab_frame=grab, zoom_settle_cfg=cfg)
        grab.assert_not_called()
        self.assertAlmostEqual(self.now, cfg.no_zoom_settle_sec)

    def test_fallback_respects_deadline_and_rechecks_position(self):
        self.feedback(1, 3, 3, 2.5)
        self.client.move_timeout = 0.5
        self.client.grab_visible_image = Mock()
        with self.assertRaisesRegex(RuntimeError, "outside requested tolerance"):
            self.client.move_to_position(90, 0, 3, zoom_settle_cfg=ZoomSettleConfig())
        self.client.grab_visible_image.assert_not_called()
        self.assertAlmostEqual(self.now, self.client.move_timeout)

    def test_legacy_and_explicit_delays_are_deadline_bounded(self):
        self.client.move_timeout = 0.5
        for delay in (None, 5.0):
            with self.subTest(delay=delay):
                self.feedback(1, 3, 3, 3)
                started = self.now
                self.client.move_to_position(90, 0, 3, settle_sec=delay)
                self.assertAlmostEqual(self.now - started, self.client.move_timeout)

    def test_service_discovery_and_reply_share_poll_budget(self):
        del self.client._call
        service = self.client._cli_get
        service.wait_for_service.side_effect = lambda timeout_sec: self.advance(0.2) or True
        service.call_async.return_value.result.return_value = SimpleNamespace(success=True, pan=0, tilt=0, zoom=3)
        self.client.get_position(timeout_sec=0.5)
        self.assertAlmostEqual(self.ros.spin_until_future_complete.call_args.kwargs["timeout_sec"], 0.3)

    def test_stall_and_timeout_share_one_retry(self):
        self.client.get_position = Mock(return_value=self.state(90, 0, 1))
        for retry in (True, False):
            with self.subTest(retry=retry):
                self.client._call.reset_mock()
                started = self.now
                with self.assertRaises(TimeoutError):
                    self.client.move_to_position(90, 0, 3, retry_once=retry)
                self.assertEqual(self.client._call.call_count, 2 if retry else 1)
                self.assertAlmostEqual(self.now - started, self.client.move_timeout)
                self.assertLessEqual(self.client.get_position.call_args.kwargs["timeout_sec"], 0.12 + 1e-9)
                if retry:
                    self.assertAlmostEqual(self.client._call.call_args.kwargs["timeout"], 3.0 - 13 * 0.12)
