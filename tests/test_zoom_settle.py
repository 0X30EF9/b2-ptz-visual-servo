"""Deterministic Hikmicro zoom feedback and optical focus regressions."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from ptz_visual_servo.zoom_settle import (
    ZoomSettleConfig,
    compute_roi_sharpness,
    wait_for_focus_settle,
    wait_for_zoom_arrival,
    zoom_has_changed,
)


class Clock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        if seconds < 0:
            raise AssertionError("negative wait")
        self.now += seconds


class TestZoomArrival(unittest.TestCase):
    def test_config_flat_nested_and_invalid_mode(self):
        cfg = ZoomSettleConfig.from_dict({
            "zoom_tolerance": 0.2, "zoom_settle": {"focus_settle_mode": "off"},
            "image_source": "ros_service",
        })
        self.assertEqual(cfg, ZoomSettleConfig(zoom_tolerance=0.2, focus_settle_mode="off"))
        self.assertEqual(cfg.focus_min_peak_ratio, 0.25)
        self.assertEqual(cfg.focus_poll_interval_sec, 0.02)
        self.assertEqual(cfg.focus_sharpness_rel_tol, 0.10)
        self.assertEqual(cfg.focus_frame_diff_max, 5.0)
        self.assertEqual(cfg.focus_max_grab_errors, 2)
        for key, value in (("focus_settle_mode", "unknown"), ("focus_max_wait_sec", float("inf")),
                           ("zoom_stable_polls", 0), ("focus_stable_frames", 0.5)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ZoomSettleConfig.from_dict({key: value})

    def test_focus_max_grab_errors_requires_a_positive_integer(self):
        for value in (0, -1, 1.5, "2", None, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "focus_max_grab_errors"):
                ZoomSettleConfig.from_dict({"focus_max_grab_errors": value})

    def test_zoom_change_threshold_is_inclusive_in_both_directions(self):
        cfg = ZoomSettleConfig()
        for delta in (0, 0.12, -0.12):
            self.assertFalse(zoom_has_changed(3.0, 3.0 + delta, cfg))
        self.assertTrue(zoom_has_changed(3.0, 3.121, cfg))

    def test_consecutive_feedback_requires_all_axes_and_wraps_pan(self):
        clock = Clock()
        target = dict(pan=359.9, tilt=-5.0, zoom=6.0)
        readings = [target, dict(target, zoom=5.8), target, dict(target, pan=1),
                    target, dict(target, tilt=-4), target, SimpleNamespace(**target)]
        get = Mock(side_effect=readings)
        pos, elapsed = wait_for_zoom_arrival(
            get, 6.0, target_pan=0.1, target_tilt=-5, clock=clock, sleep=clock.sleep,
        )
        self.assertEqual(pos, target)
        self.assertEqual(get.call_count, len(readings))
        self.assertAlmostEqual(elapsed, (len(readings) - 1) * 0.12)

    def test_stall_retries_once_then_times_out_at_deadline(self):
        clock = Clock(20.0)
        retry_times = []
        with self.assertRaisesRegex(TimeoutError, "PTZ zoom feedback differs from requested zoom"):
            wait_for_zoom_arrival(
                lambda: dict(pan=0, tilt=0, zoom=1.0), 6, deadline=24.01,
                retry_cmd=lambda: retry_times.append(clock()), clock=clock, sleep=clock.sleep,
            )
        self.assertEqual(len(retry_times), 1)
        self.assertGreaterEqual(retry_times[0], 21.5)
        self.assertLessEqual(retry_times[0], 21.62)
        self.assertAlmostEqual(clock(), 24.01)

    def test_moving_lens_resets_stall_timer(self):
        clock = Clock()
        retry = Mock()
        pos, elapsed = wait_for_zoom_arrival(
            lambda: SimpleNamespace(pan=0, tilt=0, zoom=min(3.0, 1.0 + clock())), 3,
            retry_cmd=retry, clock=clock, sleep=clock.sleep,
        )
        self.assertGreater(elapsed, 1.5)
        self.assertEqual(pos["zoom"], 3.0)
        retry.assert_not_called()

    def test_no_retry_without_time_to_recover(self):
        clock = Clock()
        retry = Mock()
        with self.assertRaises(TimeoutError):
            wait_for_zoom_arrival(
                lambda: dict(pan=0, tilt=0, zoom=1), 6, timeout_sec=1.9,
                retry_cmd=retry, clock=clock, sleep=clock.sleep,
            )
        retry.assert_not_called()
        self.assertAlmostEqual(clock(), 1.9)


class TestFocusSettle(unittest.TestCase):
    def check_curve(self, arrival, segments, expected_time, expected_ten):
        # The measurements give time ranges per phase. Interpolate only timestamps.
        clock = Clock(arrival)
        times, energies, frames = [], [], []
        total = 25500
        for first, last, ten, diffs in segments:
            self.assertEqual(len(ten), len(diffs))
            times.extend(np.linspace(first, last, len(ten)))
            energies.extend(ten)
            for diff in diffs:
                # Spread each measured intensity drop over 100 uint8 pixels so
                # mean absolute differences reproduce the hundredths exactly.
                total -= round(diff * 100)
                gray = np.full((10, 10), total // 100, dtype=np.uint8)
                gray.flat[:total % 100] += 1
                frames.append(gray)

        grabs = []

        def grab(timeout_sec):
            i = len(grabs)
            grabs.append(timeout_sec)
            clock.now = float(times[i])
            return frames[i]

        result = wait_for_focus_settle(
            grab, clock=clock, sleep=clock.sleep,
            sharpness_fn=lambda frame: (energies[len(grabs) - 1], frame),
        )
        self.assertEqual(result.reason, "af_converged")
        self.assertAlmostEqual(result.elapsed_sec, expected_time - arrival)
        self.assertEqual(result.sharpness, expected_ten)
        self.assertEqual(result.frames_checked, len(grabs))
        self.assertIs(result.frame, frames[energies.index(expected_ten)])

    def test_hikmicro_1x_to_3x_waits_through_pre_af_pause(self):
        self.check_curve(1.30, [
            (1.30, 1.86, [1241, 1640, 1232, 1377], [26.8, 3.0, 1.45, 1.09]),
            (2.08, 2.82, [3601, 5461, 7489, 8985, 8140], [3.7, 2.95, 3.35, 4.32, 3.01]),
            (3.01, 3.58, [7786, 7816, 7815, 7924], [2.52, 1.97, 2.08, 1.92]),
        ], 3.01, 7786)

    def test_hikmicro_3x_to_6x_accepts_plateau_after_5845_spike(self):
        self.check_curve(0.94, [
            (1.14, 2.65, [1595, 1959, 2224, 1560, 292, 325, 559, 5845, 1815],
             [11.75, 1.73, 1.27, 2.64, 6.07, 1.05, 2.25, 9.03, 8.44]),
            (2.83, 3.55, [1973, 1992, 1990, 1987, 2017], [1.32, 1.16, 1.15, 1.17, 1.23]),
        ], 3.01, 1992)

    def test_hikmicro_6x_to_10x_waits_through_valley(self):
        self.check_curve(0.81, [
            (0.99, 2.88, [601, 419, 435, 464, 1892, 130, 138, 256, 395, 559, 1649],
             [1.52, 2.14, 1.97, 1.16, 5.91, 7.04, 2.28, 1.89, 1.93, 2.25, 3.36]),
            (3.08, 3.68, [1983, 1939, 1928, 1770], [1.75, 3.65, 2.02, 1.53]),
        ], 3.48, 1928)

    def test_flat_blurry_valley_cannot_pass_peak_gate(self):
        self.check_curve(0, [
            (0.1, 1.1, [5845, 300, 301, 302, 303, 304], [0, 8, 1, 1, 1, 1]),
            (1.3, 1.7, [1973, 1992, 1990], [5, 1, 1]),
        ], 1.7, 1990)

    def test_frame_motion_alone_marks_activity_and_interrupts_stability(self):
        self.check_curve(0, [
            (0.2, 1.4, [990, 991, 992, 993, 994, 995, 996], [0, 6, 6, 6, 6, 1, 1]),
        ], 1.4, 996)

    def test_no_sweep_waits_for_stable_textured_image(self):
        clock = Clock()
        frame = np.zeros((60, 80, 3), dtype=np.uint8)
        frame[:, 40:] = 255
        result = wait_for_focus_settle(lambda timeout: frame, clock=clock, sleep=clock.sleep)
        self.assertEqual(result.reason, "stable_no_sweep")
        self.assertAlmostEqual(result.elapsed_sec, 1.20)  # First 20 ms poll at or after 1.2 s.
        self.assertGreater(result.sharpness, 0)
        self.assertIs(result.frame, frame)

    def test_blank_wall_times_out_and_returns_last_frame(self):
        clock = Clock()
        frame = np.full((60, 80, 3), 125, dtype=np.uint8)
        result = wait_for_focus_settle(lambda timeout: frame, clock=clock, sleep=clock.sleep)
        self.assertEqual(result.reason, "timeout_cap")
        self.assertAlmostEqual(result.elapsed_sec, 2.8)
        self.assertEqual(result.sharpness, 0)
        self.assertIs(result.frame, frame)

    def test_transient_grab_error_restarts_stability_before_convergence(self):
        clock = Clock()
        frame = np.zeros((20, 20), dtype=np.uint8)
        settled = frame.copy()
        # One stable comparison before the timeout must not count toward the next two.
        grab = Mock(side_effect=[frame, frame, frame, TimeoutError(), frame, settled])
        energies = iter([100, 200, 200, 200, 200])
        result = wait_for_focus_settle(
            grab, cfg=ZoomSettleConfig(focus_min_wait_sec=0), clock=clock, sleep=clock.sleep,
            sharpness_fn=lambda img: (next(energies), img),
        )
        self.assertEqual(result.reason, "af_converged")
        self.assertIs(result.frame, settled)
        self.assertEqual(result.frames_checked, 5)
        self.assertAlmostEqual(result.elapsed_sec, 4 * 0.02 + 0.15)

    def test_successful_grab_resets_consecutive_error_count(self):
        clock = Clock()
        frame = np.zeros((20, 20), dtype=np.uint8)
        grab = Mock(side_effect=[TimeoutError(), frame, TimeoutError(), frame, frame])
        result = wait_for_focus_settle(
            grab, cfg=ZoomSettleConfig(focus_no_sweep_exit_sec=0), clock=clock, sleep=clock.sleep,
            sharpness_fn=lambda img: (2000.0, img),
        )
        self.assertEqual(result.reason, "stable_no_sweep")
        self.assertEqual(result.frames_checked, 3)
        self.assertAlmostEqual(result.elapsed_sec, 2 * 0.15 + 2 * 0.02)

    def test_transient_grab_error_retry_backoff_uses_at_least_150ms(self):
        frame = np.zeros((20, 20), dtype=np.uint8)
        for poll_interval, expected_backoff in ((0.02, 0.15), (0.25, 0.25)):
            with self.subTest(poll_interval=poll_interval):
                clock = Clock()
                sleeps = []

                def record_sleep(seconds):
                    sleeps.append(seconds)
                    clock.sleep(seconds)

                grab = Mock(side_effect=[TimeoutError(), frame, frame, frame])
                cfg = ZoomSettleConfig(
                    focus_poll_interval_sec=poll_interval,
                    focus_no_sweep_exit_sec=0,
                )
                result = wait_for_focus_settle(
                    grab, cfg=cfg, clock=clock, sleep=record_sleep,
                    sharpness_fn=lambda img: (2000.0, img),
                )
                self.assertEqual(result.reason, "stable_no_sweep")
                np.testing.assert_allclose(sleeps, [expected_backoff, poll_interval, poll_interval])

    def test_consecutive_grab_errors_fall_back_at_configured_limit(self):
        for limit in (1, 3):
            with self.subTest(limit=limit):
                clock = Clock()
                grab = Mock(side_effect=TimeoutError())
                cfg = ZoomSettleConfig(focus_max_grab_errors=limit)
                result = wait_for_focus_settle(grab, cfg=cfg, clock=clock, sleep=clock.sleep)
                self.assertEqual(grab.call_count, limit)
                self.assertEqual(result.reason, "grab_error_fallback")
                self.assertEqual(result.frames_checked, 0)
                self.assertAlmostEqual(
                    result.elapsed_sec,
                    (limit - 1) * max(cfg.focus_poll_interval_sec, 0.15) + 1.8,
                )

    def test_grab_error_fallback_respects_remaining_time(self):
        clock = Clock(7)
        grab = Mock(side_effect=TimeoutError("snapshot failed"))
        result = wait_for_focus_settle(grab, deadline=7.25, clock=clock, sleep=clock.sleep)
        np.testing.assert_allclose([call.args[0] for call in grab.call_args_list], [0.25, 0.10])
        self.assertEqual(result.reason, "grab_error_fallback")
        self.assertIsNone(result.frame)
        self.assertAlmostEqual(result.elapsed_sec, 0.25)

    def test_transient_grab_error_retry_sleep_stops_at_deadline(self):
        clock = Clock()
        grab = Mock(side_effect=TimeoutError())
        result = wait_for_focus_settle(grab, deadline=0.05, clock=clock, sleep=clock.sleep)
        grab.assert_called_once_with(0.05)
        self.assertEqual(result.reason, "timeout_cap")
        self.assertAlmostEqual(result.elapsed_sec, 0.05)

    def test_deadline_bounds_every_adaptive_grab_and_sleep(self):
        clock = Clock()
        frames = [np.full((20, 20, 3), i, dtype=np.uint8) for i in range(3)]
        grab = Mock(side_effect=frames)
        result = wait_for_focus_settle(grab, deadline=0.05, clock=clock, sleep=clock.sleep)
        self.assertEqual(result.reason, "timeout_cap")
        self.assertEqual(result.frames_checked, 3)
        self.assertIs(result.frame, frames[-1])
        self.assertAlmostEqual(clock(), 0.05)
        np.testing.assert_allclose([call.args[0] for call in grab.call_args_list], [0.05, 0.03, 0.01])

    def test_sample_completing_at_deadline_cannot_claim_focus_lock(self):
        clock = Clock()
        frame = np.zeros((20, 20), dtype=np.uint8)

        def grab(timeout_sec):
            if clock() >= 0.04:
                clock.sleep(timeout_sec)
            return frame

        result = wait_for_focus_settle(
            grab, deadline=0.35, cfg=ZoomSettleConfig(focus_no_sweep_exit_sec=0),
            sharpness_fn=lambda img: (2000.0, img), clock=clock, sleep=clock.sleep,
        )
        self.assertEqual(result.reason, "timeout_cap")
        self.assertEqual(result.frames_checked, 3)
        self.assertAlmostEqual(result.elapsed_sec, 0.35)
        self.assertIs(result.frame, frame)

    def test_fixed_unavailable_and_off_skip_frame_polling(self):
        for mode, grab, reason, elapsed in (
            ("off", Mock(), "off", 0), ("fixed", Mock(), "fixed_wait", 0.5),
            ("adaptive", None, "fixed_wait", 1.8),
        ):
            with self.subTest(mode=mode):
                clock = Clock()
                result = wait_for_focus_settle(
                    grab, deadline=0.5 if grab else None, cfg=ZoomSettleConfig(focus_settle_mode=mode),
                    clock=clock, sleep=clock.sleep,
                )
                self.assertEqual(result.reason, reason)
                self.assertAlmostEqual(clock(), elapsed)
                self.assertIsNone(result.frame)
                self.assertEqual(result.frames_checked, 0)
                if grab:
                    grab.assert_not_called()

    def test_tenengrad_separates_blur_and_excludes_osd(self):
        image = np.zeros((600, 1600, 3), dtype=np.uint8)
        image.reshape(600, 100, 16, 3)[:, :, :8] = 255
        sharp, gray = compute_roi_sharpness(image)
        blurred, _ = compute_roi_sharpness(cv2.GaussianBlur(image, (31, 31), 5))
        self.assertEqual(gray.shape, (240, 640))
        self.assertGreater(sharp, 10 * blurred)
        image[:100, :300] = 0
        image[-100:, -300:] = 255
        changed, changed_gray = compute_roi_sharpness(image)
        self.assertEqual(changed, sharp)
        np.testing.assert_array_equal(changed_gray, gray)
