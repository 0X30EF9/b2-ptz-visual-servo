"""Offline unit tests for CarmWristPtzActuator (zero hardware/SDK dependencies)."""

from __future__ import annotations

import math
import unittest

from ptz_visual_servo.adapters.carm_arm_ptz import CarmWristPtzActuator, DEFAULT_CARM_HOME_Q


class _FakeCarmArm:
    def __init__(self, q):
        self.q = list(q)
        self.moves = []

    def get_joint_pos(self):
        return list(self.q)

    def move_joint(self, q, is_sync=True):
        self.moves.append((list(q), bool(is_sync)))
        self.q = list(q)
        return 1


class TestCarmWristPtzActuator(unittest.TestCase):
    def test_pan_tilt_roundtrip_and_wrap_360(self) -> None:
        arm = _FakeCarmArm(DEFAULT_CARM_HOME_Q)
        act = CarmWristPtzActuator(
            {
                "home_q": list(DEFAULT_CARM_HOME_Q),
                "pan_sign": -1.0,
                "tilt_sign": -1.0,
                "max_pan_deg": 20.0,
                "max_tilt_deg": 15.0,
                "settle_after_move_sec": 0.0,
            },
            arm=arm,
        )
        st0 = act.get_position()
        self.assertAlmostEqual(st0.pan, 0.0, places=4)
        self.assertAlmostEqual(st0.tilt, 0.0, places=4)
        self.assertAlmostEqual(st0.zoom, 1.0, places=4)

        # Positive pan/tilt move J4/J5 in negative direction (matching verified Aurora 930 sign)
        st1 = act.move_to_position(10.0, 6.0, zoom=1.0)
        self.assertAlmostEqual(st1.pan, 10.0, places=3)
        self.assertAlmostEqual(st1.tilt, 6.0, places=3)
        self.assertAlmostEqual(arm.q[3], DEFAULT_CARM_HOME_Q[3] - math.radians(10.0), places=5)
        self.assertAlmostEqual(arm.q[4], DEFAULT_CARM_HOME_Q[4] - math.radians(6.0), places=5)

        # Negative pan wraps cleanly across 360 deg
        st2 = act.move_to_position(350.0, -7.0, zoom=1.0)
        self.assertAlmostEqual(st2.pan, 350.0, places=3)
        self.assertAlmostEqual(st2.tilt, -7.0, places=3)
        self.assertAlmostEqual(arm.q[3], DEFAULT_CARM_HOME_Q[3] + math.radians(10.0), places=5)
        self.assertAlmostEqual(arm.q[4], DEFAULT_CARM_HOME_Q[4] + math.radians(7.0), places=5)

    def test_safety_bounds_clamp_excessive_commands(self) -> None:
        arm = _FakeCarmArm(DEFAULT_CARM_HOME_Q)
        act = CarmWristPtzActuator(
            {
                "home_q": list(DEFAULT_CARM_HOME_Q),
                "max_pan_deg": 15.0,
                "max_tilt_deg": 12.0,
                "settle_after_move_sec": 0.0,
            },
            arm=arm,
        )
        st = act.move_to_position(45.0, -30.0)
        self.assertAlmostEqual(st.pan, 15.0, places=3)
        self.assertAlmostEqual(st.tilt, -12.0, places=3)

    def test_rosbridge_image_provider_fails_fast_on_disconnect(self) -> None:
        import threading
        from ptz_visual_servo.adapters.carm_arm_ptz import RosbridgeCompressedImageProvider

        prov = object.__new__(RosbridgeCompressedImageProvider)
        prov.url = "ws://127.0.0.1:9091"
        prov.topic = "/camera/color/compressed"
        prov._lock = threading.Lock()
        prov._latest = None
        prov._seq = 0
        prov._connected = threading.Event()
        prov._closed = threading.Event()
        prov._last_error = None
        prov._on_close(None, 1006, "abnormal closure")
        with self.assertRaises(RuntimeError) as ctx:
            prov.grab_bgr_image(timeout_sec=5.0)
        self.assertIn("disconnected", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
