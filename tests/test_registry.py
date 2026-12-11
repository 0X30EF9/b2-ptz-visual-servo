"""Unit tests for spatial-fingerprint point lookup without upstream point IDs."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from ptz_visual_servo.registry import (
    MatchTolerances,
    PointFingerprint,
    PointFingerprintRegistry,
    RegistryEntry,
)


class TestPointFingerprintRegistry(unittest.TestCase):
    def test_strict_patrol_rejects_both_field_collisions_without_changing_defaults(self):
        strict = MatchTolerances.strict_patrol()
        self.assertEqual(strict, MatchTolerances(0.35, 15, 0.5, 0.5, 0.25))
        with tempfile.TemporaryDirectory() as td:
            reg = PointFingerprintRegistry(Path(td) / "registry.json")
            key = PointFingerprint(0, 0, 0, 4.2, -15.7, 3.5)
            reg.register(RegistryEntry("field", "spec", key))
            colliding = replace(key, pan_cmd=4.1, tilt_cmd=-17.2, zoom_cmd=2.5)
            self.assertIsNotNone(reg.lookup(colliding))
            self.assertIsNone(reg.lookup(colliding, strict))
            reg.register(RegistryEntry("zoom", "spec", replace(key, zoom_cmd=5.5)))
            self.assertIsNone(reg.lookup(replace(key, zoom_cmd=5.8), strict))
            self.assertEqual(reg.lookup(replace(key, pan_cmd=4.3, zoom_cmd=5.6), strict)[0].point_id, "zoom")

    def test_atomic_register_failure_keeps_disk_and_memory_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "registry.json"
            reg = PointFingerprintRegistry(path)
            key = PointFingerprint(0, 0, 0, 0, 0, 1)
            entry = RegistryEntry("old", "spec", key)
            reg.register(entry)
            previous = path.read_bytes()
            with patch("ptz_visual_servo.registry.os.replace", side_effect=OSError("read-only")):
                with self.assertRaises(OSError):
                    reg.register(replace(entry, point_id="new"))
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(reg.entries, [entry])
            self.assertEqual(list(Path(td).iterdir()), [path])

    def test_register_merges_stale_instances(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "registry.json"
            first, second = PointFingerprintRegistry(path), PointFingerprintRegistry(path)
            key = PointFingerprint(0, 0, 0, 0, 0, 1)
            first.register(RegistryEntry("first", "spec", key))
            second.register(RegistryEntry("second", "spec", key))
            self.assertEqual([e.point_id for e in PointFingerprintRegistry(path).entries], ["first", "second"])

    def test_only_comparable_frames_match_and_legacy_fingerprints_load(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "index.json"
            registry = PointFingerprintRegistry(path)
            key = PointFingerprint(1, 2, 3, 4, 5, 1, "map")
            registry.register(RegistryEntry("valve", "valve", key))
            restored = PointFingerprintRegistry(path)
            self.assertIsNotNone(restored.lookup(key))
            self.assertIsNone(restored.lookup(replace(key, frame_id="odom")))
            old_key = replace(key, frame_id="")
            self.assertNotIn("frame_id", old_key.to_dict())
            self.assertEqual(PointFingerprint.from_dict(old_key.to_dict()), old_key)

    def test_distinguish_multiple_targets_at_same_stop_and_fallback_on_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            idx_path = Path(td) / "registry.json"
            reg = PointFingerprintRegistry(idx_path)

            reg.register(
                RegistryEntry(
                    point_id="valve_left",
                    spec_dir="/tmp/specs/valve_left",
                    fingerprint=PointFingerprint(1.22, 0.53, 87.6, pan_cmd=24.0, tilt_cmd=6.8, zoom_cmd=10.0),
                )
            )
            reg.register(
                RegistryEntry(
                    point_id="gauge_top",
                    spec_dir="/tmp/specs/gauge_top",
                    fingerprint=PointFingerprint(1.22, 0.53, 87.6, pan_cmd=32.1, tilt_cmd=16.2, zoom_cmd=12.0),
                )
            )
            reg.register(
                RegistryEntry(
                    point_id="other_stop_same_ptz",
                    spec_dir="/tmp/specs/other_stop",
                    fingerprint=PointFingerprint(3.75, 1.69, 8.4, pan_cmd=24.0, tilt_cmd=6.8, zoom_cmd=10.0),
                )
            )

            # Reload from disk and verify exact disambiguation
            reg2 = PointFingerprintRegistry(idx_path)
            hit1 = reg2.lookup(PointFingerprint(1.20, 0.55, 89.0, pan_cmd=24.2, tilt_cmd=6.7, zoom_cmd=10.0))
            self.assertIsNotNone(hit1)
            self.assertEqual(hit1[0].point_id, "valve_left")

            hit2 = reg2.lookup(PointFingerprint(1.22, 0.53, 87.6, pan_cmd=32.0, tilt_cmd=16.0, zoom_cmd=12.0))
            self.assertIsNotNone(hit2)
            self.assertEqual(hit2[0].point_id, "gauge_top")

            hit3 = reg2.lookup(PointFingerprint(3.72, 1.70, 9.0, pan_cmd=24.0, tilt_cmd=6.8, zoom_cmd=10.0))
            self.assertIsNotNone(hit3)
            self.assertEqual(hit3[0].point_id, "other_stop_same_ptz")

            # Unknown point returns None -> triggers template-free SLAM fallback
            miss = reg2.lookup(
                PointFingerprint(1.22, 0.53, 87.6, pan_cmd=120.0, tilt_cmd=0.0, zoom_cmd=10.0),
                MatchTolerances(),
            )
            self.assertIsNone(miss)


if __name__ == "__main__":
    unittest.main()
