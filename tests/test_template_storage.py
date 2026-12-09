"""Re-teaching must publish a whole set of templates or keep the previous set."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from ptz_visual_servo.geometry import SlamPose6DoF
from ptz_visual_servo.interfaces import PtzState
from ptz_visual_servo.servo import SlamVisualServoController


class TestTemplateStorage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.manifest = self.directory / "target_spec.json"
        self.pose = SlamPose6DoF(0, 0, 0, 0, 0, 0, 1)
        self.ptz, self.image = Mock(), Mock()
        self.ptz.move_to_position.side_effect = lambda p, t, zoom, **_: PtzState(p, t, zoom)
        self.frame = np.full((120, 180, 3), 128, np.uint8)
        self.image.grab_bgr_image.return_value = self.frame
        self.controller = SlamVisualServoController(self.ptz, self.image, {})
        self.teach()

    def teach(self):
        return self.controller.teach_target(self.directory, "gauge", self.pose, 20, 1, [1, 2])

    def snapshot(self):
        return {p.relative_to(self.directory): p.read_bytes() for p in self.directory.rglob("*") if p.is_file()}

    def test_hardware_and_disk_failures_preserve_committed_files(self):
        previous = self.snapshot()
        self.image.grab_bgr_image.side_effect = [255 - self.frame, TimeoutError("camera timeout")]
        with self.assertRaises(TimeoutError):
            self.teach()
        self.assertEqual(self.snapshot(), previous)
        self.image.grab_bgr_image.side_effect = None

        real_write = cv2.imwrite
        def fail_second(path, frame):
            return False if "01_ref_" in path else real_write(path, frame)

        with patch("ptz_visual_servo.storage.cv2.imwrite", side_effect=fail_second):
            with self.assertRaisesRegex(OSError, "Cannot write image"):
                self.teach()
        self.assertEqual(self.snapshot(), previous)
        with patch.object(Path, "replace", side_effect=OSError("manifest is read-only")):
            with self.assertRaisesRegex(OSError, "manifest is read-only"):
                self.teach()
        self.assertEqual(self.snapshot(), previous)

    def test_old_manifest_remains_readable_across_successful_reteach(self):
        previous = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.image.grab_bgr_image.return_value = 255 - self.frame
        current = self.teach()
        self.assertEqual(current, json.loads(self.manifest.read_text(encoding="utf-8")))
        for old, new in zip(previous["stages"], current["stages"]):
            self.assertNotEqual(old["image_file"], new["image_file"])
            for stage, expected in ((old, 128), (new, 127)):
                image = cv2.imread(str(self.directory / stage["image_file"]))
                self.assertEqual(int(image[0, 0, 0]), expected)


if __name__ == "__main__":
    unittest.main()
