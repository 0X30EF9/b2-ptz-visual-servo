"""Regression tests for the NCC fallback on same-zoom inspection images."""

import unittest

import numpy as np

from ptz_visual_servo.vision import VisualLocalizer


class TestVisualFallback(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.shape = (240, 320, 3)

    def noise(self):
        return self.rng.integers(0, 256, self.shape, dtype=np.uint8)

    def locate(self, ref, cur, boxes=()):
        # Force the fallback through the public entry point even on textured images.
        localizer = VisualLocalizer(osd_boxes_norm=boxes, work_scale=1.0, min_inliers=10_000)
        return localizer.locate_target(ref, cur)

    def test_constant_and_low_texture_have_no_location(self):
        cur = self.noise()
        for ref in (np.full(self.shape, 128, np.uint8), self.rng.integers(127, 130, self.shape, dtype=np.uint8)):
            with self.subTest(spread=int(ref.max()) - int(ref.min())):
                match = self.locate(ref, cur)
                self.assertFalse(match.ok)
                self.assertIn("ncc_patch_low_texture", match.reason)
        self.assertFalse(self.locate(self.noise(), np.full(self.shape, 128, np.uint8)).ok)

    def test_common_overlay_is_excluded_from_both_images(self):
        ref, cur = self.noise(), self.noise()
        # All pixels common to these images lie within the ignored box.
        cur[60:180, 90:230] = ref[60:180, 90:230]
        box = [90 / 320, 60 / 240, 230 / 320, 180 / 240]
        self.assertFalse(self.locate(ref, cur, [box]).ok)

        # A visible reference patch must not match its copy hidden in the live OSD.
        cur = self.noise()
        cur[0:86, 0:115] = ref[77:163, 102:217]
        self.assertFalse(self.locate(ref, cur, [[0, 0, 115 / 320, 86 / 240]]).ok)

    def test_partially_masked_translation_is_preserved(self):
        ref = self.noise()
        cur = np.roll(ref, shift=(6, 12), axis=(0, 1))
        # Cover different source pixels at the two positions with unrelated OSD.
        ref[70:170, 122:146] = 0
        cur[70:170, 122:146] = 255
        match = self.locate(ref, cur, [[122 / 320, 70 / 240, 146 / 320, 170 / 240]])
        self.assertTrue(match.ok, match.reason)
        self.assertEqual(match.method, "ncc_fallback")
        self.assertAlmostEqual(match.err_u, 12.0, delta=1.0)
        self.assertAlmostEqual(match.err_v, 6.0, delta=1.0)

    def test_two_equally_plausible_locations_are_rejected(self):
        ref, cur = self.noise(), self.noise()
        patch = ref[77:163, 102:217]
        cur[77:163, 14:129] = patch
        cur[77:163, 177:292] = patch
        match = self.locate(ref, cur)
        self.assertFalse(match.ok)
        self.assertIn("ncc_ambiguous", match.reason)


if __name__ == "__main__":
    unittest.main()
