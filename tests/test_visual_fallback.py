"""Regression tests for the NCC fallback on same-zoom inspection images."""

import unittest

import cv2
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

    def test_broad_high_zoom_peak_succeeds_while_separated_twin_peaks_fail(self):
        rng = np.random.default_rng(7)
        h, w = 600, 800
        # Half-res blurred high-zoom scene with fine surface detail creating a
        # ~12px correlation peak shoulder that previously tripped the 8px cap.
        base = rng.uniform(0, 255, (h, w)).astype(np.float32)
        macro = cv2.GaussianBlur(base, (0, 0), sigmaX=30.0, sigmaY=30.0)
        macro = cv2.normalize(macro, None, 35, 220, cv2.NORM_MINMAX)
        _, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ripple = 12.0 * np.sin(2.0 * np.pi * xx / 12.0)

        ref_gray = np.clip(macro + ripple, 0, 255).astype(np.uint8)
        ref = cv2.cvtColor(ref_gray, cv2.COLOR_GRAY2BGR)

        cur_f = np.roll(macro + ripple, shift=(10, 14), axis=(0, 1))
        cur_gray = np.clip(cur_f + rng.normal(0.0, 4.0, (h, w)), 0, 255).astype(np.uint8)
        cur = cv2.cvtColor(cur_gray, cv2.COLOR_GRAY2BGR)

        match = self.locate(ref, cur)
        self.assertTrue(match.ok, match.reason)
        self.assertEqual(match.method, "ncc_fallback")
        self.assertAlmostEqual(match.err_u, 14.0, delta=1.5)
        self.assertAlmostEqual(match.err_v, 10.0, delta=1.5)

        # Genuine separated twin copies of the same blurred center patch must
        # still be rejected as ambiguous.
        pw, ph = int(w * 0.36), int(h * 0.36)
        x0 = int(round(w / 2 - pw / 2))
        y0 = int(round(h / 2 - ph / 2))
        bg = cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.float32), (0, 0), sigmaX=30.0, sigmaY=30.0)
        bg = cv2.normalize(bg, None, 35, 220, cv2.NORM_MINMAX)
        twin = cv2.cvtColor(np.clip(bg, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        patch = ref[y0 : y0 + ph, x0 : x0 + pw]
        twin[y0 : y0 + ph, 60 : 60 + pw] = patch
        twin[y0 : y0 + ph, 450 : 450 + pw] = patch

        twin_match = self.locate(ref, twin)
        self.assertFalse(twin_match.ok)
        self.assertIn("ncc_ambiguous", twin_match.reason)


if __name__ == "__main__":
    unittest.main()
