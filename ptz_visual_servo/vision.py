"""CPU-friendly multi-detector visual target localization with optional OSD masking."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


_NCC_MIN_VALID_FRACTION = 0.5
_NCC_MIN_STDDEV = 4.0


@dataclass
class MatchResult:
    ok: bool
    method: str
    target_u: float = 0.0
    target_v: float = 0.0
    err_u: float = 0.0
    err_v: float = 0.0
    err_px: float = 0.0
    inliers: int = 0
    total_good: int = 0
    confidence: float = 0.0
    scale_ratio: float = 1.0
    reason: str = ""


def build_osd_mask(
    height: int,
    width: int,
    osd_boxes_norm: Sequence[Sequence[float]],
    border_margin: float = 0.02,
) -> np.ndarray:
    """Return uint8 mask (255=valid, 0=ignored) excluding optional OSD watermarks and borders."""
    mask = np.full((height, width), 255, dtype=np.uint8)
    mx = int(round(width * border_margin))
    my = int(round(height * border_margin))
    if mx > 0:
        mask[:, :mx] = 0
        mask[:, width - mx :] = 0
    if my > 0:
        mask[:my, :] = 0
        mask[height - my :, :] = 0

    for box in osd_boxes_norm:
        x0 = max(0, min(width, int(round(float(box[0]) * width))))
        y0 = max(0, min(height, int(round(float(box[1]) * height))))
        x1 = max(0, min(width, int(round(float(box[2]) * width))))
        y1 = max(0, min(height, int(round(float(box[3]) * height))))
        mask[y0:y1, x0:x1] = 0
    return mask


def _create_detector(name: str, max_features: int):
    key = str(name).lower()
    if key == "sift" and hasattr(cv2, "SIFT_create"):
        return "sift", cv2.SIFT_create(nfeatures=int(max_features)), cv2.BFMatcher(cv2.NORM_L2), 0.72
    if key == "akaze" and hasattr(cv2, "AKAZE_create"):
        return "akaze", cv2.AKAZE_create(), cv2.BFMatcher(cv2.NORM_HAMMING), 0.75
    if key == "orb" or not hasattr(cv2, "SIFT_create"):
        return "orb", cv2.ORB_create(nfeatures=int(max_features)), cv2.BFMatcher(cv2.NORM_HAMMING), 0.78
    return "sift", cv2.SIFT_create(nfeatures=int(max_features)), cv2.BFMatcher(cv2.NORM_L2), 0.72


def _homography_method() -> int:
    return getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)


def _masked_ncc_scores(
    template: np.ndarray, template_mask: np.ndarray, search: np.ndarray, search_mask: np.ndarray
) -> np.ndarray:
    """Compute zero-mean NCC over the intersection of the masks at each shift."""
    ref_valid = (template_mask != 0).astype(np.float32)
    cur_valid = (search_mask != 0).astype(np.float32)
    # Center 8-bit intensities before accumulating to reduce float32 cancellation.
    ref = (template.astype(np.float32) - 128.0) * ref_valid
    cur = (search.astype(np.float32) - 128.0) * cur_valid

    def correlate(image: np.ndarray, patch: np.ndarray) -> np.ndarray:
        return cv2.matchTemplate(image, patch, cv2.TM_CCORR)

    count = np.rint(correlate(cur_valid, ref_valid))
    divisor = np.maximum(count, 1.0)
    sum_ref = correlate(cur_valid, ref)
    sum_cur = correlate(cur, ref_valid)
    energy_ref = correlate(cur_valid, ref * ref) - sum_ref**2 / divisor
    energy_cur = correlate(cur * cur, ref_valid) - sum_cur**2 / divisor
    covariance = correlate(cur, ref) - sum_ref * sum_cur / divisor

    # Require half the patch and at least four gray levels of standard deviation
    # on both sides. Correlation on constant or almost constant data is undefined
    # or dominated by noise, even when both patches hide the same overlay.
    min_energy = count * _NCC_MIN_STDDEV**2
    valid = (
        (count >= _NCC_MIN_VALID_FRACTION * template.size)
        & (energy_ref >= min_energy)
        & (energy_cur >= min_energy)
    )
    scores = np.full(count.shape, -1.0, dtype=np.float32)
    scores[valid] = covariance[valid] / np.sqrt(energy_ref[valid] * energy_cur[valid])
    return np.clip(scores, -1.0, 1.0, out=scores)


class VisualLocalizer:
    """Locates the reference target point inside a live RGB frame without depth.

    Supports pluggable CPU feature detectors (`sift`, `akaze`, `orb`) plus automatic
    normalized cross-correlation (NCC) template fallback for fine alignment.
    """

    def __init__(
        self,
        osd_boxes_norm: Sequence[Sequence[float]] = (),
        work_scale: float = 0.5,
        min_inliers: int = 14,
        detector: str = "sift",
        max_features: int = 2000,
    ) -> None:
        self.osd_boxes_norm = [list(b) for b in osd_boxes_norm]
        self.work_scale = float(work_scale)
        self.min_inliers = int(min_inliers)
        self.detector_name, self._detector, self._bf, self._ratio = _create_detector(detector, max_features)

    def _prep_gray(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        s = self.work_scale
        if abs(s - 1.0) > 1e-3:
            small = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        else:
            small = img_bgr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        mask = build_osd_mask(gray.shape[0], gray.shape[1], self.osd_boxes_norm)
        return gray, mask, s

    def locate_target(
        self,
        ref_bgr: np.ndarray,
        cur_bgr: np.ndarray,
        ref_point_px: Optional[Tuple[float, float]] = None,
        allow_ncc_fallback: bool = True,
    ) -> MatchResult:
        """Project `ref_point_px` (default: center of ref_bgr) into `cur_bgr`."""
        H_full, W_full = cur_bgr.shape[:2]
        Hr, Wr = ref_bgr.shape[:2]
        if ref_point_px is None:
            ref_u, ref_v = Wr / 2.0, Hr / 2.0
        else:
            ref_u, ref_v = float(ref_point_px[0]), float(ref_point_px[1])

        g_ref, m_ref, s = self._prep_gray(ref_bgr)
        g_cur, m_cur, _ = self._prep_gray(cur_bgr)

        kp1, des1 = self._detector.detectAndCompute(g_ref, m_ref)
        kp2, des2 = self._detector.detectAndCompute(g_cur, m_cur)

        feat_reason = "insufficient_features"
        if des1 is not None and des2 is not None and len(kp1) >= 12 and len(kp2) >= 12:
            raw = self._bf.knnMatch(des1, des2, k=2)
            good = [m for pair in raw if len(pair) == 2 for m, n in [pair] if m.distance < self._ratio * n.distance]
            if len(good) >= self.min_inliers:
                p1 = np.float32([kp1[m.queryIdx].pt for m in good])
                p2 = np.float32([kp2[m.trainIdx].pt for m in good])
                H, inlier_mask = cv2.findHomography(p1, p2, _homography_method(), 4.0)
                if H is not None and inlier_mask is not None:
                    inliers = int(inlier_mask.sum())
                    det = float(np.linalg.det(H[:2, :2]))
                    scale_ratio = math.sqrt(abs(det)) if abs(det) > 1e-9 else 0.0
                    if inliers >= self.min_inliers and 0.45 <= scale_ratio <= 2.2:
                        pt = np.array([[[ref_u * s, ref_v * s]]], dtype=np.float32)
                        proj = cv2.perspectiveTransform(pt, H)[0, 0]
                        u_cur = float(proj[0]) / s
                        v_cur = float(proj[1]) / s
                        if -0.35 * W_full <= u_cur <= 1.35 * W_full and -0.35 * H_full <= v_cur <= 1.35 * H_full:
                            eu = u_cur - W_full / 2.0
                            ev = v_cur - H_full / 2.0
                            return MatchResult(
                                ok=True,
                                method=f"{self.detector_name}_homography",
                                target_u=u_cur,
                                target_v=v_cur,
                                err_u=eu,
                                err_v=ev,
                                err_px=math.hypot(eu, ev),
                                inliers=inliers,
                                total_good=len(good),
                                confidence=min(1.0, inliers / max(1.0, float(len(good)))),
                                scale_ratio=scale_ratio,
                                reason="ok",
                            )
                    feat_reason = f"homography_rejected(inliers={inliers},scale={scale_ratio:.2f})"
                else:
                    feat_reason = "homography_none"
            else:
                feat_reason = f"too_few_good_matches({len(good)})"

        if allow_ncc_fallback:
            ncc = self._ncc_template_fallback(
                g_ref, g_cur, m_ref, m_cur, ref_u * s, ref_v * s, s, W_full, H_full
            )
            if ncc.ok:
                return ncc
            return MatchResult(ok=False, method="failed", reason=f"{feat_reason}; {ncc.reason}")

        return MatchResult(ok=False, method="failed", reason=feat_reason)

    def _ncc_template_fallback(
        self,
        g_ref: np.ndarray,
        g_cur: np.ndarray,
        m_ref: np.ndarray,
        m_cur: np.ndarray,
        ref_u_s: float,
        ref_v_s: float,
        s: float,
        W_full: int,
        H_full: int,
    ) -> MatchResult:
        """Center-patch normalized cross correlation fallback for same-zoom fine alignment."""
        hr, wr = g_ref.shape
        pw = int(wr * 0.36)
        ph = int(hr * 0.36)
        x0 = max(int(wr * 0.05), min(wr - pw - 1, int(round(ref_u_s - pw / 2))))
        y0 = max(int(hr * 0.04), min(hr - ph - 1, int(round(ref_v_s - ph / 2))))
        tpl = g_ref[y0 : y0 + ph, x0 : x0 + pw]
        if tpl.size == 0 or tpl.shape[0] < 32 or tpl.shape[1] < 32:
            return MatchResult(ok=False, method="ncc", reason="ncc_patch_too_small")

        tpl_mask = m_ref[y0 : y0 + ph, x0 : x0 + pw]
        if cv2.countNonZero(tpl_mask) < _NCC_MIN_VALID_FRACTION * tpl.size:
            return MatchResult(ok=False, method="ncc", reason="ncc_patch_masked")
        if cv2.meanStdDev(tpl, mask=tpl_mask)[1].item() < _NCC_MIN_STDDEV:
            return MatchResult(ok=False, method="ncc", reason="ncc_patch_low_texture")
        if g_cur.shape[0] < tpl.shape[0] or g_cur.shape[1] < tpl.shape[1]:
            return MatchResult(ok=False, method="ncc", reason="ncc_search_too_small")

        res = _masked_ncc_scores(tpl, tpl_mask, g_cur, m_cur)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < 0.62:
            return MatchResult(ok=False, method="ncc", reason=f"ncc_low_score({max_val:.2f})")
        # A broad correlation peak can have high-scoring shoulders. Compare
        # separate local maxima, excluding the immediate localization tolerance.
        px, py = max_loc
        radius = max(2, min(28, int(round(0.08 * min(ph, pw)))))
        res[res < cv2.dilate(res, np.ones((3, 3), np.uint8))] = -1.0
        res[max(0, py - radius) : py + radius + 1, max(0, px - radius) : px + radius + 1] = -1.0
        second_val = float(res.max())
        if max_val - second_val < 0.04:
            return MatchResult(ok=False, method="ncc", reason=f"ncc_ambiguous({max_val:.2f},{second_val:.2f})")

        u_s = max_loc[0] + (ref_u_s - x0)
        v_s = max_loc[1] + (ref_v_s - y0)
        u_cur = float(u_s) / s
        v_cur = float(v_s) / s
        eu = u_cur - W_full / 2.0
        ev = v_cur - H_full / 2.0
        return MatchResult(
            ok=True,
            method="ncc_fallback",
            target_u=u_cur,
            target_v=v_cur,
            err_u=eu,
            err_v=ev,
            err_px=math.hypot(eu, ev),
            inliers=0,
            total_good=0,
            confidence=float(max_val),
            scale_ratio=1.0,
            reason="ok",
        )


def draw_annotated_frame(
    img_bgr: np.ndarray,
    title: str,
    subtitle: str,
    match: Optional[MatchResult] = None,
    box_radius_px: int = 120,
) -> np.ndarray:
    """Draw optical center reticle, detected target marker, error arrow, and banner."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2

    cv2.line(out, (cx - 60, cy), (cx + 60, cy), (0, 220, 0), 3)
    cv2.line(out, (cx, cy - 60), (cx, cy + 60), (0, 220, 0), 3)
    cv2.circle(out, (cx, cy), 35, (0, 220, 0), 2)

    if match is not None and match.ok:
        tu, tv = int(round(match.target_u)), int(round(match.target_v))
        in_frame = 0 <= tu < w and 0 <= tv < h
        color = (0, 255, 255) if match.err_px <= 50 else (0, 80, 255)
        if in_frame:
            cv2.circle(out, (tu, tv), 18, color, 4)
            cv2.rectangle(
                out,
                (max(0, tu - box_radius_px), max(0, tv - box_radius_px)),
                (min(w - 1, tu + box_radius_px), min(h - 1, tv + box_radius_px)),
                color,
                3,
            )
            cv2.arrowedLine(out, (cx, cy), (tu, tv), color, 4, tipLength=0.15)
        else:
            cv2.putText(
                out,
                f"TARGET OUT OF FRAME ({tu},{tv})",
                (60, h - 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.4,
                (0, 0, 255),
                4,
            )

    overlay = out.copy()
    cv2.rectangle(overlay, (0, h - 130), (w, h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, out, 0.35, 0, out)
    cv2.putText(out, title, (30, h - 75), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (255, 255, 255), 3)
    cv2.putText(out, subtitle, (30, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 255, 180), 2)
    return out


def make_comparison_grid(
    panels: List[Tuple[str, np.ndarray]],
    cols: int = 2,
    panel_width: int = 960,
) -> np.ndarray:
    """Create a side-by-side comparison sheet from labeled BGR frames."""
    resized = []
    for _, img in panels:
        h, w = img.shape[:2]
        new_h = int(round(h * (panel_width / float(w))))
        resized.append(cv2.resize(img, (panel_width, new_h), interpolation=cv2.INTER_AREA))

    rows = math.ceil(len(resized) / float(cols))
    ph, pw = resized[0].shape[:2]
    grid = np.zeros((rows * ph, cols * pw, 3), dtype=np.uint8)
    for idx, im in enumerate(resized):
        r = idx // cols
        c = idx % cols
        grid[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw] = im
    return grid
