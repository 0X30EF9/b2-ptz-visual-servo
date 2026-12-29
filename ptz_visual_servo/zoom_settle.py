"""Closed-loop optical zoom and focus settling, independent of the PTZ transport."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, fields
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from .geometry import pan_diff_deg


@dataclass(frozen=True)
class ZoomSettleConfig:
    zoom_tolerance: float = 0.15
    zoom_change_threshold: float = 0.12
    zoom_poll_interval_sec: float = 0.12
    zoom_stable_polls: int = 2
    zoom_stall_retry_sec: float = 1.5
    no_zoom_settle_sec: float = 0.35
    focus_settle_mode: str = "adaptive"
    focus_fixed_fallback_sec: float = 1.8
    focus_min_wait_sec: float = 0.7
    focus_no_sweep_exit_sec: float = 1.2
    focus_max_wait_sec: float = 2.8
    focus_poll_interval_sec: float = 0.02
    focus_stable_frames: int = 2
    focus_sharpness_rel_tol: float = 0.10
    focus_activity_rel_threshold: float = 0.15
    focus_activity_diff_threshold: float = 3.5
    focus_frame_diff_max: float = 5.0
    focus_min_peak_ratio: float = 0.25
    focus_max_grab_errors: int = 2

    def __post_init__(self) -> None:
        if self.focus_settle_mode not in ("adaptive", "fixed", "off"):
            raise ValueError("focus_settle_mode must be adaptive, fixed or off")
        for field in fields(self):
            if field.name == "focus_settle_mode":
                continue
            value = getattr(self, field.name)
            if field.name in ("zoom_stable_polls", "focus_stable_frames", "focus_max_grab_errors"):
                if type(value) is not int or value < 1:
                    raise ValueError(f"{field.name} must be a positive integer")
            elif not math.isfinite(value) or value < 0:
                raise ValueError(f"{field.name} must be finite and non-negative")

    @classmethod
    def from_dict(cls, cfg: dict) -> "ZoomSettleConfig":
        """Read flat settings or a zoom_settle section, with flat overrides."""
        data = {**cfg.get("zoom_settle", {}), **cfg}
        return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})


@dataclass
class FocusSettleResult:
    frame: Optional[np.ndarray]
    elapsed_sec: float
    reason: str
    frames_checked: int
    sharpness: Optional[float]


def zoom_in_tolerance(actual: float, target: float, tolerance: float) -> bool:
    # Subtracting decimal zoom readings can round an exact boundary upward.
    return abs(actual - target) <= tolerance + 1e-12


def zoom_has_changed(previous_zoom: float, target_zoom: float, cfg: ZoomSettleConfig) -> bool:
    return not zoom_in_tolerance(previous_zoom, target_zoom, cfg.zoom_change_threshold)


def compute_roi_sharpness(
    frame: np.ndarray, roi_norm=(0.2, 0.2, 0.8, 0.8), max_width: int = 640,
) -> Tuple[float, np.ndarray]:
    """Return Tenengrad energy and the same gray ROI for inter-frame comparisons."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = roi_norm
    roi = frame[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
    gray = roi if roi.ndim == 2 else cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if gray.shape[1] > max_width:
        height = max(1, round(gray.shape[0] * max_width / gray.shape[1]))
        gray = cv2.resize(gray, (max_width, height), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy)), gray


def wait_for_zoom_arrival(
    get_position, target_zoom: float, *, target_pan=None, target_tilt=None, angle_tol=0.3,
    deadline=None, timeout_sec=6.0, retry_cmd=None, cfg: Optional[ZoomSettleConfig] = None,
    clock=time.monotonic, sleep=time.sleep,
) -> Tuple[dict, float]:
    """Require consecutive measured positions. A stall can trigger one reissue."""
    cfg = cfg or ZoomSettleConfig()
    start = clock()
    if deadline is None:
        deadline = start + timeout_sec
    stable_count = 0
    stall_ref = None
    stall_since = start
    while clock() < deadline:
        pos = get_position()
        now = clock()
        if now > deadline:
            break
        if pos is None:
            raise RuntimeError("Cannot verify PTZ zoom position")
        try:
            if not isinstance(pos, dict):
                pos = {"pan": pos.pan, "tilt": pos.tilt, "zoom": pos.zoom}
            zoom = float(pos["zoom"])
            pan_ok = target_pan is None or abs(pan_diff_deg(float(pos["pan"]), target_pan)) <= angle_tol
            tilt_ok = target_tilt is None or abs(float(pos["tilt"]) - target_tilt) <= angle_tol
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("Cannot verify PTZ zoom and angle feedback") from exc
        zoom_ok = zoom_in_tolerance(zoom, target_zoom, cfg.zoom_tolerance)
        stable_count = stable_count + 1 if zoom_ok and pan_ok and tilt_ok else 0
        if stable_count >= cfg.zoom_stable_polls:
            return pos, now - start

        if zoom_ok or stall_ref is None or abs(zoom - stall_ref) >= 0.05 - 1e-12:
            stall_ref, stall_since = zoom, now
        elif retry_cmd is not None and now - stall_since >= cfg.zoom_stall_retry_sec and deadline - now > 0.5:
            retry_cmd()
            retry_cmd = None
            stall_ref = None

        remaining = deadline - clock()
        if remaining > 0:
            sleep(min(cfg.zoom_poll_interval_sec, remaining))
    raise TimeoutError("PTZ zoom feedback differs from requested zoom")


def wait_for_focus_settle(
    grab_frame: Optional[Callable[[float], np.ndarray]] = None, *, deadline=None,
    cfg: Optional[ZoomSettleConfig] = None, sharpness_fn=None, clock=time.monotonic, sleep=time.sleep,
) -> FocusSettleResult:
    """Sample fresh frames via grab_frame(timeout_sec) within the remaining move budget."""
    cfg = cfg or ZoomSettleConfig()
    start = clock()
    if deadline is None:
        deadline = math.inf
    frames_checked = 0

    def fixed_wait(reason, end):
        delay = min(cfg.focus_fixed_fallback_sec, end - clock())
        if delay > 0:
            sleep(delay)
        return FocusSettleResult(None, clock() - start, reason, frames_checked, None)

    if cfg.focus_settle_mode == "off":
        return FocusSettleResult(None, 0.0, "off", 0, None)
    if cfg.focus_settle_mode == "fixed" or grab_frame is None:
        return fixed_wait("fixed_wait", deadline)

    max_end = min(deadline, start + cfg.focus_max_wait_sec)
    measure = sharpness_fn or compute_roi_sharpness
    frame = prev_gray = prev_ten = None
    prev_elapsed = peak_ten = 0.0
    seen_af_activity = False
    stable_count = 0
    consecutive_grab_errors = 0
    while (remaining := max_end - clock()) > 0:
        try:
            frame = grab_frame(remaining)
        except Exception:
            consecutive_grab_errors += 1
            stable_count = 0
            if consecutive_grab_errors >= cfg.focus_max_grab_errors:
                return fixed_wait("grab_error_fallback", max_end)
            sleep(min(max(cfg.focus_poll_interval_sec, 0.15), max(0.0, max_end - clock())))
            continue

        consecutive_grab_errors = 0
        ten, gray = measure(frame)
        frames_checked += 1
        peak_ten = max(ten, peak_ten)
        if prev_ten is not None:
            diff = float(np.mean(cv2.absdiff(gray, prev_gray)))
            rel_change = abs(ten - prev_ten) / max(prev_ten, 1.0)
            if rel_change >= cfg.focus_activity_rel_threshold or diff >= cfg.focus_activity_diff_threshold:
                seen_af_activity = True

            # At 6x -> 10x the blurry 419, 435, 464 sequence straddles the AF
            # trigger pause. Count only post-pause pairs once activity is seen.
            # A featureless ROI (zero energy) provides no evidence of focus.
            stable = (
                (not seen_af_activity or prev_elapsed >= cfg.focus_min_wait_sec)
                and rel_change <= cfg.focus_sharpness_rel_tol
                and diff <= cfg.focus_frame_diff_max
                and ten > 0
                and ten >= cfg.focus_min_peak_ratio * peak_ten
            )
            stable_count = stable_count + 1 if stable else 0

        now = clock()
        elapsed = now - start
        prev_gray, prev_ten, prev_elapsed = gray, ten, elapsed
        if now >= max_end:
            break
        threshold = cfg.focus_min_wait_sec if seen_af_activity else cfg.focus_no_sweep_exit_sec
        if elapsed >= threshold and stable_count >= cfg.focus_stable_frames:
            reason = "af_converged" if seen_af_activity else "stable_no_sweep"
            return FocusSettleResult(frame, elapsed, reason, frames_checked, ten)

        remaining = max_end - clock()
        if remaining > 0:
            sleep(min(cfg.focus_poll_interval_sec, remaining))
    return FocusSettleResult(frame, clock() - start, "timeout_cap", frames_checked, prev_ten)
