"""Hardware-agnostic abstract interfaces for generic PTZ visual servoing.

Any robot platform, SLAM stack, RGB camera, or PTZ gimbal can plug into the
controller by implementing these three lightweight protocols—with zero vendor
SDK dependencies required in the core engine.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from .geometry import NavTargetPose, SlamPose6DoF


@dataclass(frozen=True)
class PtzState:
    """Normalized gimbal state: pan in [0, 360) deg, tilt in [-90, 90] deg, zoom >= 1.0."""

    pan: float
    tilt: float
    zoom: float = 1.0


@dataclass(frozen=True)
class PoseSnapshot:
    """Unified robot localization snapshot for SLAM feedforward and safety gating."""

    pose: SlamPose6DoF
    nav_target: Optional[NavTargetPose] = None
    is_idle: bool = True
    speed_max: float = 0.0
    frame_id: str = "map"
    meta: Dict[str, Any] = field(default_factory=dict)


class PoseProvider(ABC):
    """Provides 6DoF robot pose in map/world frame and optional safety/target info."""

    @abstractmethod
    def get_snapshot(self, timeout_sec: float = 3.0) -> PoseSnapshot:
        """Return latest 6DoF pose snapshot."""

    def assert_idle(self, timeout_sec: float = 3.0) -> PoseSnapshot:
        snap = self.get_snapshot(timeout_sec=timeout_sec)
        if not snap.is_idle:
            raise RuntimeError(
                f"Safety gate blocked: robot is not idle (speed={snap.speed_max:.3f}, meta={snap.meta})."
            )
        return snap

    def close(self) -> None:
        pass


class ImageProvider(ABC):
    """Provides latest visible BGR image frame (`np.ndarray`, HxWx3 uint8)."""

    @abstractmethod
    def grab_bgr_image(self, timeout_sec: float = 5.0) -> np.ndarray:
        """Capture and return a fresh visible BGR frame."""

    def close(self) -> None:
        pass


class PtzActuator(ABC):
    """Controls a 2-DoF (+ optional optical zoom) PTZ gimbal."""

    @abstractmethod
    def get_position(self) -> PtzState:
        """Read current PTZ (pan_deg, tilt_deg, zoom)."""

    @abstractmethod
    def move_to_position(
        self,
        pan: float,
        tilt: float,
        zoom: Optional[float] = None,
        *,
        tolerance_deg: Optional[float] = None,
        settle_sec: Optional[float] = None,
    ) -> PtzState:
        """Command gimbal to absolute (pan_deg, tilt_deg) and optional zoom."""

    def supports_point_to_image(self) -> bool:
        """Return True if the actuator natively supports pixel-click centering (e.g. Hikvision 3D PTZ)."""
        return False

    def point_to_image(
        self,
        x: int,
        y: int,
        image_width: int,
        image_height: int,
        box_width: int = 0,
        box_height: int = 0,
        settle_sec: float = 1.2,
    ) -> PtzState:
        raise NotImplementedError("This PTZ actuator does not implement native point_to_image")

    def close(self) -> None:
        pass
