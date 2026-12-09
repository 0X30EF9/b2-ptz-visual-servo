"""Timestamped pose samples and ROS TF conversion for the topic pose adapter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from ..geometry import SlamPose6DoF, quat_to_rot, rot_to_quat


@dataclass(frozen=True)
class StampedPose:
    pose: SlamPose6DoF
    frame: str
    stamp_ns: int

    @classmethod
    def from_msg(cls, header, pose) -> "StampedPose":
        p, q = pose.position, pose.orientation
        norm = math.hypot(q.x, q.y, q.z, q.w)
        if not header.frame_id:
            raise ValueError("Pose has an empty frame_id")
        if not all(math.isfinite(v) for v in (p.x, p.y, p.z, norm)) or norm <= 1e-12:
            raise ValueError("Pose has invalid position or orientation")
        return cls(
            SlamPose6DoF(p.x, p.y, p.z, q.x / norm, q.y / norm, q.z / norm, q.w / norm),
            header.frame_id,
            header.stamp.sec * 1_000_000_000 + header.stamp.nanosec,
        )

    def speed_from(self, previous: Optional["StampedPose"], max_gap: float) -> Optional[float]:
        if previous is None or previous.frame != self.frame or previous.stamp_ns <= 0:
            return None
        dt = (self.stamp_ns - previous.stamp_ns) * 1e-9
        if not 0 < dt <= max_gap:
            return None
        a, b = previous.pose, self.pose
        linear = math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) / dt
        dot = a.q_x * b.q_x + a.q_y * b.q_y + a.q_z * b.q_z + a.q_w * b.q_w
        angular = 2 * math.acos(min(1.0, abs(dot))) / dt
        return max(linear, angular)


class PoseTransforms:
    """Use the sample time and the existing ROS executor for TF subscriptions."""

    def __init__(self, node) -> None:
        self.buffer = None
        self.listener = None
        try:
            from tf2_ros import Buffer, TransformListener
        except ImportError:
            return  # Same-frame sources do not require tf2_ros.
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, node, spin_thread=False)

    def convert(self, sample: StampedPose, target: str, stamp_ns: int, timeout: float) -> SlamPose6DoF:
        if target == sample.frame:
            return sample.pose
        if self.buffer is None:
            raise RuntimeError(f"Converting {sample.frame} to {target} requires the ROS package tf2_ros")
        from rclpy.duration import Duration
        from rclpy.time import Time
        from tf2_ros import TransformException

        try:
            stamped = self.buffer.lookup_transform(
                target, sample.frame, Time(nanoseconds=stamp_ns), timeout=Duration(seconds=max(0.0, timeout))
            )
        except TransformException as exc:
            raise RuntimeError(f"TF {sample.frame} -> {target} unavailable at {stamp_ns} ns: {exc}") from exc
        t, q = stamped.transform.translation, stamped.transform.rotation
        rotation = quat_to_rot(q.x, q.y, q.z, q.w)
        position = rotation @ sample.pose.translation_vector() + [t.x, t.y, t.z]
        orientation = rot_to_quat(rotation @ sample.pose.rotation_matrix())
        return SlamPose6DoF(*position, *orientation)

    def close(self) -> None:
        if self.listener is not None:
            self.listener.unregister()
