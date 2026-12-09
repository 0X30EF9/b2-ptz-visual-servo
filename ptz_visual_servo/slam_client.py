"""Read-only SLAM WebSocket client with safety gating (never sends robot motion commands)."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from websockets.sync.client import connect

from .geometry import SlamPose6DoF, rpy_deg_to_rot, rot_to_quat


@dataclass(frozen=True)
class NavTargetPose:
    """Nominal target pose dispatched by the inspection scheduler (ctrl_info.targetPose)."""

    x: float
    y: float
    z: float
    yaw_rad: float
    roll_rad: float = 0.0
    pitch_rad: float = 0.0

    @classmethod
    def from_ctrl_target(cls, data: dict) -> "NavTargetPose":
        return cls(
            x=float(data.get("x", 0.0)),
            y=float(data.get("y", 0.0)),
            z=float(data.get("z", 0.0)),
            yaw_rad=float(data.get("yaw", 0.0)),
            roll_rad=float(data.get("roll", 0.0)),
            pitch_rad=float(data.get("pitch", 0.0)),
        )

    @property
    def yaw_deg(self) -> float:
        return math.degrees(self.yaw_rad)

    def to_slam_pose(self) -> SlamPose6DoF:
        """Convert nominal target pose to SlamPose6DoF for zero-template feedforward."""
        R = rpy_deg_to_rot(
            math.degrees(self.roll_rad),
            math.degrees(self.pitch_rad),
            math.degrees(self.yaw_rad),
        )
        qx, qy, qz, qw = rot_to_quat(R)
        return SlamPose6DoF(x=self.x, y=self.y, z=self.z, q_x=qx, q_y=qy, q_z=qz, q_w=qw)

    def to_dict(self) -> dict:
        return {
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "z": round(self.z, 4),
            "yaw_rad": round(self.yaw_rad, 5),
            "yaw_deg": round(self.yaw_deg, 3),
        }


class ReadOnlySlamClient:
    """Subscribes briefly to Unitree B2 navigation WS (18082) in strict read-only mode."""

    def __init__(self, ws_url: str = "ws://192.168.123.162:18082", timeout_sec: float = 3.0) -> None:
        self.ws_url = ws_url
        self.timeout_sec = float(timeout_sec)

    def read_snapshot(self) -> Dict[str, Any]:
        """Read latest pos_info and ctrl_info without sending any command to the robot."""
        got: Dict[str, Any] = {}
        deadline = time.monotonic() + self.timeout_sec
        with connect(self.ws_url, open_timeout=2.0, close_timeout=1.0) as ws:
            while time.monotonic() < deadline:
                remaining = max(0.1, deadline - time.monotonic())
                try:
                    raw = ws.recv(timeout=min(1.0, remaining))
                except TimeoutError:
                    break
                if not raw:
                    continue
                msg = json.loads(raw)
                msg_type = msg.get("type")
                if msg_type in ("pos_info", "ctrl_info"):
                    got[msg_type] = msg.get("data") or {}
                if "pos_info" in got and "ctrl_info" in got:
                    break
        return got

    def get_pose_and_safety(self) -> Tuple[SlamPose6DoF, Dict[str, Any]]:
        snap = self.read_snapshot()
        pos_info = snap.get("pos_info") or {}
        current = pos_info.get("currentPose")
        if not isinstance(current, dict) or "x" not in current:
            raise RuntimeError("SLAM pos_info.currentPose unavailable")
        pose = SlamPose6DoF.from_dict(current)

        ctrl = snap.get("ctrl_info") or {}
        sm = ctrl.get("stateMachine") if isinstance(ctrl.get("stateMachine"), dict) else {}
        speed = max(
            abs(float(sm.get("vx") or 0.0)),
            abs(float(sm.get("vy") or 0.0)),
            abs(float(sm.get("vyaw") or 0.0)),
        )
        tp_raw = ctrl.get("targetPose")
        target_pose = (
            NavTargetPose.from_ctrl_target(tp_raw)
            if isinstance(tp_raw, dict) and "x" in tp_raw and "y" in tp_raw
            else None
        )
        safety = {
            "is_arrived": ctrl.get("is_arrived"),
            "state": sm.get("state"),
            "is_climbing": bool(sm.get("isClimbStairs")),
            "speed_max": speed,
            "pcd_name": pos_info.get("pcdName"),
            "target_pose": None if target_pose is None else target_pose.to_dict(),
            "safe_for_ptz_experiment": bool(ctrl.get("is_arrived", False))
            and not bool(sm.get("isClimbStairs"))
            and speed <= 0.05,
        }
        return pose, safety

    def get_idle_state(self) -> Tuple[SlamPose6DoF, Optional[NavTargetPose], Dict[str, Any]]:
        """Verify robot is idle and return (actual_6dof_pose, nominal_nav_target_pose, safety)."""
        pose, safety = self.get_pose_and_safety()
        if not safety["safe_for_ptz_experiment"]:
            raise RuntimeError(
                f"Safety gate blocked: robot is not idle/arrived ({safety}). "
                "Refusing to run standalone PTZ experiment to avoid affecting navigation."
            )
        tp = safety.get("target_pose")
        nav_target = (
            NavTargetPose(
                x=float(tp["x"]),
                y=float(tp["y"]),
                z=float(tp["z"]),
                yaw_rad=float(tp["yaw_rad"]),
            )
            if isinstance(tp, dict)
            else None
        )
        return pose, nav_target, safety

    def assert_robot_idle(self) -> SlamPose6DoF:
        pose, _, _ = self.get_idle_state()
        return pose
