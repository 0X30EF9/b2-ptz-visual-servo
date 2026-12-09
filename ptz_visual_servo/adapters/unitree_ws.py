"""Optional Unitree B2 navigation WebSocket (18082) read-only PoseProvider adapter."""

from __future__ import annotations

from ..interfaces import PoseProvider, PoseSnapshot
from ..slam_client import ReadOnlySlamClient


class UnitreeWsPoseProvider(PoseProvider):
    """Wraps ReadOnlySlamClient behind the generic PoseProvider interface."""

    def __init__(self, cfg: dict) -> None:
        self._client = ReadOnlySlamClient(
            ws_url=str(cfg.get("ws_url", "ws://192.168.123.162:18082")),
            timeout_sec=float(cfg.get("timeout_sec", 3.0)),
        )

    def get_snapshot(self, timeout_sec: float = 3.0) -> PoseSnapshot:
        self._client.timeout_sec = float(timeout_sec)
        pose, safety = self._client.get_pose_and_safety()
        tp = safety.get("target_pose")
        from ..geometry import NavTargetPose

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
        return PoseSnapshot(
            pose=pose,
            nav_target=nav_target,
            is_idle=bool(safety.get("safe_for_ptz_experiment", False)),
            speed_max=float(safety.get("speed_max", 0.0)),
            frame_id="map",
            meta=safety,
        )
