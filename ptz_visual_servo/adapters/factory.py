"""Config-driven factory assembling any combination of Pose, Image, and PTZ adapters."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

from ..geometry import pan_diff_deg
from ..interfaces import ImageProvider, PoseProvider, PtzActuator, PtzState


@dataclass
class AdapterBundle:
    pose: PoseProvider
    image: ImageProvider
    ptz: PtzActuator
    ros_runtime: Optional[object] = None

    @contextmanager
    def restore_position(self, initial: Optional[PtzState] = None) -> Iterator[None]:
        """Restore the original gimbal position after a capture or partial move."""
        original = initial if initial is not None else self.ptz.get_position()
        try:
            yield
        finally:
            try:
                current = self.ptz.get_position()
            except Exception:
                # A lost position reading must not suppress the requested restore attempt.
                current = None
            if current is None or not (
                abs(pan_diff_deg(current.pan, original.pan)) <= 0.2
                and abs(current.tilt - original.tilt) <= 0.2
                and abs(current.zoom - original.zoom) <= 0.15
            ):
                self.ptz.move_to_position(original.pan, original.tilt, zoom=original.zoom, tolerance_deg=0.2)

    def close(self) -> None:
        for obj in (self.image, self.ptz, self.pose):
            try:
                obj.close()
            except Exception:
                pass
        if self.ros_runtime is not None:
            try:
                self.ros_runtime.close()
            except Exception:
                pass


def build_adapters(cfg: dict, node_name: str = "generic_ptz_visual_servo") -> AdapterBundle:
    """Instantiate PoseProvider, ImageProvider, and PtzActuator from config dict.

    Supports arbitrary mix-and-match backends:
    - pose.backend:  `ros_topic` | `unitree_ws` | `static`
    - image.backend: `ros_topic` | `opencv` | `hikmicro_ros` | `rosbridge_compressed`
    - ptz.backend:   `ros_topic` | `hikmicro_ros` | `carm_wrist`
    """
    pose_cfg = cfg.get("pose", {})
    image_cfg = cfg.get("image", {})
    ptz_cfg = cfg.get("ptz", {})

    pose_backend = str(pose_cfg.get("backend", "ros_topic")).lower()
    image_backend = str(image_cfg.get("backend", "ros_topic")).lower()
    ptz_backend = str(ptz_cfg.get("backend", "ros_topic")).lower()

    needs_generic_ros = "ros_topic" in (pose_backend, image_backend, ptz_backend)
    ros_runtime = None
    if needs_generic_ros:
        from .ros_generic import Ros2Runtime

        ros_runtime = Ros2Runtime(node_name=node_name)

    # 1. Pose provider
    if pose_backend == "ros_topic":
        from .ros_generic import RosTopicPoseProvider

        pose_provider: PoseProvider = RosTopicPoseProvider(ros_runtime, pose_cfg)
    elif pose_backend == "unitree_ws":
        from .unitree_ws import UnitreeWsPoseProvider

        pose_provider = UnitreeWsPoseProvider(pose_cfg)
    elif pose_backend == "static":
        from .ros_generic import StaticPoseProvider

        pose_provider = StaticPoseProvider()
    else:
        raise ValueError(f"Unsupported pose.backend: {pose_backend}")

    # 2. PTZ actuator
    hik_actuator = None
    if ptz_backend == "ros_topic":
        from .ros_generic import RosTopicPtzActuator

        ptz_actuator: PtzActuator = RosTopicPtzActuator(ros_runtime, ptz_cfg)
    elif ptz_backend == "hikmicro_ros":
        from .hikmicro_ros import HikmicroRosPtzActuator

        hik_actuator = HikmicroRosPtzActuator(ptz_cfg, node_name=f"{node_name}_hik")
        ptz_actuator = hik_actuator
    elif ptz_backend == "carm_wrist":
        from .carm_arm_ptz import CarmWristPtzActuator

        ptz_actuator = CarmWristPtzActuator(ptz_cfg)
    else:
        raise ValueError(f"Unsupported ptz.backend: {ptz_backend}")

    # 3. Image provider
    if image_backend == "ros_topic":
        from .ros_generic import RosTopicImageProvider

        image_provider: ImageProvider = RosTopicImageProvider(ros_runtime, image_cfg)
    elif image_backend == "opencv":
        from .rtsp_camera import OpenCvCameraProvider

        image_provider = OpenCvCameraProvider(
            image_cfg["source"], flush_frames=int(image_cfg.get("flush_frames", 4))
        )
    elif image_backend == "hikmicro_ros":
        from .hikmicro_ros import HikmicroRosImageProvider

        image_provider = HikmicroRosImageProvider(image_cfg, shared_actuator=hik_actuator)
    elif image_backend == "rosbridge_compressed":
        from .carm_arm_ptz import RosbridgeCompressedImageProvider

        image_provider = RosbridgeCompressedImageProvider(
            url=str(image_cfg.get("url", "ws://127.0.0.1:9091")),
            topic=str(image_cfg.get("topic", "/camera/color/compressed")),
            connect_timeout_sec=float(image_cfg.get("connect_timeout_sec", 5.0)),
        )
    else:
        raise ValueError(f"Unsupported image.backend: {image_backend}")

    return AdapterBundle(pose=pose_provider, image=image_provider, ptz=ptz_actuator, ros_runtime=ros_runtime)
