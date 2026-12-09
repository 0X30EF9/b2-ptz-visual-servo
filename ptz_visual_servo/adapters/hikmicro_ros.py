"""Optional Hikmicro ROS2 service adapters (lazy-loaded; not required for generic ROS2 usage)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..interfaces import ImageProvider, PtzActuator, PtzState


class HikmicroRosPtzActuator(PtzActuator):
    """Wraps Hikmicro ROS2 services (`/hikmicro/ptz/*`) behind generic PtzActuator."""

    def __init__(self, cfg: dict, node_name: str = "ptz_vs_hikmicro_actuator") -> None:
        from ..ptz_ros_client import PtzRosClient

        self._client = PtzRosClient(cfg, node_name=node_name)

    @property
    def raw_client(self):
        return self._client

    def get_position(self) -> PtzState:
        st = self._client.get_position()
        return PtzState(pan=st.pan, tilt=st.tilt, zoom=st.zoom)

    def move_to_position(
        self,
        pan: float,
        tilt: float,
        zoom: Optional[float] = None,
        *,
        tolerance_deg: Optional[float] = None,
        settle_sec: Optional[float] = None,
    ) -> PtzState:
        st = self._client.move_to_position(
            pan, tilt, zoom=zoom, tolerance_deg=tolerance_deg, settle_sec=settle_sec
        )
        return PtzState(pan=st.pan, tilt=st.tilt, zoom=st.zoom)

    def supports_point_to_image(self) -> bool:
        return True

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
        st = self._client.point_to_image(
            x, y, image_width, image_height, box_width=box_width, box_height=box_height, settle_sec=settle_sec
        )
        return PtzState(pan=st.pan, tilt=st.tilt, zoom=st.zoom)

    def close(self) -> None:
        self._client.close()


class HikmicroRosImageProvider(ImageProvider):
    """In-memory `/hikmicro/get_images` ImageProvider (can share client with HikmicroRosPtzActuator)."""

    def __init__(self, cfg: dict, shared_actuator: Optional[HikmicroRosPtzActuator] = None) -> None:
        if shared_actuator is not None:
            self._client = shared_actuator.raw_client
            self._owns_client = False
        else:
            from ..ptz_ros_client import PtzRosClient

            self._client = PtzRosClient(cfg, node_name="ptz_vs_hikmicro_image")
            self._owns_client = True

    def grab_bgr_image(self, timeout_sec: float = 5.0) -> np.ndarray:
        del timeout_sec
        return self._client.grab_visible_image()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
