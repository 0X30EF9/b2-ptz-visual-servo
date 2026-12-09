"""Standard ROS2 topic adapters (zero vendor-specific message dependencies).

Uses only standard ROS2 built-in packages (`sensor_msgs`, `geometry_msgs`,
`nav_msgs`, `std_msgs`) so this project works out of the box with:
- Any ROS2 camera (`sensor_msgs/Image` or `sensor_msgs/CompressedImage`)
- Any SLAM / Nav2 stack (`nav_msgs/Odometry`, `geometry_msgs/PoseStamped`,
  or `geometry_msgs/PoseWithCovarianceStamped`)
- Any PTZ gimbal controlled via standard ROS2 topics (`sensor_msgs/JointState`,
  `geometry_msgs/Vector3`, `std_msgs/Float64MultiArray`, or `geometry_msgs/Twist`)
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..geometry import NavTargetPose, SlamPose6DoF, pan_diff_deg, quat_to_rpy_deg, wrap_deg_360
from ..interfaces import ImageProvider, PoseProvider, PoseSnapshot, PtzActuator, PtzState


class Ros2Runtime:
    """Shared lightweight ROS2 node & background SingleThreadedExecutor for topic adapters."""

    def __init__(self, node_name: str = "generic_ptz_visual_servo") -> None:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.signals import SignalHandlerOptions

        self._rclpy = rclpy
        self._owns_context = False
        if not rclpy.ok():
            rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
            self._owns_context = True

        self.node = rclpy.create_node(node_name)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._spin_loop, name=f"ros2-{node_name}", daemon=True)
        self._thread.start()

    def _spin_loop(self) -> None:
        while not self._stop.is_set() and self._rclpy.ok():
            try:
                self._executor.spin_once(timeout_sec=0.05)
            except Exception:
                time.sleep(0.05)

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        try:
            self._executor.remove_node(self.node)
        except Exception:
            pass
        try:
            self.node.destroy_node()
        except Exception:
            pass
        if self._owns_context and self._rclpy.ok():
            try:
                self._rclpy.shutdown()
            except Exception:
                pass
        self._owns_context = False


def make_qos(reliability: str = "best_effort", depth: int = 5):
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

    rel = (
        ReliabilityPolicy.RELIABLE
        if str(reliability).lower() == "reliable"
        else ReliabilityPolicy.BEST_EFFORT
    )
    return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=max(1, int(depth)), reliability=rel)


def decode_ros_image_msg(msg: Any) -> np.ndarray:
    """Decode `sensor_msgs/Image` directly with NumPy/OpenCV (no `cv_bridge` NumPy-ABI pitfalls)."""
    enc = str(msg.encoding).lower()
    h, w = int(msg.height), int(msg.width)
    step = int(msg.step)
    buf = np.frombuffer(msg.data, dtype=np.uint8)

    if enc in ("bgr8", "8uc3"):
        arr = buf.reshape((h, step))[:, : w * 3].reshape((h, w, 3))
        return arr.copy()
    if enc == "rgb8":
        arr = buf.reshape((h, step))[:, : w * 3].reshape((h, w, 3))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if enc == "bgra8":
        arr = buf.reshape((h, step))[:, : w * 4].reshape((h, w, 4))
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if enc == "rgba8":
        arr = buf.reshape((h, step))[:, : w * 4].reshape((h, w, 4))
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if enc in ("mono8", "8uc1"):
        arr = buf.reshape((h, step))[:, :w]
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"Unsupported sensor_msgs/Image encoding: {msg.encoding}")


class RosTopicImageProvider(ImageProvider):
    """Subscribes to standard `sensor_msgs/Image` or `sensor_msgs/CompressedImage`."""

    def __init__(self, runtime: Ros2Runtime, cfg: dict) -> None:
        from sensor_msgs.msg import CompressedImage, Image

        self.runtime = runtime
        self.topic = str(cfg.get("topic", "/camera/image_raw/compressed"))
        self.msg_type_name = str(cfg.get("msg_type", "compressed")).lower()
        self.max_age_sec = float(cfg.get("max_age_sec", 2.0))
        qos = make_qos(cfg.get("qos_reliability", "best_effort"), int(cfg.get("qos_depth", 2)))

        self._lock = threading.Lock()
        self._event = threading.Event()
        self._latest_msg: Any = None
        self._latest_ts: float = 0.0
        self._seq: int = 0

        if self.msg_type_name in ("compressed", "compressed_image", "sensor_msgs/msg/compressedimage"):
            self._is_compressed = True
            self._sub = runtime.node.create_subscription(CompressedImage, self.topic, self._on_msg, qos)
        else:
            self._is_compressed = False
            self._sub = runtime.node.create_subscription(Image, self.topic, self._on_msg, qos)

    def _on_msg(self, msg: Any) -> None:
        with self._lock:
            self._latest_msg = msg
            self._latest_ts = time.monotonic()
            self._seq += 1
            self._event.set()

    def grab_bgr_image(self, timeout_sec: float = 5.0) -> np.ndarray:
        """Wait for a fresh frame arriving AFTER this call (prevents stale pre-move frames)."""
        req_time = time.monotonic()
        with self._lock:
            start_seq = self._seq
            self._event.clear()

        deadline = req_time + float(timeout_sec)
        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            self._event.wait(timeout=min(0.2, remaining))
            with self._lock:
                if self._latest_msg is not None and self._seq > start_seq:
                    msg = self._latest_msg
                    break
                self._event.clear()
        else:
            with self._lock:
                if self._latest_msg is not None and (time.monotonic() - self._latest_ts) <= self.max_age_sec:
                    msg = self._latest_msg
                else:
                    raise RuntimeError(f"Timed out waiting for image on ROS2 topic {self.topic}")

        if self._is_compressed:
            arr = np.frombuffer(msg.data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to decode CompressedImage from {self.topic}")
            return img
        return decode_ros_image_msg(msg)


class RosTopicPoseProvider(PoseProvider):
    """Subscribes to standard ROS2 SLAM/Nav2 pose and optional goal topics.

    Supported `pose_msg_type`:
    - `odometry` (`nav_msgs/msg/Odometry`) — includes twist for idle detection
    - `pose_stamped` (`geometry_msgs/msg/PoseStamped`)
    - `pose_with_covariance` (`geometry_msgs/msg/PoseWithCovarianceStamped`)
    """

    def __init__(self, runtime: Ros2Runtime, cfg: dict) -> None:
        from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
        from nav_msgs.msg import Odometry

        self.runtime = runtime
        self.pose_topic = str(cfg.get("pose_topic", "/odom"))
        self.pose_msg_type = str(cfg.get("pose_msg_type", "odometry")).lower()
        self.goal_topic = str(cfg.get("goal_topic", "") or "")
        self.idle_speed_threshold = float(cfg.get("idle_speed_threshold", 0.05))
        self.max_age_sec = float(cfg.get("max_age_sec", 3.0))

        qos = make_qos(cfg.get("qos_reliability", "best_effort"), int(cfg.get("qos_depth", 5)))
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._latest_pose: Optional[SlamPose6DoF] = None
        self._latest_speed: float = 0.0
        self._latest_frame: str = "map"
        self._latest_ts: float = 0.0
        self._latest_goal: Optional[NavTargetPose] = None

        if self.pose_msg_type in ("odometry", "odom", "nav_msgs/msg/odometry"):
            self._pose_sub = runtime.node.create_subscription(Odometry, self.pose_topic, self._on_odom, qos)
        elif self.pose_msg_type in ("pose_with_covariance", "amcl", "geometry_msgs/msg/posewithcovariancestamped"):
            self._pose_sub = runtime.node.create_subscription(
                PoseWithCovarianceStamped, self.pose_topic, self._on_pose_cov, qos
            )
        else:
            self._pose_sub = runtime.node.create_subscription(PoseStamped, self.pose_topic, self._on_pose_stamped, qos)

        self._goal_sub = None
        if self.goal_topic:
            self._goal_sub = runtime.node.create_subscription(PoseStamped, self.goal_topic, self._on_goal, qos)

    def _store_pose(self, p: Any, q: Any, frame_id: str, speed: float = 0.0) -> None:
        pose = SlamPose6DoF(
            x=float(p.x), y=float(p.y), z=float(p.z),
            q_x=float(q.x), q_y=float(q.y), q_z=float(q.z), q_w=float(q.w),
        )
        with self._lock:
            self._latest_pose = pose
            self._latest_speed = float(speed)
            self._latest_frame = frame_id or "map"
            self._latest_ts = time.monotonic()
            self._event.set()

    def _on_odom(self, msg: Any) -> None:
        lin = msg.twist.twist.linear
        ang = msg.twist.twist.angular
        speed = max(abs(float(lin.x)), abs(float(lin.y)), abs(float(ang.z)))
        self._store_pose(msg.pose.pose.position, msg.pose.pose.orientation, msg.header.frame_id, speed)

    def _on_pose_stamped(self, msg: Any) -> None:
        self._store_pose(msg.pose.position, msg.pose.orientation, msg.header.frame_id, 0.0)

    def _on_pose_cov(self, msg: Any) -> None:
        self._store_pose(msg.pose.pose.position, msg.pose.pose.orientation, msg.header.frame_id, 0.0)

    def _on_goal(self, msg: Any) -> None:
        p = msg.pose.position
        q = msg.pose.orientation
        roll, pitch, yaw = quat_to_rpy_deg(float(q.x), float(q.y), float(q.z), float(q.w))
        with self._lock:
            self._latest_goal = NavTargetPose(
                x=float(p.x),
                y=float(p.y),
                z=float(p.z),
                yaw_rad=math.radians(yaw),
                roll_rad=math.radians(roll),
                pitch_rad=math.radians(pitch),
            )

    def get_snapshot(self, timeout_sec: float = 3.0) -> PoseSnapshot:
        deadline = time.monotonic() + float(timeout_sec)
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest_pose is not None and (time.monotonic() - self._latest_ts) <= self.max_age_sec:
                    return PoseSnapshot(
                        pose=self._latest_pose,
                        nav_target=self._latest_goal,
                        is_idle=self._latest_speed <= self.idle_speed_threshold,
                        speed_max=self._latest_speed,
                        frame_id=self._latest_frame,
                        meta={"pose_topic": self.pose_topic, "age_sec": round(time.monotonic() - self._latest_ts, 3)},
                    )
            self._event.wait(timeout=0.1)
        raise RuntimeError(f"No fresh pose received on ROS2 topic {self.pose_topic} within {timeout_sec:.1f}s")


class StaticPoseProvider(PoseProvider):
    """Fallback PoseProvider for fixed cameras or SLAM-less visual servoing."""

    def __init__(self, pose: Optional[SlamPose6DoF] = None) -> None:
        self._pose = pose or SlamPose6DoF(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    def get_snapshot(self, timeout_sec: float = 3.0) -> PoseSnapshot:
        del timeout_sec
        return PoseSnapshot(pose=self._pose, nav_target=None, is_idle=True, speed_max=0.0, meta={"backend": "static"})


class RosTopicPtzActuator(PtzActuator):
    """Generic ROS2 topic-based PTZ actuator supporting position or velocity interfaces.

    State topic (`state_msg_type`):
    - `joint_state` (`sensor_msgs/msg/JointState`): matches `pan_joint`, `tilt_joint`, optional `zoom_joint`
    - `vector3` (`geometry_msgs/msg/Vector3`): x=pan, y=tilt, z=zoom
    - `vector3_stamped` (`geometry_msgs/msg/Vector3Stamped`)

    Command topic (`cmd_msg_type`):
    - `joint_state` (`sensor_msgs/msg/JointState`): position command
    - `vector3` (`geometry_msgs/msg/Vector3`): x=pan, y=tilt, z=zoom
    - `float64_array` (`std_msgs/msg/Float64MultiArray`): [pan, tilt, zoom]
    - `twist` (`geometry_msgs/msg/Twist`): closed-loop velocity controller using `state_topic` feedback
    """

    def __init__(self, runtime: Ros2Runtime, cfg: dict) -> None:
        from geometry_msgs.msg import Twist, Vector3, Vector3Stamped
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64MultiArray

        self.runtime = runtime
        self.state_topic = str(cfg.get("state_topic", "/ptz/joint_states"))
        self.state_msg_type = str(cfg.get("state_msg_type", "joint_state")).lower()
        self.cmd_topic = str(cfg.get("cmd_topic", "/ptz/cmd_position"))
        self.cmd_msg_type = str(cfg.get("cmd_msg_type", "joint_state")).lower()

        self.pan_joint = str(cfg.get("pan_joint", "ptz_pan_joint"))
        self.tilt_joint = str(cfg.get("tilt_joint", "ptz_tilt_joint"))
        self.zoom_joint = str(cfg.get("zoom_joint", "ptz_zoom_joint"))
        self.angle_unit = str(cfg.get("angle_unit", "deg")).lower()  # "deg" or "rad"
        self.pan_sign = float(cfg.get("pan_sign", 1.0))
        self.tilt_sign = float(cfg.get("tilt_sign", 1.0))

        self.default_tol = float(cfg.get("move_tolerance_deg", 0.2))
        self.move_timeout = float(cfg.get("move_timeout_sec", 12.0))
        self.settle_move = float(cfg.get("settle_after_move_sec", 0.6))
        self.settle_zoom = float(cfg.get("settle_after_zoom_sec", 1.4))
        self.twist_kp = float(cfg.get("twist_kp", 0.08))
        self.twist_max_vel = float(cfg.get("twist_max_vel", 0.6))
        self.twist_invert_pan = bool(cfg.get("twist_invert_pan", True))
        self.twist_invert_tilt = bool(cfg.get("twist_invert_tilt", False))

        self._lock = threading.Lock()
        self._event = threading.Event()
        self._state: Optional[PtzState] = None
        self._state_ts: float = 0.0

        qos_sub = make_qos(cfg.get("qos_reliability", "best_effort"), 5)
        qos_pub = make_qos("reliable", 5)

        if self.state_msg_type == "vector3":
            self._sub = runtime.node.create_subscription(Vector3, self.state_topic, self._on_vec3, qos_sub)
        elif self.state_msg_type == "vector3_stamped":
            self._sub = runtime.node.create_subscription(Vector3Stamped, self.state_topic, self._on_vec3_stamped, qos_sub)
        else:
            self._sub = runtime.node.create_subscription(JointState, self.state_topic, self._on_joint_state, qos_sub)

        self._msg_classes = {
            "joint_state": JointState,
            "vector3": Vector3,
            "float64_array": Float64MultiArray,
            "twist": Twist,
        }
        pub_cls = self._msg_classes.get(self.cmd_msg_type, JointState)
        self._pub = runtime.node.create_publisher(pub_cls, self.cmd_topic, qos_pub)

    def _to_deg(self, val: float) -> float:
        return math.degrees(val) if self.angle_unit == "rad" else float(val)

    def _from_deg(self, deg: float) -> float:
        return math.radians(deg) if self.angle_unit == "rad" else float(deg)

    def _update_state(self, pan_raw: float, tilt_raw: float, zoom_val: float) -> None:
        pan = wrap_deg_360(self._to_deg(pan_raw) * self.pan_sign)
        tilt = max(-90.0, min(90.0, self._to_deg(tilt_raw) * self.tilt_sign))
        zoom = max(1.0, float(zoom_val))
        with self._lock:
            self._state = PtzState(pan=pan, tilt=tilt, zoom=zoom)
            self._state_ts = time.monotonic()
            self._event.set()

    def _on_joint_state(self, msg: Any) -> None:
        mapping = {name: pos for name, pos in zip(msg.name, msg.position)}
        if self.pan_joint not in mapping or self.tilt_joint not in mapping:
            return
        zoom_val = mapping.get(self.zoom_joint, 1.0)
        self._update_state(mapping[self.pan_joint], mapping[self.tilt_joint], zoom_val)

    def _on_vec3(self, msg: Any) -> None:
        self._update_state(float(msg.x), float(msg.y), float(msg.z) if float(msg.z) > 0 else 1.0)

    def _on_vec3_stamped(self, msg: Any) -> None:
        v = msg.vector
        self._update_state(float(v.x), float(v.y), float(v.z) if float(v.z) > 0 else 1.0)

    def get_position(self) -> PtzState:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with self._lock:
                if self._state is not None:
                    return self._state
            self._event.wait(timeout=0.1)
        raise RuntimeError(f"No PTZ feedback received on ROS2 topic {self.state_topic}")

    def _publish_position_cmd(self, pan_deg: float, tilt_deg: float, zoom: float) -> None:
        pan_out = self._from_deg(pan_deg * self.pan_sign)
        tilt_out = self._from_deg(tilt_deg * self.tilt_sign)
        cls = self._msg_classes[self.cmd_msg_type]

        if self.cmd_msg_type == "vector3":
            msg = cls(x=float(pan_out), y=float(tilt_out), z=float(zoom))
        elif self.cmd_msg_type == "float64_array":
            msg = cls(data=[float(pan_out), float(tilt_out), float(zoom)])
        else:
            msg = cls()
            msg.name = [self.pan_joint, self.tilt_joint, self.zoom_joint]
            msg.position = [float(pan_out), float(tilt_out), float(zoom)]
        self._pub.publish(msg)

    def _move_via_twist(self, target_pan: float, target_tilt: float, tol: float) -> PtzState:
        Twist = self._msg_classes["twist"]
        deadline = time.monotonic() + self.move_timeout
        try:
            while time.monotonic() < deadline:
                cur = self.get_position()
                err_p = pan_diff_deg(target_pan, cur.pan)
                err_t = target_tilt - cur.tilt
                if abs(err_p) <= tol and abs(err_t) <= tol:
                    break
                vz = max(-self.twist_max_vel, min(self.twist_max_vel, err_p * self.twist_kp))
                vy = max(-self.twist_max_vel, min(self.twist_max_vel, err_t * self.twist_kp))
                if self.twist_invert_pan:
                    vz = -vz
                if self.twist_invert_tilt:
                    vy = -vy
                tw = Twist()
                tw.angular.z = float(vz)
                tw.angular.y = float(vy)
                self._pub.publish(tw)
                time.sleep(0.08)
        finally:
            self._pub.publish(Twist())
        return self.get_position()

    def move_to_position(
        self,
        pan: float,
        tilt: float,
        zoom: Optional[float] = None,
        *,
        tolerance_deg: Optional[float] = None,
        settle_sec: Optional[float] = None,
    ) -> PtzState:
        target_pan = wrap_deg_360(pan)
        target_tilt = max(-90.0, min(90.0, float(tilt)))
        tol = self.default_tol if tolerance_deg is None else float(tolerance_deg)

        cur_before = self.get_position()
        target_zoom = cur_before.zoom if zoom is None else max(1.0, float(zoom))
        zoom_changed = zoom is not None and abs(target_zoom - cur_before.zoom) > 0.12

        if self.cmd_msg_type == "twist":
            self._move_via_twist(target_pan, target_tilt, tol)
        else:
            self._publish_position_cmd(target_pan, target_tilt, target_zoom)
            deadline = time.monotonic() + self.move_timeout
            while time.monotonic() < deadline:
                st = self.get_position()
                if (
                    abs(pan_diff_deg(st.pan, target_pan)) <= tol
                    and abs(st.tilt - target_tilt) <= tol
                    and (zoom is None or abs(st.zoom - target_zoom) <= 0.15)
                ):
                    break
                time.sleep(0.1)

        wait_s = settle_sec if settle_sec is not None else (self.settle_zoom if zoom_changed else self.settle_move)
        if wait_s > 0:
            time.sleep(wait_s)
        return self.get_position()
