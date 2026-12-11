"""6DoF SLAM geometry, PTZ kinematics, triangulation, and depth-free IBVS projection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class SlamPose6DoF:
    x: float
    y: float
    z: float
    q_x: float
    q_y: float
    q_z: float
    q_w: float

    @classmethod
    def from_dict(cls, data: dict) -> "SlamPose6DoF":
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            z=float(data["z"]),
            q_x=float(data["q_x"]),
            q_y=float(data["q_y"]),
            q_z=float(data["q_z"]),
            q_w=float(data["q_w"]),
        )

    def to_dict(self) -> dict:
        roll, pitch, yaw = self.rpy_deg()
        return {
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "q_x": self.q_x,
            "q_y": self.q_y,
            "q_z": self.q_z,
            "q_w": self.q_w,
            "roll_deg": round(roll, 4),
            "pitch_deg": round(pitch, 4),
            "yaw_deg": round(yaw, 4),
        }

    def rotation_matrix(self) -> np.ndarray:
        return quat_to_rot(self.q_x, self.q_y, self.q_z, self.q_w)

    def translation_vector(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    def rpy_deg(self) -> Tuple[float, float, float]:
        return quat_to_rpy_deg(self.q_x, self.q_y, self.q_z, self.q_w)


@dataclass(frozen=True)
class NavTargetPose:
    """Nominal navigation target pose (e.g. from ROS2 goal topic or navigation controller)."""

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


@dataclass(frozen=True)
class GimbalExtrinsics:
    """Static transform from robot base frame (SLAM body) to PTZ gimbal base frame."""

    t_base_to_gimbal: Tuple[float, float, float] = (0.22, 0.0, 0.28)
    rpy_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    pan_clockwise_positive: bool = True
    tilt_up_positive: bool = True

    @classmethod
    def from_dict(cls, data: dict) -> "GimbalExtrinsics":
        t = data.get("base_to_gimbal_translation_m", [0.22, 0.0, 0.28])
        rpy = data.get("base_to_gimbal_rpy_deg", [0.0, 0.0, 0.0])
        return cls(
            t_base_to_gimbal=(float(t[0]), float(t[1]), float(t[2])),
            rpy_deg=(float(rpy[0]), float(rpy[1]), float(rpy[2])),
            pan_clockwise_positive=bool(data.get("pan_clockwise_positive", True)),
            tilt_up_positive=bool(data.get("tilt_up_positive", True)),
        )

    def rotation_matrix(self) -> np.ndarray:
        return rpy_deg_to_rot(*self.rpy_deg)

    def translation_vector(self) -> np.ndarray:
        return np.array(self.t_base_to_gimbal, dtype=np.float64)


def wrap_deg_360(angle_deg: float) -> float:
    return float(angle_deg % 360.0)


def wrap_deg_180(angle_deg: float) -> float:
    return float((angle_deg + 180.0) % 360.0 - 180.0)


def pan_diff_deg(a_deg: float, b_deg: float) -> float:
    """Shortest signed angular difference (a - b) in [-180, 180)."""
    return wrap_deg_180(a_deg - b_deg)


def quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert unit quaternion (x, y, z, w) to 3x3 rotation matrix R_map_base."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n <= 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rpy_deg_to_rot(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """ZYX intrinsic Euler angles (yaw -> pitch -> roll) to 3x3 rotation matrix."""
    r, p, y = map(math.radians, (roll_deg, pitch_deg, yaw_deg))
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return rz @ ry @ rx


def rot_to_quat(R: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert 3x3 rotation matrix to quaternion (qx, qy, qz, qw)."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    return qx / n, qy / n, qz / n, qw / n


def quat_to_rpy_deg(qx: float, qy: float, qz: float, qw: float) -> Tuple[float, float, float]:
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.degrees(math.atan2(sinr_cosp, cosr_cosp))
    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.degrees(math.asin(sinp))
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.degrees(math.atan2(siny_cosp, cosy_cosp))
    return roll, pitch, yaw


def ptz_to_ray_gimbal(
    pan_deg: float,
    tilt_deg: float,
    extrinsics: GimbalExtrinsics = GimbalExtrinsics(),
) -> np.ndarray:
    """Convert PTZ (pan, tilt) in degrees to unit optical-axis vector in gimbal frame (+X fwd, +Y left, +Z up)."""
    yaw_rad = math.radians(-pan_deg if extrinsics.pan_clockwise_positive else pan_deg)
    pitch_rad = math.radians(tilt_deg if extrinsics.tilt_up_positive else -tilt_deg)
    cp = math.cos(pitch_rad)
    return np.array([cp * math.cos(yaw_rad), cp * math.sin(yaw_rad), math.sin(pitch_rad)], dtype=np.float64)


def ray_gimbal_to_ptz(
    vec_gimbal: np.ndarray,
    extrinsics: GimbalExtrinsics = GimbalExtrinsics(),
) -> Tuple[float, float]:
    """Invert a non-zero vector in gimbal frame (+X fwd, +Y left, +Z up) to PTZ (pan_deg in [0,360), tilt_deg in [-90,90])."""
    v = np.asarray(vec_gimbal, dtype=np.float64)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12:
        raise ValueError("Zero direction vector cannot be inverted to PTZ angles")
    v = v / norm
    yaw_deg = math.degrees(math.atan2(v[1], v[0]))
    horiz = math.hypot(v[0], v[1])
    pitch_deg = math.degrees(math.atan2(v[2], horiz))
    pan_deg = wrap_deg_360(-yaw_deg if extrinsics.pan_clockwise_positive else yaw_deg)
    tilt_deg = pitch_deg if extrinsics.tilt_up_positive else -pitch_deg
    tilt_deg = max(-90.0, min(90.0, tilt_deg))
    return pan_deg, tilt_deg


def gimbal_pose_in_map(
    slam_pose: SlamPose6DoF,
    extrinsics: GimbalExtrinsics = GimbalExtrinsics(),
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (R_map_gimbal, t_map_gimbal) in map frame."""
    R_mb = slam_pose.rotation_matrix()
    t_mb = slam_pose.translation_vector()
    R_bg = extrinsics.rotation_matrix()
    t_bg = extrinsics.translation_vector()
    R_mg = R_mb @ R_bg
    t_mg = t_mb + R_mb @ t_bg
    return R_mg, t_mg


def observation_to_map_ray(
    slam_pose: SlamPose6DoF,
    pan_deg: float,
    tilt_deg: float,
    extrinsics: GimbalExtrinsics = GimbalExtrinsics(),
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (origin_map, unit_dir_map) of the PTZ optical ray in map frame."""
    R_mg, t_mg = gimbal_pose_in_map(slam_pose, extrinsics)
    d_g = ptz_to_ray_gimbal(pan_deg, tilt_deg, extrinsics)
    d_m = R_mg @ d_g
    d_m /= float(np.linalg.norm(d_m))
    return t_mg, d_m


def compensate_ptz_attitude_only(
    ref_pose: SlamPose6DoF,
    cur_pose: SlamPose6DoF,
    ref_pan_deg: float,
    ref_tilt_deg: float,
    extrinsics: GimbalExtrinsics = GimbalExtrinsics(),
) -> Tuple[float, float]:
    """Depth-free 3D attitude compensation (cancels yaw + roll + pitch deviation)."""
    R_mg_ref, _ = gimbal_pose_in_map(ref_pose, extrinsics)
    R_mg_cur, _ = gimbal_pose_in_map(cur_pose, extrinsics)
    d_ref_g = ptz_to_ray_gimbal(ref_pan_deg, ref_tilt_deg, extrinsics)
    d_map = R_mg_ref @ d_ref_g
    d_cur_g = R_mg_cur.T @ d_map
    return ray_gimbal_to_ptz(d_cur_g, extrinsics)


def compensate_ptz_yaw_only(
    ref_pose: SlamPose6DoF,
    cur_pose: SlamPose6DoF,
    ref_pan_deg: float,
    ref_tilt_deg: float,
    extrinsics: GimbalExtrinsics = GimbalExtrinsics(),
) -> Tuple[float, float]:
    """Cancel base yaw drift without coupling uncalibrated roll/pitch into tilt."""
    delta = wrap_deg_180(cur_pose.rpy_deg()[2] - ref_pose.rpy_deg()[2])
    sign = 1.0 if extrinsics.pan_clockwise_positive else -1.0
    return wrap_deg_360(ref_pan_deg + sign * delta), max(-90.0, min(90.0, ref_tilt_deg))


def compensate_ptz_attitude(
    ref_pose: SlamPose6DoF,
    cur_pose: SlamPose6DoF,
    ref_pan_deg: float,
    ref_tilt_deg: float,
    extrinsics: GimbalExtrinsics = GimbalExtrinsics(),
    attitude_mode: str = "full_3d",
    roll_pitch_gain: float = 1.0,
) -> Tuple[float, float]:
    """Select yaw-only or calibrated 3D attitude compensation.

    Intermediate gains scale each pose's Euler roll/pitch, retaining its yaw.
    Gains above one are rejected to avoid accidentally amplifying compensation.
    """
    if attitude_mode not in ("yaw_only", "full_3d"):
        raise ValueError(f"Invalid attitude_mode: {attitude_mode!r}")
    if attitude_mode == "yaw_only" or roll_pitch_gain <= 0.0:
        return compensate_ptz_yaw_only(ref_pose, cur_pose, ref_pan_deg, ref_tilt_deg, extrinsics)
    if not math.isfinite(roll_pitch_gain) or roll_pitch_gain > 1.0:
        raise ValueError("roll_pitch_gain must be finite and <= 1.0")
    if roll_pitch_gain == 1.0:
        return compensate_ptz_attitude_only(ref_pose, cur_pose, ref_pan_deg, ref_tilt_deg, extrinsics)

    def scaled(pose: SlamPose6DoF) -> SlamPose6DoF:
        roll, pitch, yaw = pose.rpy_deg()
        q = rot_to_quat(rpy_deg_to_rot(roll * roll_pitch_gain, pitch * roll_pitch_gain, yaw))
        return SlamPose6DoF(pose.x, pose.y, pose.z, *q)

    return compensate_ptz_attitude_only(scaled(ref_pose), scaled(cur_pose), ref_pan_deg, ref_tilt_deg, extrinsics)


def compensate_ptz_with_depth(
    ref_pose: SlamPose6DoF,
    cur_pose: SlamPose6DoF,
    ref_pan_deg: float,
    ref_tilt_deg: float,
    estimated_depth_m: float,
    extrinsics: GimbalExtrinsics = GimbalExtrinsics(),
) -> Tuple[float, float]:
    """Full 6DoF compensation given an estimated target distance from reference gimbal."""
    if estimated_depth_m <= 0.05:
        raise ValueError("estimated_depth_m must be > 0.05m")
    o_ref, d_ref_m = observation_to_map_ray(ref_pose, ref_pan_deg, ref_tilt_deg, extrinsics)
    p_target_map = o_ref + float(estimated_depth_m) * d_ref_m
    return compensate_ptz_from_target_3d(cur_pose, p_target_map, extrinsics)


def compensate_ptz_from_target_3d(
    cur_pose: SlamPose6DoF,
    target_map_xyz: Sequence[float],
    extrinsics: GimbalExtrinsics = GimbalExtrinsics(),
) -> Tuple[float, float]:
    """Full 6DoF inverse kinematics from known target 3D map coordinates."""
    R_mg_cur, t_mg_cur = gimbal_pose_in_map(cur_pose, extrinsics)
    p_map = np.asarray(target_map_xyz, dtype=np.float64)
    p_cur_g = R_mg_cur.T @ (p_map - t_mg_cur)
    return ray_gimbal_to_ptz(p_cur_g, extrinsics)


def triangulate_rays(
    observations: Iterable[Tuple[SlamPose6DoF, float, float]],
    extrinsics: GimbalExtrinsics = GimbalExtrinsics(),
) -> Dict[str, object]:
    """Linear least-squares triangulation of 2+ (slam_pose, pan_deg, tilt_deg) rays.

    Returns map-frame 3D point, ray residuals (meters), and per-observation depths.
    """
    rays = [observation_to_map_ray(p, pan, tilt, extrinsics) for p, pan, tilt in observations]
    if len(rays) < 2:
        raise ValueError("Triangulation requires at least 2 observations")

    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    for o, d in rays:
        P = I3 - np.outer(d, d)
        A += P
        b += P @ o

    cond = float(np.linalg.cond(A))
    if not math.isfinite(cond) or cond > 1e6:
        raise ValueError(f"Rays are nearly parallel (cond={cond:.1f}); increase baseline between viewpoints")

    p_est = np.linalg.solve(A, b)
    residuals = []
    depths = []
    for o, d in rays:
        v = p_est - o
        t = float(np.dot(v, d))
        perp = v - t * d
        depths.append(t)
        residuals.append(float(np.linalg.norm(perp)))

    return {
        "target_map_xyz": [float(p_est[0]), float(p_est[1]), float(p_est[2])],
        "depths_m": [round(x, 4) for x in depths],
        "ray_residuals_m": [round(x, 4) for x in residuals],
        "mean_residual_m": round(float(np.mean(residuals)), 4),
        "condition_number": round(cond, 2),
    }


def interpolate_focal_px(zoom: float, focal_curve: Dict[str, Sequence[float]]) -> Tuple[float, float]:
    """Piecewise-linear interpolation of effective focal length (fx, fy) in pixels vs zoom."""
    pts = sorted((float(k), float(v[0]), float(v[1])) for k, v in focal_curve.items())
    if not pts:
        raise ValueError("focal_curve cannot be empty")
    z = float(zoom)
    if z <= pts[0][0]:
        scale = z / pts[0][0]
        return pts[0][1] * scale, pts[0][2] * scale
    if z >= pts[-1][0]:
        scale = z / pts[-1][0]
        return pts[-1][1] * scale, pts[-1][2] * scale
    for i in range(len(pts) - 1):
        z0, fx0, fy0 = pts[i]
        z1, fx1, fy1 = pts[i + 1]
        if z0 <= z <= z1:
            t = (z - z0) / (z1 - z0)
            return fx0 + t * (fx1 - fx0), fy0 + t * (fy1 - fy0)
    return pts[-1][1], pts[-1][2]


def pixel_error_to_ptz_delta(
    eu_px: float,
    ev_px: float,
    fx_px: float,
    fy_px: float,
    camera_roll_deg: float = 0.0,
    gain_kp: float = 0.85,
    max_step_deg: float = 18.0,
    extrinsics: GimbalExtrinsics = GimbalExtrinsics(),
) -> Tuple[float, float]:
    """Depth-free IBVS control law: pixel error (target - center) -> (delta_pan_deg, delta_tilt_deg).

    Image axes: +u right, +v down.
    When target is right of center (eu > 0), pan should increase (+pan_clockwise).
    When target is above center (ev < 0), tilt should increase (+tilt_up).
    If gimbal has roll (positive right-side-down in image), derotate (eu, ev) first.
    """
    phi = math.radians(camera_roll_deg)
    c, s = math.cos(phi), math.sin(phi)
    eu_corr = c * eu_px - s * ev_px
    ev_corr = s * eu_px + c * ev_px

    d_pan = gain_kp * math.degrees(math.atan2(eu_corr, fx_px))
    d_tilt = gain_kp * math.degrees(math.atan2(-ev_corr, fy_px))

    if not extrinsics.pan_clockwise_positive:
        d_pan = -d_pan
    if not extrinsics.tilt_up_positive:
        d_tilt = -d_tilt

    d_pan = max(-max_step_deg, min(max_step_deg, d_pan))
    d_tilt = max(-max_step_deg, min(max_step_deg, d_tilt))
    return float(d_pan), float(d_tilt)


def perturb_slam_pose(
    base_pose: SlamPose6DoF,
    dx: float = 0.0,
    dy: float = 0.0,
    dz: float = 0.0,
    droll_deg: float = 0.0,
    dpitch_deg: float = 0.0,
    dyaw_deg: float = 0.0,
) -> SlamPose6DoF:
    """Create a synthetic perturbed SLAM pose for offline or stationary benchmarking."""
    R_base = base_pose.rotation_matrix()
    R_delta = rpy_deg_to_rot(droll_deg, dpitch_deg, dyaw_deg)
    R_new = R_base @ R_delta
    qx, qy, qz, qw = rot_to_quat(R_new)
    return SlamPose6DoF(
        x=base_pose.x + dx,
        y=base_pose.y + dy,
        z=base_pose.z + dz,
        q_x=qx,
        q_y=qy,
        q_z=qz,
        q_w=qw,
    )
