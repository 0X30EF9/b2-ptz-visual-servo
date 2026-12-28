# Cross-Platform Real-Hardware Validation: 6-DoF Cobot Arm (CVTE CARM A3 + Aurora 930 RGB)

To prove that `b2-ptz-visual-servo` is genuinely **hardware-agnostic** beyond the original Unitree B2 quadruped + Hikmicro 10× optical-zoom PTZ platform, we plugged a completely different robot morphology—a **6-DoF collaborative robotic arm (CVTE CARM A3)** with an Eye-in-Hand **Deptrum Aurora 930 RGB camera (`640×400`, fixed `1.0x`)**—into the unmodified `SlamVisualServoController` core engine.

## 1. Zero Core-Engine Changes

Only two lightweight adapters were added in [`ptz_visual_servo/adapters/carm_arm_ptz.py`](../ptz_visual_servo/adapters/carm_arm_ptz.py) with configuration [`config/carm_a3_aurora930.json`](../config/carm_a3_aurora930.json):

- **`CarmWristPtzActuator` (`PtzActuator`)**: Exploits the fact that CVTE CARM A3's wrist joints `J4` and `J5` intersect at a single orthogonal spherical wrist center (`J4 -> J5 = [0, 0, 0]`). Parked overhead at `HOME_Q = [0.0, 1.30, -1.00, 0.0, 1.05, 0.0]`, live ±4° probing verified `< 1.5%` cross-axis pixel coupling (`J4 +4° -> du=+36.9 px, dv=+0.6 px`; `J5 +4° -> du=+0.4 px, dv=-40.8 px`), making `(J4, J5)` behave as a clean virtual 2-DoF PTZ gimbal.
- **`RosbridgeCompressedImageProvider` (`ImageProvider`)**: Reads live `sensor_msgs/CompressedImage` frames from `/camera/color/compressed` over ROSBridge (`ws://127.0.0.1:9091`) with zero `rclpy` or `cv_bridge` dependency.
- **`StaticPoseProvider` (`PoseProvider`)**: Standard built-in static pose provider for a fixed-base robot arm.

Notably, the controller was given **raw camera intrinsics** (`fx = 419.225 px, fy = 420.012 px`, `gain_kp = 0.65`) without modeling the `~102 mm` wrist-to-camera lever arm (which causes a `26%–39%` effective focal-length shift at tabletop working distance) and **zero depth input**, directly testing depth-free IBVS robustness to model mismatch.

## 2. Live Real-Hardware Results (2026-12-28)

Reference template was taught once at `HOME_Q` (`pan = 0.0°, tilt = 0.0°, zoom = 1.0x`) with convergence tolerance `5.0 px` on `640×400`. Three angular disturbances spanning opposite quadrants (including `0°/360°` pan wraparound) were injected:

| Scenario | Injected Bias `(pan, tilt)` | A. Open-Loop Error (SIFT Inliers) | B. `angle_ibvs` Final Error (SIFT Inliers) | Error Reduction | IBVS Moves | Final PTZ `(pan, tilt)` | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scene 1 (Moderate)** | `(+8.0°, +6.0°)` | `90.9 px` (`251`) | **`3.4 px`** (`370`) | **`-96.3%`** | `2` | `(0.34°, +0.11°)` | `aligned` |
| **Scene 2 (Opposite / Wrap)** | `(-10.0°, -7.0°)` | `122.3 px` (`189`) | **`2.3 px`** (`375`) | **`-98.1%`** | `2` | `(359.75°, -0.04°)` | `aligned` |
| **Scene 3 (Large Asymmetric)** | `(+13.0°, -8.0°)` | `156.7 px` (`162`) | **`3.3 px`** (`382`) | **`-97.9%`** | `2` | `(0.36°, +0.02°)` | `aligned` |

- **Convergence**: **3/3 `aligned`** within **2 closed-loop IBVS moves** (`9.42–10.55 s` total per scene at conservative `speed_level = 1.0`, including initial bias move and post-move settle).
- **Zero Safety Regressions**: `regression_reverted = false`, `guardrail_triggered = false` across all runs.
- **Full Evidence**: Raw JSON trace and annotated frames are archived under [`captures/carm_a3_ibvs/`](../captures/carm_a3_ibvs/):
  - [`experiment_report.json`](../captures/carm_a3_ibvs/experiment_report.json)
  - [`comparison_carm_a3_ibvs.jpg`](../captures/carm_a3_ibvs/comparison_carm_a3_ibvs.jpg) (3×2 before/after annotated collage)
  - [`ref_ground_truth.jpg`](../captures/carm_a3_ibvs/ref_ground_truth.jpg)
