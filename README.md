# Generic PTZ Visual Servo (SLAM 6DoF Feedforward + Depth-Free RGB Visual Servoing)

一个**硬件无关、基于标准 ROS2 话题的通用云台视觉伺服框架**，用于解决移动机器人（四足/轮式/履带/无人机地面站）巡检时因底盘运动控制精度不足，导致高倍变焦（10x~25x）相机脱靶的问题。

- **零深度需求**：纯 RGB 旋转云台 IBVS 使用像素误差纠偏，可配合 SLAM 姿态前馈或可选的双视角三角化 3D 定位。最终用巡检图像的实测误差判定是否达到对准阈值。
- **标准 ROS2 话题优先（零专有 `.msg/.srv` 依赖）**：默认仅使用 ROS2 内置消息（`sensor_msgs`、`nav_msgs`、`geometry_msgs`、`std_msgs`），不依赖 `cv_bridge`（纯 NumPy 解码，规避 NumPy 2.x ABI 冲突），可即插即用接入任意 ROS2 机器人与云台。
- **插件化混搭架构**：`PoseProvider` / `ImageProvider` / `PtzActuator` 三层完全解耦，所有厂商 SDK（如海康、宇树 WebSocket、OpenCV RTSP/USB）按需懒加载，可自由混搭。

---

## 一、系统架构与标准 ROS2 话题接口

```text
  [SLAM / Nav2 / Odom]          [RGB Camera / RTSP]          [Any PTZ Gimbal]
   nav_msgs/Odometry             sensor_msgs/Image            sensor_msgs/JointState
   geometry_msgs/PoseStamped     sensor_msgs/CompressedImage  geometry_msgs/Vector3
   PoseWithCovarianceStamped     or OpenCV RTSP/USB           Float64MultiArray / Twist
            │                             │                            │
            ▼                             ▼                            ▼
     ┌───────────────────────────────────────────────────────────────────────┐
     │                    Pluggable Adapter Layer (factory.py)               │
     │   PoseProvider          ImageProvider             PtzActuator         │
     └───────────────────────────────────────────────────────────────────────┘
                                          │
                                          ▼
     ┌───────────────────────────────────────────────────────────────────────┐
     │  1. Spatial Fingerprint Registry (registry.py)                        │
     │     (nav_x, nav_y, nav_yaw, pan, tilt, zoom) -> 无需上游传点位 ID      │
     │  2. SLAM 6DoF Feedforward (geometry.py)                               │
     │     无深度 3D 姿态补偿 / 经验深度补偿 / 双视角三角化 3D 反解            │
     │  3. Depth-Free Staged-Zoom RGB IBVS (servo.py + vision.py)            │
     │     OSD 掩码 + SIFT/AKAZE/ORB + MAGSAC 单应性 + NCC 回退 + Roll 解耦   │
     └───────────────────────────────────────────────────────────────────────┘
```

### 1. 默认通用 ROS2 节点话题（`scripts/run_ros_node.py`）

| 方向 | 默认话题 | 标准消息类型 | 说明 |
| :--- | :--- | :--- | :--- |
| 订阅（SLAM 位姿） | `/odom` | `nav_msgs/msg/Odometry`（也支持 `PoseStamped` / `PoseWithCovarianceStamped`） | 提供 6DoF 位姿及速度静止门控 |
| 订阅（导航目标，可选） | `/goal_pose` | `geometry_msgs/msg/PoseStamped` | 结合云台角构成 6D 空间指纹，支持无点位 ID 查表与免模板前馈 |
| 订阅（RGB 图像） | `/camera/image_raw/compressed` | `sensor_msgs/msg/CompressedImage`（也支持原始 `sensor_msgs/msg/Image`） | `bgr8`/`rgb8`/`bgra8`/`rgba8`/`mono8` 零 `cv_bridge` 解码 |
| 订阅（云台反馈） | `/ptz/joint_states` | `sensor_msgs/msg/JointState`（也支持 `Vector3` / `Vector3Stamped`） | 支持 `deg` / `rad` 自动换算及正负号配置 |
| 发布（云台控制） | `/ptz/cmd_position` | `sensor_msgs/msg/JointState`（也支持 `Vector3` / `Float64MultiArray` / `Twist` 速度闭环） | 位置型或速度型云台均兼容 |
| 订阅（外部触发-角度） | `/ptz_visual_servo/aim_angle` | `geometry_msgs/msg/Vector3` | `x=pan_deg, y=tilt_deg, z=zoom`，自动按指纹匹配模板或降级前馈 |
| 订阅（外部触发-JSON） | `/ptz_visual_servo/aim_json` | `std_msgs/msg/String` | 完整 JSON 请求（可指定 `spec_dir`、`driver_mode`、`slam_mode` 等） |
| 发布（执行结果） | `/ptz_visual_servo/result` | `std_msgs/msg/String` | JSON 结果（含最终角度、像素误差、内点数、耗时） |
| 发布（可视化调试图） | `/ptz_visual_servo/debug_image/compressed` | `sensor_msgs/msg/CompressedImage` | 带光学十字准星与目标偏差箭头，可直接在 RViz2 / Foxglove 查看 |

### 2. 内置适配器与配置模板（`config/`）

| 配置文件 | 适用场景 | 后端组合 (`pose` / `image` / `ptz`) |
| :--- | :--- | :--- |
| `config/ros_generic.json`（默认） | 任意标准 ROS2 位置型云台与相机 | `ros_topic (Odometry)` / `ros_topic (CompressedImage)` / `ros_topic (JointState)` |
| `config/ros_twist_vel.json` | 仅支持 `cmd_vel` 速度控制的云台（ONVIF/舵机） | `ros_topic (PoseStamped)` / `ros_topic (Image)` / `ros_topic (Twist)` |
| `config/unitree_b2_hikmicro.json` | Unitree B2 + 海康云台实机调试验证 | `unitree_ws` / `hikmicro_ros` / `hikmicro_ros`（支持原生 `point_to_image`） |

> 此外：`pose.backend` 还支持 `static`（无 SLAM 固定机位纯视觉伺服）；`image.backend` 支持 `opencv`（直连 RTSP URL 或 USB 摄像头，零 ROS2 图像节点依赖）；`servo.detector` 支持 `sift` / `akaze` / `orb`。

### 3. 接入已有驱动和模板

- 标准 `JointState` 的旋转关节收发弧度，外部 `aim_angle` 请求仍使用度。历史驱动若在关节话题上以度传输，请显式设置 `ptz.angle_unit` 为 `"deg"`。
- 位置指令需要发出后的新反馈确认到位。带有效时间戳的反馈按测量时刻校验，零时间戳或无时间戳的驱动按消息到达时刻校验。通用云台的 `ptz.state_max_age_sec` 默认为 2 秒，可按设备的反馈周期调整。速度型云台在反馈过期或到位超时后发送零速。使用 `Twist` 的设备只能以当前反馈倍率拍照。
- ROS 位姿消息需要有效的时间戳和坐标系。使用 `PoseStamped` 或 `PoseWithCovarianceStamped` 时，静止检查需要连续两个时间戳递增的样本。使用里程计时，静止检查读取三轴线速度和角速度。
- 可用 `pose.reference_frame` 指定统一坐标系，例如 `map`。省略时优先使用导航目标的坐标系，无目标时使用实时位姿的坐标系。跨系运行需要安装 ROS 包 `tf2_ros`，并有对应时刻的 TF 变换。
- 新模板和指纹记录 `frame_id`。旧模板可在原位姿坐标系中继续使用。若回放需要跨系转换，请先核实模板中的位姿参考系，或在统一坐标系重新示教。历史模板若记录的实际倍率与指令相差超过 0.15×，需重新示教。
- 重新示教在所有倍率的参考图均已保存后才更新 `target_spec.json`。图片使用清单内的相对路径 `stages[].image_file`。复制点位时请复制整个模板目录，旧一轮的图片也会保留供正在运行的抓拍读取。

---

## 二、快速上手

### 1. 安装依赖（非 ROS2 环境即可运行核心库与离线闭环测试）

```bash
pip install -r requirements.txt
# 仅在需要 Unitree B2 导航 WebSocket 适配器时安装：
pip install 'websockets>=12.0'

# 运行全部单元测试（含端到端合成云台视觉伺服闭环仿真测试）
python3 -m unittest discover -s tests -v
```

### 2. 以通用 ROS2 话题节点运行

```bash
source env.sh

# 启动通用视觉伺服节点（按需替换为自己的配置文件）
python3 scripts/run_ros_node.py --config config/ros_generic.json

# 通过标准 ROS2 话题触发一次对准（x=pan, y=tilt, z=zoom）
ros2 topic pub --once /ptz_visual_servo/aim_angle geometry_msgs/msg/Vector3 "{x: 24.0, y: 6.8, z: 10.0}"

# 或通过 JSON 话题指定模板目录
ros2 topic pub --once /ptz_visual_servo/aim_json std_msgs/msg/String \
  "{data: '{\"spec_dir\": \"captures/specs/valve_01\", \"driver_mode\": \"angle_ibvs\"}'}"
```

### 3. 命令行工具（示教 / 单次对准 / 无点位 ID 路由 / 对比基准）

```bash
source env.sh

# 示教目标并自动注册到空间指纹表（支持定焦 1.0 或多倍率 2.0,5.0,10.0）
python3 scripts/teach_target.py \
  --config config/ros_generic.json \
  --name valve_01 \
  --out-dir captures/specs/valve_01 \
  --zooms 2.0,5.0,10.0 \
  --register captures/point_registry.json

# 仅传云台角度 (pan, tilt, zoom)，自动按空间指纹命中模板或降级 SLAM 前馈
python3 scripts/auto_aim_by_angle.py \
  --config config/ros_generic.json \
  --pan 24.0 --tilt 6.8 --zoom 10.0 --restore
```

---

## 三、巡检结果判定

ROS 模板请求在结果顶层返回下表字段。Python 接口及命令行抓拍的元数据将同一组字段放在 `outcome` 中。进行视觉纠偏时，最后一帧成功定位且误差在 `tolerance_px` 内，才令 `ok=true`。

| `status` | 含义 |
| --- | --- |
| `aligned` | 图像已采集，目标在最终像素容差内。 |
| `target_not_found` | 图像已采集，最终定位失败。误差为 `null`，原因见 `final_match.reason`。 |
| `out_of_tolerance` | 最终定位有效，误差仍大于阈值。 |
| `captured` | 调用方要求只拍照，或请求走无模板前馈。无模板时 `localized`、`within_tolerance` 为 `null`。 |
| `save_failed` | ROS 节点已采到图像，但所请求的保存失败。`ok` 和 `saved` 为 `false`，`error` 包含写盘错误。 |

需要对准的命令行请求未达标时，仍输出照片与诊断 JSON，进程退出码为 1。

## 四、固定机位误差注入实验（Unitree B2 + Hikmicro 10x 光学变焦）

> 机器狗端仅保留 `/home/unitree/jushi/ptz_visual_servo` 作为独立调试目录，**不做正式部署**，不影响现有导航与巡检流程。

在 `2688×1520`、`10.0x` 变焦下，注入来自真实巡检日志（`captures/nav_log_report.json`，2024 次到达统计：正常到位 `|yaw_err|` P90 = `2.88°`、`|roll|` P90 = `4.63°`、`|pitch|` P90 = `4.69°`）的姿态偏差及模拟未知深度残差，对比结果如下（完整原图、标注图与 2×2 拼图位于 `captures/exp_20261209_113621/`）：

底盘在这组实验中保持静止。A 注入完整角度偏差，B/C/D 直接注入设定的补偿后残差，C/D 再启动视觉纠偏。B 的数值反映设定残差下的像素误差。底盘真实换姿后的前馈收益需要单独测量。

| 实验场景 | A. 完整偏差 | B. 设定残差 | C. 设定残差 + `angle_ibvs` | D. 设定残差 + `point_to_image` |
| :--- | :---: | :---: | :---: | :---: |
| **Scene 1（典型日常偏差）** | 864.4 px (`-1.60°, -1.90°`) | 648.7 px (`+1.20°, -1.20°`) | **39.5 px** (`+0.00°, -0.20°`) | **12.1 px** (`-0.10°, -0.10°`) |
| **Scene 2（大偏差/脱靶出框）** | 1457.1 px (`+2.00°, +3.10°`) | 899.3 px (`-1.80°, +1.40°`) | **43.6 px** (`-0.20°, -0.20°`) | **15.8 px** (`-0.10°, -0.20°`) |

---

## 五、可选 Docker 开发环境（`ros2-dev-workflow`）

内置 ROS 2 Jazzy（`rclpy` / `tf2_ros` / CycloneDDS）+ OpenCV + NumPy + `websockets`，不影响宿主机原生运行：

```bash
# Linux / macOS / WSL2
./scripts/run_dev.sh
./scripts/run_dev.sh python3 -m unittest discover -s tests -v
```

```powershell
# Windows (PowerShell + Docker Desktop)
.\scripts\run_dev.ps1
.\scripts\run_dev.ps1 python3 -m unittest discover -s tests -v
```

支持 VS Code **Reopen in Container**（`.devcontainer/devcontainer.json`）；如需 RViz2 桌面工具，构建时传入 `BASE_IMAGE=osrf/ros:jazzy-desktop`。
