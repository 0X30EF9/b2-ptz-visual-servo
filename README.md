# Generic PTZ Visual Servo (SLAM 6DoF Feedforward + Depth-Free RGB Visual Servoing)

一个**硬件无关、基于标准 ROS2 话题的通用云台视觉伺服框架**，用于解决移动机器人（四足/轮式/履带/无人机地面站）巡检时因底盘运动控制精度不足，导致高倍变焦（10x~25x）相机脱靶的问题。

- **零深度需求**：纯 RGB 旋转云台 IBVS 使用像素误差纠偏，可配合 SLAM 姿态前馈或可选的双视角三角化 3D 定位。最终用巡检图像的实测误差判定是否达到对准阈值。
- **标准 ROS2 话题优先（零专有 `.msg/.srv` 依赖）**：默认仅使用 ROS2 内置消息（`sensor_msgs`、`nav_msgs`、`geometry_msgs`、`std_msgs`），不依赖 `cv_bridge`（纯 NumPy 解码，规避 NumPy 2.x ABI 冲突），可即插即用接入任意 ROS2 机器人与云台。
- **插件化混搭架构**：`PoseProvider` / `ImageProvider` / `PtzActuator` 三层完全解耦，所有厂商 SDK（如海康、宇树 WebSocket、OpenCV RTSP/USB）按需懒加载，可自由混搭。

### 真机与现场实拍效果

| 四足巡检现场：超声波流量计开环 vs 视觉伺服（`4/4 aligned`，`4.1–24.5 px`） | 跨形态泛化：6 轴协作臂球腕 `(J4, J5)` 零改核 RGB IBVS（`3/3`，`2.3–3.4 px`） |
| :---: | :---: |
| <img src="captures/field_20261214/field_flowmeter_before_after.jpg" alt="四足巡检现场超声波流量计开环 vs 视觉伺服实拍对比" width="520" /> | <img src="captures/carm_a3_ibvs/comparison_carm_a3_ibvs.jpg" alt="CVTE CARM A3 球腕虚拟云台跨形态视觉伺服对比" width="310" /> |

---

## 现场巡检可靠性配置（2026-12-14 数据迭代）

核心控制器的 `servo.attitude_mode` 默认 `"full_3d"`、`roll_pitch_gain=1.0`，保持原有姿态前馈行为。未完成 roll/pitch 外参标定的现场建议使用 `"yaw_only"`（tilt 保持示教角）；`slam_mode="yaw_only"` 可直接覆盖模式。`full_3d` 的 `0 < roll_pitch_gain < 1` 缩放两次位姿的 roll/pitch，`<=0` 等同 yaw-only。ROS 无模板前馈同样读取此配置。

末级默认启用 `revert_on_regression=true`：纠偏后失配或误差超过历史最佳值加 `regression_margin_px=15` 时，返回该级已验证的最佳位置，保持目标倍率并重新抓图验证。可选 `max_servo_correction_deg` 限制相对末级起点的累计角度（核心默认 `null`）；报告增加 `regression_reverted` / `guardrail_triggered`，原有 `outcome` 判定保持不变。对于 `182→194 px` 这类 12 px 退化，可将 margin 调至小于 12；默认 15 px 会容忍它。

`MatchTolerances.strict_patrol()` 提供 `(nav_pos_m=0.35, nav_yaw_deg=15, pan_deg=0.5, tilt_deg=0.5, zoom=0.25)`，用于区分相邻巡检视角和倍率。通用 `MatchTolerances()` 默认值保留。注册表使用同目录临时文件、flush/fsync 和 `os.replace` 发布；进程内注册操作串行合并已有条目，失败时保留旧文件与内存状态。

现场接入入口：

```python
from ptz_visual_servo.live_inspection_hook import handle_move_to_angle

handled = handle_move_to_angle(ops, input_data)  # ops.control 为现有 PTZ_Control
if handled is None:
    pass  # 调用方继续执行原有 MoveToAngleTask
```

配置每次调用重新读取：默认项目根目录为模块上两级，先查根目录 `live_hook.json`，不存在时查 [`config/live_hook.json`](config/live_hook.json)。可用 `PTZ_VS_PROJECT_ROOT`、`PTZ_VS_HOOK_CONFIG` 覆盖；相机配置默认 `config/unitree_b2_hikmicro.json`。hook 默认 yaw-only / gain=0、严格指纹、`max_servo_correction_deg=6`，已知点使用当前双掩膜零均值 NCC 和歧义拒绝逻辑；新点仅在导航距离、yaw、roll/pitch 和磁盘空间均通过质量门限后学习，并在模板完整发布后注册。

- 指纹命中后，**仅在 `nav_target_valid=true` 时允许视觉伺服**。缺少目标位姿或距目标超过 `max_target_pose_dist_m`（默认 0.8 米）时按原指令转动，记录 `slam_ff_only`，前馈修正为零，跳过模板匹配和学习。
- **单次移动上限** `move_timeout_cap_sec` 默认 12 秒。调用方传入正数 `timeout` 时，上限取配置值与 `max(8, timeout - 2)` 的较小值。普通移动还受剩余预算限制，安全回退和倍率恢复使用完整上限。
- 随附配置将**末级纠偏次数**设为 `max_iters_final=3`，旧配置省略此项时仍为 2 次。总预算 `max_hook_budget_sec=14` 秒，剩余时间不超过 `min_servo_budget_sec=6` 秒时跳过低倍级。预算耗尽后停止新纠偏，仍验证最后一次移动。在途调用、回退和验证可能超时，由 `budget_exceeded` 标记。诊断抓图默认关闭，开启 `save_before_comparison` 后仅在剩余时间超过预计抓图耗时（`before_capture_estimate_sec` 默认 6 秒）加预留预算时执行。
- **抓图来源** `image_source` 默认 `"ros_service"`。仅 `"auto"` 允许回退，按 `http_snapshot → rtsp → ros_service` 依次尝试，跳过未配置地址的通道。显式选择 HTTP 或 RTSP 时必须提供对应地址。
  - `"http_snapshot"` 直接获取 JPEG（如 ISAPI 路径 `/ISAPI/Streaming/channels/101/picture`），支持 Digest / Basic 认证，不占用 RTSP 会话。`PTZ_VS_SNAPSHOT_URL`、`PTZ_VS_SNAPSHOT_USERNAME`、`PTZ_VS_SNAPSHOT_PASSWORD` 优先于本地 `snapshot_url`、`snapshot_username`、`snapshot_password`。`http_snapshot_timeout_sec` 默认 3 秒。
  - `"rtsp"` 优先读取 `PTZ_VS_RTSP_URL`，其次读取 `rtsp_url`。OpenCV 通过 FFmpeg 连抓 `rtsp_drain_frames` 帧（默认 4），只解码最后一帧。请勿提交任何通道的凭据。
  - `image_source_used` 记录最后一帧的来源（`http_snapshot`、`rtsp` 或 `ros_service`）。发生回退时记录首个失败通道和最终来源，取值为 `http_snapshot_fallback_rtsp`、`http_snapshot_fallback_ros_service` 或 `rtsp_fallback_ros_service`。

### 变焦到位与自动对焦

海康 `PTZ_Control` 的 `wait_arrival=True` 只检查水平和俯仰角。巡检 hook 在倍率变化超过 0.12× 时，每 0.12 秒读取一次实际位置，连续两次角度和倍率均到位（倍率误差 ≤ 0.15×）才开始等待对焦。倍率停滞 1.5 秒且剩余时间超过 0.5 秒时最多补发一次指令。到位与对焦共用单次移动预算，结束后复核倍率。倍率未变时跳过这两项等待，仅保留 0.35 秒云台稳定时间。

- 默认 `focus_settle_mode="adaptive"`。在 `http_snapshot` 或配置了快照地址的 `auto` 模式下，用画面中央 60% 的 Tenengrad 清晰度和灰度帧差判断合焦。检测到对焦动作时，只统计前 0.7 秒触发暂停结束后的稳定帧对，要求连续两次稳定且清晰度至少为峰值的 25%，以容忍扫描时的短暂尖峰。未检测到扫描时，等待至少 1.2 秒且画面有纹理、连续稳定即可结束。首轮匹配直接复用最后一帧，下一次移动前清空缓存。
- 自适应对焦时，每次抓图后等待 `focus_poll_interval_sec`（默认 0.02 秒）再采样。单帧快照失败会清零稳定计数，并在至少 0.15 秒退避后于剩余时间内重试。连续失败达到 `focus_max_grab_errors`（默认 2 次）才退回固定等待，抓图成功即清零连续失败次数。
- 默认图源 `ros_service` 和单独的 RTSP 均不循环抓图。缺少 HTTP 通道或选择 `"fixed"` 时固定等待 1.8 秒。`"off"` 只关闭对焦等待，仍检查变焦到位。自适应等待上限为 2.8 秒，`timeout_cap` 返回最后可用帧，纯色画面也按此处理，不能据此认定已合焦。
- 参数可放在配置顶层或 `zoom_settle` 对象内，顶层优先。独立调用 `PtzRosClient.move_to_position()` 时，传入快速回调 `focus_grab_frame(timeout_sec)` 可启用自适应对焦，`zoom_settle_cfg` 可覆盖默认参数，显式 `settle_sec` 优先。

### 运行记录与离线测试

`summary.jsonl` 记录累计变焦等待时间 `zoom_wait_sec`、对焦等待时间 `focus_wait_sec`、采样帧数 `focus_frames_checked` 和最近一次对焦结果 `focus_reason`。

hook 在 `captures/live_runs/` 保存轮转日志、`summary.jsonl`、可选图片和元数据；模板及索引分别在 `captures/live_specs/`、`captures/live_point_registry.json`。显式 `outcome` 为 `aligned`、`out_of_tolerance`、`target_not_found`、`guardrail_reverted`、`regression_reverted`、`slam_ff_only` 或 `slam_ff_autolearn`。回退标记说明执行过保护动作，实际最终匹配见 `final_match_ok` / `after_err_px`。

离线测试可向 `handle_move_to_angle(..., **dependencies)` 或 `LiveInspectionHook` 注入 `slam_client`、`grab_visible`、`grab_http_snapshot`、`grab_rtsp`、`call_point_to_image`、`move_ptz`、`hook_config_path`、`cam_config_path`、`project_root`，以及 `localizer` / 单调时钟 `clock`。硬件回调签名与模块内对应 helper 相同。硬件失败抛出异常，由调度端记录，避免已经部分执行的动作被盲目重试。

```bash
python scripts/summarize_live_runs.py --jsonl captures/live_runs/summary.jsonl
python scripts/summarize_live_runs.py --jsonl captures/live_runs/summary.jsonl --markdown
```

汇总保留原有 before/after 分位数。`initial_err_px` 优先取 `before_err_px`，缺失时取 `trace` 中末级倍率的首个有效像素误差，再回退到任意倍率的首个有效值。仅当初始和最终误差都有效时才计入改善或退化。导航有效和无效次数分别统计全部记录及视觉伺服子集，缺少标记的旧记录不计入两者。分位数采用标准中位数和最近秩 P90。`fp_score>=0.5` 仅提示人工复核疑似碰撞。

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
| `config/carm_a3_aurora930.json` | 6 轴协作机械臂（CVTE CARM A3 球腕 J4/J5）+ Aurora 930 跨形态验证 | `static` / `rosbridge_compressed` / `carm_wrist` |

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

## 五、真实巡检现场独立实测结果（2026-12-10 → 2026-12-14）

在保持独立测试目录、**不合并进现有巡检与导航流程**的前提下，经 `60fc1d1` 与 `80fa044` 两轮数据驱动迭代后，全量实测指标（`scripts/summarize_live_runs.py` 统计）对比如下（详见 [`docs/field_validation_20261214.md`](docs/field_validation_20261214.md)）：

| 指标 | 2026-12-10 基线（55 次拦截 / 26 次伺服） | 2026-12-14 加固版（91 次拦截 / 48 次伺服） | 改善幅度 |
| :--- | :---: | :---: | :--- |
| 改善 / 反弹次数 | `21` 改善 / `4` 反弹 | **`40` 改善 / `0` 反弹** | 有效匹配 **100% 改善**，反弹归零 |
| 修正后像素误差（中位 / P90） | `44.1 px` / `194.4 px` | **`20.0 px` / `43.2 px`** | 中位 **-54.6%** / P90 **-77.8%**（较初始 `268.4 / 668.6 px` 降 **-92.5% / -93.5%**） |
| 预算饥饿 / 指纹串台 / 护栏触发 | `3` / `2` / `1` | **`0` / `0` / `0`** | 三类异常全部清零 |
| 单点总耗时（中位 / P90） | `12.87 s` / `16.44 s` | **`8.17 s` / `11.87 s`** | 中位耗时 **-36.5%** |

在 17:27 同步新版配置（`max_iters_final=3`、`max_hook_budget_sec=14.0`）后的 17:43 实拍核验中，4 组蓝色表壳数字仪表（超声波流量计 `FIQ`/`FIQT`）**4/4 全部达标 `aligned`**，残差收敛至 **`4.1 ~ 24.5 px`**（12-10 开环时其中 3 组曾出现 LCD 出框或几乎脱靶）：

![四足巡检现场超声波流量计开环 vs 视觉伺服实拍对比](captures/field_20261214/field_flowmeter_before_after.jpg)

---

## 六、跨平台真机泛化验证（6 轴协作机械臂 CVTE CARM A3 + Aurora 930，2026-12-28）

为验证框架在四足云台之外的硬件无关性，新增 [`ptz_visual_servo/adapters/carm_arm_ptz.py`](ptz_visual_servo/adapters/carm_arm_ptz.py) 与 [`config/carm_a3_aurora930.json`](config/carm_a3_aurora930.json)，将 6 轴机械臂正交球腕 `(J4, J5)`（实测跨轴像素串扰 `< 1.5%`）抽象为 2-DoF 虚拟云台，通过 ROSBridge 接入腕部 Aurora 930 RGB（`640×400`，`1.0x` 定焦）。在**零修改核心伺服引擎、零深度输入、且未补偿 ~102 mm 腕部力臂焦距偏差**的前提下，3 组跨象限扰动实测结果如下（详见 [`docs/carm_a3_cross_platform_validation.md`](docs/carm_a3_cross_platform_validation.md)）：

![CVTE CARM A3 球腕虚拟云台跨形态视觉伺服对比](captures/carm_a3_ibvs/comparison_carm_a3_ibvs.jpg)

| 实机扰动场景 | 注入角度偏差 `(pan, tilt)` | A. 开环误差 (SIFT 内点) | B. `angle_ibvs` 最终误差 (SIFT 内点) | 误差降幅 | 伺服步数 | 判定结果 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scene 1（中等偏差）** | `(+8.0°, +6.0°)` | `90.9 px` (`251`) | **`3.4 px`** (`370`) | **`-96.3%`** | `2` | `aligned` |
| **Scene 2（反象限 / 跨 0° 环绕）** | `(-10.0°, -7.0°)` | `122.3 px` (`189`) | **`2.3 px`** (`375`) | **`-98.1%`** | `2` | `aligned` |
| **Scene 3（大偏差非对称）** | `(+13.0°, -8.0°)` | `156.7 px` (`162`) | **`3.3 px`** (`382`) | **`-97.9%`** | `2` | `aligned` |

---

## 七、可选 Docker 开发环境（`ros2-dev-workflow`）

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
