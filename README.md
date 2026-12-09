# Unitree B2 PTZ Visual Servo (SLAM 6DoF Feedforward + Depth-Free RGB Visual Servoing)

独立研发与实机调试验证仓库，用于解决四足机器狗巡检任务中**导航到位控制精度不足导致高倍光学变焦（10x~25x）拍不到目标**的问题。

> **隔离与调试说明**：
> - 本项目专门存放于本独立 GitHub 仓库，机器狗侧（`/home/unitree/jushi/ptz_visual_servo`）**仅作为独立调试验证目录，不做正式部署**，不注册 systemd 服务，也不修改任何现有导航、能力框架或云台驱动源码。
> - SLAM 位姿仅通过只读 WebSocket 读取，绝不下发机器狗移动指令，并在任何云台测试动作前强制校验机器狗处于静止/空闲态（`is_arrived == true` 且速度 `<= 0.05`）。
> - 图像抓取使用 `/hikmicro/get_images`（内存 JPEG），不向生产图片目录写盘，不触发生产上传/同步链路。

---

## 一、导航日志定量诊断（2026-12-01 ~ 2026-12-09，n=2024）

完整定量分析已导出至 `captures/nav_log_report.json`（由 `scripts/analyze_nav_log.py` 生成）：

| 误差项 | 全量到达（n=2024） | 正常到达 `dist < 0.5m`（n=1873） | 对高倍拍照的影响 |
| :--- | :---: | :---: | :--- |
| 平面位置误差 `pos_err` | 中位 4.2 cm / P90 15.5 cm / P95 151.4 cm | 中位 **4.0 cm** / P90 **9.3 cm** / P95 **12.5 cm** | 3~5 m 距离下引入约 1°~2° 指向偏差 |
| 航向角误差 `\|yaw_err\|` | 中位 1.09° / P90 3.68° / P95 33.46° | 中位 **0.98°** / P90 **2.88°** / P95 **3.46°** | **主因之一**：直接导致高倍水平脱靶 |
| 机身横滚 `\|roll\|` | 中位 1.61° / P90 4.73° / Max 17.00° | 中位 **1.56°** / P90 **4.63°** | 机身侧倾导致图像旋转与指向偏移 |
| 机身俯仰 `\|pitch\|` | 中位 1.55° / P90 4.79° / Max 28.96° | 中位 **1.53°** / P90 **4.69°** | **主因之一**：直接导致高倍垂直脱靶 |
| 高度差 `\|dz\|` | 中位 5.5 cm / P90 37.5 cm | 中位 **5.3 cm** / P90 **38.2 cm** | 站姿/坡面差异引起垂直指向偏差 |

实测硬件关键特性：
1. 海康云台 1x 视场角实测为 `54.88° × 32.43°`，2x 为 `31.81° × 18.84°`，10x 垂直半视场角仅 `~1.9°`，而 SDK 绝对定位物理分辨率达 `0.1°`，高倍场景需将到位容差收紧至 `0.15°`。
2. 海康可见光流左上角有大字日期时间 OSD、右下角有 `Camera 01` 水印，直接做特征匹配会被静止水印劫持单应矩阵；本仓库在 `ptz_visual_servo/vision.py` 中默认启用 OSD 区域掩码。

---

## 二、核心方案（零新增硬件、无需目标深度、无需上游传点位 ID）

### 1. SLAM 6DoF 前馈补偿（`ptz_visual_servo/geometry.py`）
- **无深度 3D 姿态补偿（`attitude_only`）**：利用实时 6DoF 四元数（`x, y, z, q_x, q_y, q_z, q_w`）直接消除 `yaw + roll + pitch` 偏差，无需知道目标距离。
- **双视角三角测量（`triangulate_rays`）**：如需同时精确补偿 XYZ 平移误差，示教期只需在两个不同位姿对准同一目标一次，利用两条精准 SLAM 光轴射线求公垂线中点即可获得目标地图 3D 坐标。

### 2. 纯 RGB 阶梯变焦视觉伺服（`ptz_visual_servo/servo.py` & `vision.py`）
- 纯旋转 2-DoF 云台的像素偏差到云台转角增量**天然不依赖目标深度**。
- 采用 `2x → 5x → 10x` 阶梯变焦，结合 **OSD 掩码 + CLAHE + SIFT + USAC_MAGSAC 单应矩阵（带 NCC 模板回退）** 逐级居中升倍，自然吸收光学变焦光轴偏移。
- 支持两种执行后端：
  - `angle_ibvs`：实测焦距查找表 + 机身 Roll 解耦 + 自适应增益；
  - `point_to_image`：直接调用海康原生 3D 定位服务 `/hikmicro/ptz/point_to_image`（`box=0` 时只居中、不改倍率、免焦距标定）。

### 3. 无点位 ID 场景的「空间指纹点位路由」（`ptz_visual_servo/registry.py`）
当上游巡检系统仅下发 `(pan_cmd, tilt_cmd, zoom_cmd)` 而不下发点位 ID 时：
- 结合 SLAM WebSocket `ctrl_info.targetPose` 组成 6D 空间指纹 `(nav_x, nav_y, nav_yaw_deg, pan_cmd, tilt_cmd, zoom_cmd)` 自动近邻查表：
  - **命中指纹库**：加载该点位真实示教 `ref_slam_pose`（自带地面固有坡度）与多倍率参考图 → 执行 **SLAM 前馈 + 阶梯 RGB 视觉伺服**；
  - **未命中指纹库**：自动平滑降级为 **免模板 SLAM 6DoF 前馈补偿**（对比 `ctrl_info.targetPose` 与 `pos_info.currentPose`），不报错、不阻塞。

---

## 三、10x 实机对比实验结果

完整实拍原图、标注图、2×2 拼图与逐帧指标位于 `captures/exp_20261209_113621/`（目标：工业补水阀管架，`pan=24.0°, tilt=6.8°`，`10.0x`，`2688×1520`）：

| 实验场景 | A. 开环基线（现状） | B. 仅 SLAM 6DoF 前馈（无深度） | C. SLAM + RGB 视觉伺服 (`angle_ibvs`) | D. SLAM + RGB 视觉伺服 (`point_to_image`) |
| :--- | :---: | :---: | :---: | :---: |
| **Scene 1（典型日常误差）** | 864.4 px (`-1.60°, -1.90°`) | 648.7 px (`+1.20°, -1.20°`) | **39.5 px** (`+0.00°, -0.20°`) | **12.1 px** (`-0.10°, -0.10°`) |
| **Scene 2（大误差/脱靶出框）** | 1457.1 px (`+2.00°, +3.10°`) | 899.3 px (`-1.80°, +1.40°`) | **43.6 px** (`-0.20°, -0.20°`) | **15.8 px** (`-0.10°, -0.20°`) |

- 场景 1 拼图：`captures/exp_20261209_113621/comparison_scene1_typical_nav_error.jpg`
- 场景 2 拼图：`captures/exp_20261209_113621/comparison_scene2_large_nav_error_off_frame.jpg`
- 详细指标 JSON：`captures/exp_20261209_113621/experiment_report.json`

---

## 四、调试与验证命令（机器狗调试目录）

```bash
cd /home/unitree/jushi/ptz_visual_servo
source env.sh

# 1. 运行全部单元测试（几何、双视角三角化、IBVS Roll 解耦、空间指纹路由）
python3 -m unittest discover -s tests -v

# 2. 只读分析导航日志
python3 scripts/analyze_nav_log.py --since 2026-12-01 --out captures/nav_log_report.json

# 3. 示教目标（采多倍率模板 + 记 SLAM 6DoF 位姿）
python3 scripts/teach_target.py --name valve_01 --out-dir captures/specs/valve_01 --zooms 2.0,5.0,10.0

# 4. 指定模板执行 SLAM 前馈 + 阶梯视觉伺服
python3 scripts/aim_and_capture.py --spec-dir captures/specs/valve_01 --out-dir captures/manual_test --driver point_to_image --restore

# 5. 无点位 ID 模式：仅输入 (pan, tilt, zoom)，自动按空间指纹查表或降级 SLAM 前馈
python3 scripts/auto_aim_by_angle.py --pan 24.0 --tilt 6.8 --zoom 10.0 --driver point_to_image --restore

# 6. 复现 10x 安全对比实验（自动校验机器狗静止并还原云台）
python3 scripts/run_comparison_exp.py --pan 24.0 --tilt 6.8 --zooms 2.0,5.0,10.0
```
