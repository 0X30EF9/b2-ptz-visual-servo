# Unitree B2 PTZ Precision Aiming (SLAM 6DoF Feedforward + Depth-Free RGB Visual Servoing)

独立于现有巡检系统之外的实验与验证工程，用于解决 Unitree B2 巡检任务中**导航控制到位误差导致高倍变焦（10x~25x）拍不到目标**的问题。

> **隔离与安全声明**：
> - 本仓库完全独立运行于 `/home/unitree/jushi/ptz_visual_servo`，**不修改**任何现有导航、能力框架（`skill-Ability-v2.0.0`）、技能库（`skill_library`）或 `hikmicro_ws` 源码与 systemd 服务。
> - SLAM 数据仅以只读方式订阅 `ws://192.168.123.162:18082`，绝不下发机器狗移动指令，并在任何云台动作前强制校验机器狗处于静止/空闲态（`is_arrived == true` 且速度 `<= 0.05`）。
> - 取图使用 `/hikmicro/get_images`（内存 JPEG），不向生产目录 `hikmicro_ws/pictures` 写入图片，不触发生产图片上传/同步链路；所有实验照片与对比图均保存在本目录 `captures/` 下。

---

## 一、导航日志定量诊断（`unitree-nav.log`，2026-12-01 ~ 2026-12-09）

通过 `scripts/analyze_nav_log.py` 统计 2026 年 12 月全部 **2024 次** `MoveToCoordsTask` 到达记录（报告已导出至 `captures/nav_log_report.json`）：

| 指标 | 全量到达（n=2024） | 正常到达 `dist < 0.5m`（n=1873） | 对高倍拍照的影响 |
| :--- | :---: | :---: | :--- |
| 平面位置误差 `pos_err` | 中位 4.2 cm / P90 15.5 cm / P95 151.4 cm | 中位 **4.0 cm** / P90 **9.3 cm** / P95 **12.5 cm** | 3~5 m 距离下对应 1°~2° 指向偏差 |
| 航向角误差 `\|yaw_err\|` | 中位 1.09° / P90 3.68° / P95 33.46° | 中位 **0.98°** / P90 **2.88°** / P95 **3.46°** | **主因之一**：直接导致高倍水平脱靶 |
| 机身横滚 `\|roll\|` | 中位 1.61° / P90 4.73° / Max 17.00° | 中位 **1.56°** / P90 **4.63°** | 机身侧倾耦合图像旋转与指向偏移 |
| 机身俯仰 `\|pitch\|` | 中位 1.55° / P90 4.79° / Max 28.96° | 中位 **1.53°** / P90 **4.69°** | **主因之一**：直接导致高倍垂直脱靶 |
| 高度偏差 `\|dz\|` | 中位 5.5 cm / P90 37.5 cm | 中位 **5.3 cm** / P90 **38.2 cm** | 站姿/坡面差异导致垂直指向偏差 |

另发现两个工程细节：
1. 实测海康云台 1x 视场角为 `54.88° × 32.43°`，2x 为 `31.81° × 18.84°`，10x 垂直半视场角仅约 `~1.9°`，而 `PTZ_Control` 默认到位容差为 `0.5°~1.0°`，建议高倍场景收紧至 `0.15°`（海康 SDK 物理分辨率 `0.1°`）。
2. 海康视频流左上角有大字日期时间 OSD、右下角有 `Camera 01` 水印，纯特征匹配若不做 OSD 区域掩码会被静止水印劫持单应矩阵；本工程在 `ptz_visual_servo/vision.py` 中默认屏蔽 OSD 区域。

---

## 二、核心技术方案（零新增硬件、无需目标深度）

### 1. 第一级：SLAM 6DoF 前馈补偿（`ptz_visual_servo/geometry.py`）
- **无深度 3D 姿态补偿（`attitude_only`）**：利用实时 6DoF 四元数（`x, y, z, q_x, q_y, q_z, q_w`），直接将示教光轴旋转到当前机身系，**无需知道目标深度**即可 100% 消除 `yaw + roll + pitch` 姿态误差。
- **双视角三角测量（`triangulate_rays`）**：如需同时精确补偿 XYZ 平移误差，可在示教阶段让机器狗横移 0.5~1.5 m 对准同一目标两次，利用两条精准 SLAM 光轴射线求公垂线中点，零新增硬件获取目标 3D 地图坐标 $P_{\text{target}}^{\text{map}}$。

### 2. 第二级：纯 RGB 阶梯变焦视觉伺服（`ptz_visual_servo/servo.py`）
- **天生不依赖深度**：纯旋转 2-DoF 云台的像素偏移 $(e_u, e_v)$ 到角增量 $(\Delta\text{pan}, \Delta\text{tilt})$ 仅与当前倍率等效焦距 $f_x(z), f_y(z)$ 及机身 Roll 解耦有关，与目标距离无关。
- **阶梯变焦（`2x → 5x → 10x`）**：先在低倍率用 SLAM 前馈确保目标稳落画面内，通过 OSD 掩码 + SIFT + USAC_MAGSAC 单应矩阵（带 NCC 模板回退）定位目标像素中心并拉回画面中心，再逐级放大精调，天然吸收光学变焦光轴偏移。
- **支持两种闭环驱动后端**：
  - `angle_ibvs`：基于实测焦距查找表 + 机身 Roll 解耦 + 自适应增益，调用 `/hikmicro/ptz/move_to_position`（`0.15°` 容差）。
  - `point_to_image`：直接调用 `hikmicro_ws` 底层已封装的海康 3D 定位服务 `/hikmicro/ptz/point_to_image`（`box=0` 时只精确居中、不改倍率，且免焦距标定）。

---

## 三、实机 10x 高倍对比实验结果

实验目录：`captures/exp_20261209_113621/`
实测目标：现场视野右侧工业阀门管架（`pan=24.0°, tilt=6.8°`，目标高倍 `10.0x`，分辨率 `2688×1520`），注入来自 2026-12-09 真实导航日志的姿态误差 + 未知深度残差：

| 实验场景 | A. 开环基线（现状） | B. 仅 SLAM 6DoF 前馈（无深度） | C. SLAM + RGB 视觉伺服 (`angle_ibvs`) | D. SLAM + RGB 视觉伺服 (`point_to_image`) |
| :--- | :---: | :---: | :---: | :---: |
| **Scene 1（典型日常误差）** | 864.4 px (`-1.60°, -1.90°`) | 648.7 px (`+1.20°, -1.20°`) | **39.5 px** (`+0.00°, -0.20°`) | **12.1 px** (`-0.10°, -0.10°`) |
| **Scene 2（大误差/脱靶出框）** | 1457.1 px (`+2.00°, +3.10°`) | 899.3 px (`-1.80°, +1.40°`) | **43.6 px** (`-0.20°, -0.20°`) | **15.8 px** (`-0.10°, -0.20°`) |

对比拼图：
- `captures/exp_20261209_113621/comparison_scene1_typical_nav_error.jpg`
- `captures/exp_20261209_113621/comparison_scene2_large_nav_error_off_frame.jpg`
- 完整逐帧指标：`captures/exp_20261209_113621/experiment_report.json`

---

## 四、使用方式

```bash
cd /home/unitree/jushi/ptz_visual_servo
source env.sh

# 1. 运行几何/三角化/IBVS 单元测试
python3 -m unittest discover -s tests -v

# 2. 只读分析导航日志误差
python3 scripts/analyze_nav_log.py --since 2026-12-01 --out captures/nav_log_report.json

# 3. 示教某个目标（采多倍率模板 + 记录 SLAM 6DoF 位姿）
python3 scripts/teach_target.py --name valve_01 --out-dir captures/specs/valve_01 --zooms 2.0,5.0,10.0

# 4. 独立运行 SLAM 前馈 + 阶梯视觉伺服并拍照到独立目录
python3 scripts/aim_and_capture.py --spec-dir captures/specs/valve_01 --out-dir captures/manual_test --driver point_to_image --restore

# 5. 复现安全对比实验（自动检查机器狗静止并还原云台）
python3 scripts/run_comparison_exp.py --pan 24.0 --tilt 6.8 --zooms 2.0,5.0,10.0
```
