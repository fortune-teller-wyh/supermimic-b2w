# SuperMimic-B2W

**Differentiable World-Model + BPTT Smooth-Mount Locomotion for the Unitree B2-W Wheeled Quadruped**  
*基于可微世界模型与 BPTT 的宇树 B2-W 轮足机器人高平顺载台运动控制（无 PPO / 无 Teacher / 无动捕）*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`supermimic-b2w` ports the SuperMimic differentiable world-model + 16-step BPTT control architecture to the **Unitree B2-W** (~82.4 kg heavy-duty four-wheeled quadruped) on **Isaac Sim 5.1 + Isaac Lab 2.3**, paired with a zero-PyTorch **MuJoCo + ONNX Runtime** cross-engine Sim2Sim verifier and hardware-ready `OnnxPolicyRunner`.

Unlike generic velocity-tracking controllers, Stage 1 trains a **91-point LiDAR elevation-scan** bare-robot locomotion policy explicitly minimizing 3-axis linear acceleration, angular pitch/roll acceleration, and jerk at the **future Kinova Gen3 manipulator mounting point** $r_{\text{mount}} = [0.1635,\; 0.0,\; 0.1198]^T\text{ m}$ (in `base_link` frame), producing a smooth low-pass vertical trajectory over 5–10 cm thresholds, oblique curbs, gravel, speed bumps, and asymmetric moguls.

---

## v8PRO · 500 Hz Real2Sim 真机适配与轮腿平滑控制（最新）

`v8PRO` 是针对宇树 B2-W 真机 500 Hz 底层控制环（腿部 `Kp=1000 / Kd=10`、轮毂速度 PD `Kp=0 / Kd=10`、实测轮毂静摩擦与重心偏置）进行全栈代码与模型审计后推出的最新实机适配版本，一次性修复了 10 项核心缺陷：

- **消除低速静摩擦拖尾与直行 3.56 Hz 小碎步**：在 500 Hz Real2Sim 22 场景 × 4 工况基准中实现 **88/88 全通过（0 失败）**；低速直行速度跟踪比 `0.871 → 0.985`、速度误差 RMSE `0.0804 → 0.0054 m/s`（**14.9× 改善**），小腿抖动峰峰值 `0.1549 → 0.0220 rad`（**7.0× 更平顺**），四轮同时接地率 `94.98% → 100.0%`。
- **全速域双向预测与原地转向闭环**：重训 500 Hz `kd=10` 延迟前瞻头 `ForecastV8`、双向低速 `PredictV8`/`HeightV8` 与低速/倒车航向补偿器；发送端新增 `PivotScheduler`（`--pivot-mode auto`），`skid_turn_wz_rmse` 由 `0.3492 → 0.0545 rad/s`（**6.4×**），`turn_tilt_max` 由 `5.62° → 2.74°`，且在 15 个 Pivot + 复杂地形 500 Hz Real2Sim 场景 **15/15 全通过**。
- **高平顺真机 500 Hz Plan-A 交接与安全硬化**：统一 `monotonic_ns` 时钟、零 `pickle` 500 Hz 编码、双向轮速平滑斜坡、默认 `--wheel-kd 10.0` / `--teleop-vy 0.0`、以及 `run_safe_return` 实时倾角监控；Plan-A 站立交接峰值力矩跳变仅 **`0.351 N·m`**（RC6 为 `1.69 N·m`），CPU ONNX Runtime 单步延迟仅 **`0.119 ms` p50**。

![B2-W v8PRO vs V5 RC6 500 Hz Real2Sim 对比曲线](b2w_v8pro/results/v8pro_vs_rc6_curves.png)

[观看或下载演示视频](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v8PRO/B2W-v8PRO-Real2Sim.mp4) · [下载 ONNX 权重 (`v8pro.onnx`)](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v8PRO/v8pro.onnx) · [500 Hz 现场部署包](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v8PRO/B2W-v8PRO-Field-Deploy-500Hz.zip) · [v8PRO 详细文档与上机指南](b2w_v8pro/README.md) · [Real2Sim 逐项结果](b2w_v8pro/results/real2sim_v8pro_vs_rc6.json)

## V4.4 · 平地行进间转向与背部稳定性

V4.4 将内外侧步长差、轮速差和预测补偿结合，用于平地前进中的转向。当前仅完成仿真验证，未做实机测试。

在 MuJoCo 平地仿真中，前进速度指令为 0.8 m/s，10 档半径覆盖 0.8–20 m，每档各测一次左转和右转。20 条圆弧的轨迹误差 RMS 平均为 **1.08 cm**，背部测点垂直位移峰峰值平均为 **1.90 mm**，垂直 Jerk RMS 平均为 **3.49 m/s³**。

[观看或下载演示视频](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v4.4.0/B2W-V4.4-Jerk.mp4) · [完整复现包](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v4.4.0/B2W-V4.4-Jerk-code.zip) · [复现指南](b2w_v44/README.md) · [逐项结果](verified/main.json)

## Stage 1 V4 · 轮腿协同控制与背部稳定性

[复现指南](b2w_v4/README.md) · [地形实测对比](b2w_v4/results/terrain.md) · [60 秒演示](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v4.0.0/B2W-V4-60s.mp4) · [完整视频](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v4.0.0/B2W-V4.mp4) · [ONNX 权重](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v4.0.0/ckpt_000400.onnx)

V4 combines the 91-point driving policy with terrain-aware wheel alignment and a separate diagonal pivot gait. It passed all 16 MuJoCo scenarios under each of two conditions. With a 30% higher forward speed command, all 12 terrain runs passed. The mean of the per-run speeds rose from 0.621 to 0.802 m/s. Mean vertical acceleration RMS at the back mount rose from 0.234 to 0.292 m/s². The videos show real-time simulation and one unchanged 360° pivot. Hardware and payload tests remain open.

## 1. Official B2-W URDF & MJCF Physical Audit

Every asset in [`assets/`](assets/) is audited directly against official [`unitreerobotics/unitree_ros`](https://github.com/unitreerobotics/unitree_ros) (`b2w_description`) and [`unitreerobotics/unitree_mujoco`](https://github.com/unitreerobotics/unitree_mujoco) (`unitree_robots/b2w`) with four critical Sim2Sim / Sim2Real fixes:

1. **Fixed Official MJCF Wheel Offset Bug**: Upstream `unitree_mujoco/b2w.xml` placed all four wheel collision geoms at `pos="0 -0.045816 0"` (inward on left legs, outward on right legs). Our [`assets/b2w_mjcf/b2w.xml`](assets/b2w_mjcf/b2w.xml) enforces exact left/right symmetry: `pos="0 +0.04582 0"` on `FL`/`RL` and `pos="0 -0.04582 0"` on `FR`/`RR`.
2. **Unified 82.42 kg Cross-Engine Mass & Inertia**: `b2w_description.urdf`, `b2w_primitive.urdf`, `b2w.xml`, and `b2w_primitive.xml` share exact link masses (`82.419857 kg`, URDF↔MJCF total delta `4.22e-12 kg`), parallel-axis merged torso inertia (`base_link + head_Link + tail_link = 40.0895 kg`), eigendecomposed principal inertias, and canonical joint names (`{FL,FR,RL,RR}_{hip,thigh,calf,foot}_joint`).
3. **Smooth Cylindrical Wheel Colliders & Symmetric Thighs**: Faceted `.dae`/`.STL` wheel collision meshes cause high-frequency `8–25 Hz` rolling chatter in PhysX and MuJoCo; all four wheels use exact smooth cylinders (`radius = 0.1129 m`, `width = 0.050 m`), and the minor `FL_thigh` upstream collision asymmetry is aligned with `FR`/`RL`/`RR`. Heavy visual meshes (including the 71 MB `base_link.dae`) are excluded from git and populated via [`assets/fetch_official_meshes.py`](assets/fetch_official_meshes.py) (which automatically detects and symlinks/copies locally cached URDF `.dae` meshes such as `robot_lab`'s `b2w_description/meshes` or `B2W_URDF_MESH_CACHE`, falling back to HTTPS sparse clones with SHA-256 verification); headless training and MuJoCo Sim2Sim automatically fall back to clean primitive visuals (`b2w_primitive.urdf` / `b2w_primitive.xml`) when meshes are not yet downloaded.
4. **Actuator Envelopes & Onboard Sensor Extrinsics** (`base_link` frame, `armature = 0.0`, light bearing friction `0.02` leg / `0.01` wheel):

| Component / Sensor | Specification / Extrinsics (`base_link` frame) |
| :--- | :--- |
| **Hip (`*_hip_joint`)** | `DCMotor`: `Kp = 180`, `Kd = 4.5`, `±200 Nm`, `23 rad/s`, `scale = 0.12 rad` |
| **Thigh (`*_thigh_joint`)** | `DCMotor`: `Kp = 115`, `Kd = 3.0`, `±200 Nm`, `23 rad/s`, `scale = 0.38 rad` |
| **Calf (`*_calf_joint`)** | `DCMotor`: `Kp = 115`, `Kd = 3.0`, `±320 Nm`, `14 rad/s`, `scale = 0.38 rad` |
| **Wheel (`*_foot_joint`)** | Velocity PD: `Kd = 1.0`, `±20 Nm`, `50 rad/s`, `scale = 12.0 rad/s`, `R = 0.1129 m` |
| **Kinova Gen3 Mount Ref (`r_mount`)** | `(0.1635, 0.0, 0.1198) m` — active-suspension stabilization target |
| **32-Line 3D LiDAR (`lidar`)** | `(0.34218, 0.0, 0.17851) m` — primary local elevation mapping |
| **Front / Rear Intel D435i** | Front `(0.42161, 0.025, 0.061851) m` / Rear `(-0.42244, -0.025, 0.038026) m` |
| **Onboard IMU (`imu`)** | `(0.0, -0.02341, 0.04927) m` |

---

## 2. Architecture Highlights

- **Asymmetric World-Model, 91-Point Wheel-Aligned LiDAR Scan & Feedforward Step-Over**:
  - **13×7 Wheel-Aligned Elevation Grid (`TERRAIN_DIM = 91`)**: `x ∈ [-0.72, +1.30] m` (dense `12–14 cm` spacing in the front takeoff zone) × `y ∈ [-0.64, +0.64] m` with `y = ±0.24 m` aligned directly with B2-W wheel tracks, clipped to `±0.50 m`, `sigma_smooth = 0.95 m`.
  - **Agile Compliant Suspension & Feedforward 14 cm Step-Over (`obs_dim = 52`)**: Compliant PD (`Kp = 115, Kd = 3.0`), aligned stance (`thigh = 0.88, calf = -1.66`, `z_touch = 0.5847 m`, `z_stand = 0.55 m`, `z_reset = 0.595 m`), feedforward high-threshold lift guidance (`r_step_over` strictly 0 on 5–6 cm low thresholds, active on 12–15 cm steep thresholds > `R_wheel = 11.29 cm`), full L/R symmetry relaxation on split-level gravel, and 2-dim pivot-gated gait clock + wheelbase guard (`[0.54, 0.72] m`).
  - **Wheelbase during threshold crossing**: The obstacle gate relaxes only the affected side. Compression by more than 6 cm and 12 cm below `--wb_min` adds two quadratic costs that remain active over obstacles. The V3.2 wheelbase trial used `--wb_min 0.54 --wb_max 0.72 --w_wheelbase -360 --w_pivot_pair 0` when fine-tuning V3.1. Check `min_wheelbase_m` across all five clips and `motion.all_wheels_past_last_edge` on both threshold lanes.
  - **Asymmetric Privileged Supervision**: `WorldModel(use_prev_action=True)` and `Critic` (with `gait_phase(2)`) receive clean ground-truth `relief_true` + 10-dim privileged physics context `ξ`; `Policy` receives degraded `scan_obs` simulated with per-episode `(xy_drift, yaw_drift, z_bias)`, low-rate ZOH update period (`12.5–50 Hz`), perception latency (`0–60 ms`), Gaussian height noise, outlier spikes, and random point/patch dropout.
  - **Dedicated Scan Encoder**: `Policy` compresses the 91-dim scan through a `RunningNorm` + LayerNorm/ELU `scan_enc` MLP (`91 → 256 → 128 → 64`) before fusing with the 8-frame proprioceptive history and 10-frame lookahead goal; exports cleanly to standalone ONNX (`obs_hist`, `goal`, `scan` → `action`).
- **10-Dim Contact, Inertial & Actuator Domain Randomization (`XI_DIM = 10`)**:
  - Friction `μ ∈ [0.35, 1.15]` (`combine_mode="min"`), Hunt-Crossley contact restitution `e ∈ [0.0, 0.15]`, base payload `Δm ∈ [-8.0, +12.0] kg` with proportional inertia scaling, 3-axis CoM offset (`±6/5/4 cm`), `kp/kd` scaling (`[0.85, 1.15]` / `[0.80, 1.20]`), joint friction scaling (`[0.5, 2.0]`), sub-step control latency (`0–20 ms`), constant sensor zero-biases, planar velocity pushes (`±0.40 m/s`), and ZOH joystick lookahead (`const_goal_frac = 0.30`).
- **Rich Terrains & Multi-Suite Validation**:
  - **Training (`mixed_b2w` V3)**: 72×72 m (`0.03 m` resolution), 5×5 C¹-blended tiles spanning `flat` (5), `low_thresholds_bumps` (4), spatial-curriculum `10 → 15 cm` `high_thresholds` (4), `split_level_gravel` (4), `potholes_blocks` (3), `asym_moguls_waves` (3), and `ramps_gravel` (2), with terrain-aware command matching.
  - **Core 5-Scenario Benchmark (`eval_b2w`, `0.03 m` res)**: `flat_fwd_bwd`, `low_threshold` (5–6 cm), `high_threshold` (2× 14 cm steep > `R_wheel`), `asym_gravel` (alternating 8 cm L/R split-level shelves + 2.8 cm gravel), and `pivot_360` (flat 360° in-place turn).
  - **Out-of-Distribution Diversity (`playground_diversity`, 5 lanes)** & **Flat Regression (`flat`, 5 dynamic clips)**: low steps up/down, 9° gravel ramp, discrete stepping bumps, double oblique curbs, and compound waves+bumps.
- **Cross-Engine 14-Condition MuJoCo + ONNX Runtime Sim2Sim Benchmark (`tools/sim2sim_mujoco.py`)**:
  - Zero PyTorch / zero Isaac Sim dependencies; 400 Hz `implicitfast` elliptic-cone physics (`SIM_DT = 0.0025`, 8 substeps per 50 Hz step), exact 1:1 `<hfield>` raycast parity, DCMotor torque-speed envelope, and a NumPy LiDAR elevation-map simulator.
  - Stress-tests **14 conditions**: `nominal`, `realistic_lidar`, `const_goal`, `delay_10ms`, `delay_20ms`, `low_friction` (`μ=0.35`), `soft_contact_gravel` (compliant Kelvin-Voigt ground `solref="0.04 0.85"`), `bouncy_hard_contact` (`solref="0.008 0.55"`), `payload_10kg`, `sensor_bias`, `push_disturb`, `lidar_severe_dropout` (25% blind spots + 80 ms lag + 5 cm drift), `raw_stiction`, and `combined_real`, plus `flat` and `playground_diversity`.
  - Generates `eval_curves.png` featuring **arm-mount `z_mount(t)` vs low-pass smooth reference**, `vx` tracking & velocity smoothness, `a_mount_z(t)` + 3-band PSD (`<2 / 2–8 / 8–25 Hz`), body tilt, and hip deviation, along with headless MP4, keyframes, and interactive `--mode viewer`.

---

## 3. Repository Layout

```text
supermimic-b2w/
├── b2w_v8pro/              # v8PRO 500 Hz Real2Sim teacher, training, benchmark & hardened deploy_500hz stack
├── b2w_v44/                # V4.4 flat turning controller & reproduction scripts
├── b2w_v4/                 # V4 controller, scenarios, replay and measured results
├── assets/
│   ├── b2w_urdf/               # Official-aligned b2w_description.urdf & b2w_primitive.urdf
│   ├── b2w_mjcf/               # Official-aligned symmetric b2w.xml & b2w_primitive.xml
│   ├── fetch_official_meshes.py# Sparse-clone downloader for Unitree visual .dae/.obj/.STL meshes
│   └── README.md               # Asset audit notes, checksums & BSD attribution
├── supermimic_b2w/
│   ├── rotations.py            # Batched SO(3) math (wxyz quat, so3_exp/log, yaw_mat, 6D rot)
│   ├── spec.py                 # Official B2-W RobotSpec, actuator limits, FK geometry & sensor extrinsics
│   ├── terrain.py              # Unified HeightfieldTerrain, 11x7 scan, ScanNoiseCfg, mixed_b2w/eval_b2w/playground
│   ├── command.py              # Smooth CommandLib + centripetal acc_ref + B2-W/flat/playground eval suites
│   ├── mdp.py                  # Analytic differentiable MDP (arm-mount accel/ang-accel/jerk, 4-wheel FK, XI_DIM=10)
│   ├── networks.py             # WorldModel, Policy(scan_enc + RunningNorm), Critic, load_warmstart
│   ├── buffer.py               # GPU ReplayBuffer (privileged relief + degraded scan_obs) & RareWindowArchive
│   ├── env.py                  # Isaac Lab 2.3 B2WSim (UrdfFileCfg, 10-dim DR, asymmetric LiDAR scan buffer)
│   └── train.py                # SuperMimic Alg. A.1 training loop (default: 91-pt LiDAR Scan + DR)
└── tools/
    ├── selftest_cpu.py         # Dual-mode CPU verifier (stdlib+NumPy locally; full PyTorch BPTT/ONNX on server)
    ├── calibrate.py            # Isaac Lab B2-W geometry, mass, standing height, hip sag & scan check
    ├── eval_video.py           # Isaac Lab eval_b2w / flat / playground_diversity curves, keyframes & MP4
    ├── diag_sim2real.py        # Isaac Lab 12-condition Sim2Real + LiDAR degradation stress & WM parity diagnostic
    ├── export_onnx.py          # Standalone Policy -> ONNX (obs_hist, goal, scan) + deployment JSON metadata
    ├── sim2sim_mujoco.py       # Zero-PyTorch MuJoCo + ONNX Runtime 14-condition Sim2Sim & hardware OnnxPolicyRunner
    ├── compare_runs.py         # Multi-run Markdown/JSON/bar-chart/PSD/stress comparator (Isaac Lab & MuJoCo)
    ├── run_b2w_scan.sh         # End-to-end remote Linux server pipeline (fetch -> train -> eval -> ONNX -> MuJoCo)
    └── isaac-vkclamp/          # Vulkan implicit layer fixing Isaac Sim 5.1 headless RTX on NVIDIA Driver 595+
```

---

## 4. Remote Linux Server Quick Start

Requires a split **two-venv** setup (zero external dependency on `robot_lab`):
- **Isaac Lab venv (`env_isaaclab`)**: Python 3.11, PyTorch 2.7+cu128, **Isaac Sim 5.1 + Isaac Lab 2.3**, `onnx`, `onnxruntime` (for export parity), `trimesh`, `scipy`, `imageio[ffmpeg]` (used for training, `calibrate.py`, `eval_video.py`, `diag_sim2real.py`, `export_onnx.py`).
- **MuJoCo + ONNX Runtime venv (`venv_mujoco`)**: Python 3.11, `mujoco`, `onnxruntime`, `numpy`, `scipy`, `matplotlib`, `PIL`, `imageio[ffmpeg]` — **zero PyTorch / zero Isaac Sim** (used for `sim2sim_mujoco.py` and `compare_runs.py`; set `MUJOCO_GL=egl` for headless Linux rendering).

[`tools/run_b2w_scan.sh`](tools/run_b2w_scan.sh) automatically detects both venvs (`ISAAC_PYTHON`, `MUJOCO_PYTHON`), configures `MUJOCO_GL=egl`, `OMNI_KIT_ACCEPT_EULA=YES`, and RTX 5090 Vulkan clamp env vars, and reuses locally cached B2-W URDF meshes if available:

```bash
# 0. Clone repository (HTTPS works directly on headless servers without SSH keys)
git clone https://github.com/fortune-teller-wyh/supermimic-b2w.git
cd supermimic-b2w

# 1. Populate official Unitree B2-W visual meshes:
#    Auto-detects & symlinks locally cached URDF .dae meshes (e.g. robot_lab/b2w_description/meshes
#    or $B2W_URDF_MESH_CACHE), and fetches missing MJCF/URDF meshes via HTTPS sparse clone.
#    (Optional: primitive URDF/MJCF fallbacks work out of the box if skipped.)
python assets/fetch_official_meshes.py --symlink

# 2. Pure-CPU self-test (syntax, URDF/MJCF 82.42 kg & symmetry audit, FK, terrain parity, BPTT & ONNX smoke)
python tools/selftest_cpu.py

# 3. Isaac Sim B2-W geometry, standing height, hip sag & 11x7 scan-grid sanity check
python tools/calibrate.py --headless --num_envs 16

# 4. End-to-end 9-step B2-W LiDAR-Scan pipeline (auto-selects env_isaaclab & venv_mujoco):
#    fetch/symlink -> selftest -> calibrate -> train (7k iters, 1024 envs) ->
#    eval (eval_b2w realistic & clean + flat + playground) -> 12-cond Isaac stress ->
#    ONNX export -> 14-cond MuJoCo Sim2Sim (MUJOCO_GL=egl) -> cross-engine compare
bash tools/run_b2w_scan.sh
```

### V3.4 wheel alignment

Use the V3.3 commands below with both `--pivot_control --wheel_align` and a fresh output directory. The recommended simulation setup still uses the V3.2 wheelbase checkpoint at iteration 400. Both options default to off. In a custom loop use `OnnxPolicyRunner(path, wheel_align=True)`, call `reset()` between maneuvers, supply a current scan at every step, and use `start_pivot()` for an in-place turn.

On flat ground the wrapper averages the original policy action with the action from a reflected observation, mapped back to the physical joints. It stores the applied action in the observation history. Each aligned step can require two policy evaluations. The wrapper reduces this blend during steering and on uneven scans. At 50 Hz, a sustained height change above 8 cm in the row or column medians releases alignment within 140 ms. Pivot control takes priority. The ONNX file alone does not include either wrapper.

Each clip reports `wheel_alignment.front` and `wheel_alignment.rear` with mean and maximum absolute longitudinal mismatch in meters and the fraction within 2 cm. Use the flat forward/reverse clip to check alignment, including stops. On obstacles, check the final position of all four wheels and minimum wheelbase separately.

The training option `--w_wheel_align` weights the sum of the front and rear squared offsets in body coordinates. It defaults to zero for existing recipes. The V3.4 trial used `--w_wheel_align -60 --w_wheelbase -360 --w_pivot_pair 0`. Uneven ground, turns and obstacles relax the alignment cost. The trial checkpoints did not meet the 2 cm target on their own.

### V3.3 in-place turns with the V3.2 wheelbase checkpoint

Both evaluators accept `--pivot_control` for the named in-place turn clips on `eval_b2w`. It is off by default. The Python wrapper mirrors positive turns into the policy's better-performing negative direction, corrects yaw and limits forward or backward correction to 0.075 m/s. The ONNX file alone contains only the policy. Simulation supplies yaw and planar position directly, even with realistic LiDAR enabled.

```bash
# From the project root, using the Isaac Lab environment for the first command
model=logs/b2w_scan_v32_wheelbase/strong/ckpt_000400
python tools/eval_video.py --headless --terrain eval_b2w --scan_mode realistic --seed 42 \
  --ckpt "$model.pt" --video 0 --pivot_control --out_dir eval_v33_isaac
../venv_mujoco/bin/python tools/sim2sim_mujoco.py --mode single --terrain eval_b2w --seed 0 \
  --onnx "$model.onnx" --video 0 --pivot_control --out_dir eval_v33_mujoco
```

Add `--pivot_checks` with a separate output directory to replace the five main scenarios with −360°, +90° and +180° then −180° after a stop. Omit `--pivot_control` for a matched baseline. Compare `motion.heading_error_deg` and `motion.max_drift_m` against the original commands. For the reversal, also check `motion.before_reverse_error_deg` to verify the first half. In a custom ONNX loop, call `runner.start_pivot()` after reset, supply `heading`, `xy` and `phase_commands` at each step, and call `runner.reset()` before a new maneuver.

### Individual Evaluation, Export, MuJoCo Sim2Sim & Comparison Commands

```bash
# --- Isaac Lab venv (`env_isaaclab`) ---
# Evaluate in Isaac Lab with realistic LiDAR degradation + headless MP4
python tools/eval_video.py --headless --enable_cameras --terrain eval_b2w --scan_mode realistic \
  --video 1 --ckpt logs/b2w_scan_v1/ckpt_007000.pt --out_dir eval_b2w_scan_v1

# Run 12-condition Isaac Sim2Real & LiDAR stress diagnostic
python tools/diag_sim2real.py --headless --terrain eval_b2w \
  --ckpt logs/b2w_scan_v1/ckpt_007000.pt --out_json eval_b2w_scan_v1/diag_sim2real.json

# Export standalone ONNX + deployment JSON metadata (includes 11x7 scan offsets & actuator limits)
python tools/export_onnx.py --ckpt logs/b2w_scan_v1/ckpt_007000.pt

# --- MuJoCo + ONNX Runtime venv (`venv_mujoco`, zero PyTorch / zero Isaac Sim) ---
# Run 14-condition Sim2Sim + flat + playground_diversity benchmark (headless EGL rendering)
MUJOCO_GL=egl python tools/sim2sim_mujoco.py --onnx logs/b2w_scan_v1/ckpt_007000.onnx \
  --mode full_bench --video 1 --out_dir eval_b2w_scan_v1_mujoco

# Launch interactive 3D MuJoCo viewer on desktop (e.g., lane 1 = 5-10 cm thresholds)
python tools/sim2sim_mujoco.py --onnx logs/b2w_scan_v1/ckpt_007000.onnx \
  --mode viewer --terrain eval_b2w --scenario 1

# Compare Isaac Lab vs MuJoCo Sim2Sim runs (Markdown tables + bar/PSD/stress charts, zero cv2 required)
python tools/compare_runs.py \
  --runs Isaac_Realistic=eval_b2w_scan_v1 Isaac_Clean=eval_b2w_scan_v1_clean MuJoCo=eval_b2w_scan_v1_mujoco \
  --out_dir eval_b2w_scan_v1_compare
```

> **RTX 5090 + NVIDIA Driver 595+ Headless Rendering**: If Isaac Sim 5.1 headless camera capture crashes on Driver 595+, install the included Vulkan implicit layer in [`tools/isaac-vkclamp/`](tools/isaac-vkclamp/) (`bash tools/isaac-vkclamp/install_clamp_layer.sh`).

### Onboard Hardware Reuse (`OnnxPolicyRunner`)

[`tools/sim2sim_mujoco.py`](tools/sim2sim_mujoco.py) exports a simulator-agnostic `OnnxPolicyRunner` depending only on `numpy` and `onnxruntime`, ready to drop into an onboard Unitree B2-W **Jetson Orin NX / SDK2** 50 Hz loop:

```python
from tools.sim2sim_mujoco import OnnxPolicyRunner

runner = OnnxPolicyRunner("ckpt_007000.onnx")  # loads matching .json (scan grid, spec, default_q)
runner.reset()
# Each 50 Hz tick: scan is (91,) heading-frame elevation relative to ground under base (from local elevation map)
# phase_commands contains the current and next command. The goal starts at the next frame.
action, q_leg_tgt, v_wheel_tgt = runner.infer(
    q_leg, qd_leg, qd_wheel, w_b, g_b, goal, scan=scan, phase_commands=phase_commands
)
```

---

## 5. Stage 1 V3.1 Quantitative Results (`b2w_scan_v31`)

Trained on a single RTX 5090 (`7,000` iters `b2w_scan_v3` + `2,000`-iter warm-start polish `b2w_scan_v31`, `1024` envs, `mixed_b2w` V3, `scan_dim = 91`, `obs_dim = 52`, `xi_dim = 10`, `z_stand = 0.55 m`, `z_reset = 0.595 m`, `KP_THIGH/CALF = 115 / 3.0`, `ACTION_SCALE_LEG = 0.38`, `delay_substeps_max = 4` (`0–20 ms`), `--compile 1 --amp bf16`). Stage 1 **V3.1** achieves **100.0% survival** across every Isaac Lab 2.3 and zero-shot MuJoCo 4.1 + ONNX Runtime suite and stress condition, with **true leg lifting over 14 cm high thresholds** (`> R_wheel = 11.29 cm`), **16.1° independent L/R leg decoupling** on 8 cm split-level gravel, and **best-ever unseen OOD smoothness** (`playground_diversity az = 0.207 m/s²`):

- **Cross-Engine Physics Parity**: PhysX total mass `82.420 kg` (`0.000 kg` URDF delta), FK wheel-axle error `0.0 mm` (`z_touch = 0.5847 m`), MuJoCo `<hfield>` raycast parity `5.40e-08 m`.
- **CPU Inference Speed**: Standalone ONNX runs at **`0.066 ms/step`** mean on CPU (zero PyTorch / zero Isaac Sim).

### 5.1 Core 5-Scenario `eval_b2w` — Isaac Lab 2.3 (Realistic LiDAR) vs Zero-Shot MuJoCo 4.1

| Scenario | Isaac Lab 2.3 (Realistic LiDAR) | Zero-Shot MuJoCo 4.1 (ONNX) | Key Capability Highlight |
| :--- | :--- | :--- | :--- |
| **`flat_fwd_bwd`** | `100%`, `vx=0.018`, `wz=0.012`, `tilt=0.89°`, `az=0.177 (st=0.062)`, `hip=0.80°` | `100%`, `vx=0.020`, `wz=0.004`, `tilt=1.03°`, `az=0.124 (st=0.057)`, `hip=0.83°` | Crisp fwd/rev tracking, ultra-level `0.057 m/s²` |
| **`low_threshold` (5–6 cm)** | `100%`, `vx=0.033`, `tilt=1.47°`, `az=0.295 (st=0.259)`, `x_end=8.09m` | `100%`, `vx=0.044`, `tilt=1.18°`, `az=0.279 (st=0.261)`, `x_end=8.20m` | Smooth compliant rolling suspension |
| **`high_threshold` (2× 14 cm)** | **`100%`**, **`ht_lift=13.61cm`**, **`x_end=6.36m`**, `tilt=1.82°`, `az=0.388` | **`100%`**, **`ht_lift=13.65cm`**, **`x_end=6.29m`**, `tilt=1.97°`, `az=0.379` | **True leg lifting over both 14 cm thresholds (`> R_wheel`)** |
| **`asym_gravel` (8 cm split)** | **`100%`**, **`asym_deg=15.92°`**, **`tilt=1.51°`**, `az=0.193 (st=0.122)`, `vx=0.031` | **`100%`**, **`asym_deg=16.11°`**, **`tilt=1.75°`**, **`az=0.152 (st=0.105)`**, `vx=0.026` | **Independent L/R leg decoupling, level arm mount** |
| **`pivot_360` (flat 360°)** | `100%`, `vx=0.045`, **`tilt=0.74°`**, `yaw=271.6°`, `wb=0.46..0.66m` | `100%`, `vx=0.016`, **`tilt=0.60°`**, `yaw=311.8°`, `piv_lift=0.91cm`, `wb=0.47..0.66m` | Ultra-flat upright in-place pivot (`tilt=0.60°`) |
| **`_overall` (`eval_b2w`)** | **`100%`**, `vx=0.042`, `wz=0.070`, `z_err=2.00cm`, **`tilt=1.29°`**, `az=0.267 (st=0.209)` | **`100%`**, **`vx=0.040`**, **`wz=0.046`**, `z_err=2.16cm`, **`tilt=1.30°`**, `az=0.238 (st=0.206)` | Tight cross-engine parity (`tilt 1.29° vs 1.30°`) |

### 5.2 V3.1 Visual Verification Keyframes (Zero-Shot MuJoCo `eval_b2w`)

| 14 cm High-Threshold Leg Lift (`13.65 cm`) | 8 cm Split-Level Gravel (`16.1°` L/R Decoupling) | Flat 360° Pivot (`tilt = 0.60°`) |
| :---: | :---: | :---: |
| ![V3.1 14cm High Threshold Lift](eval_b2w_scan_v31_mujoco/frames/high_threshold_lift.jpg) | ![V3.1 Split-Level Gravel](eval_b2w_scan_v31_mujoco/frames/asym_gravel_level.jpg) | ![V3.1 Pivot 360](eval_b2w_scan_v31_mujoco/frames/pivot_360_step.jpg) |

### 5.3 Overall Multi-Suite Performance (Isaac Lab 2.3 & Zero-Shot MuJoCo 4.1)

| Benchmark | Engine | Survival | `vx_rmse` (m/s) | `wz_rmse` (rad/s) | `z_mount` smooth RMSE (cm) | `tilt_rms` (deg) | **`a_mount_z_rms` (steady)** (m/s²) | `a_mount_p95` (m/s²) | PSD `<2 / 2–8 / 8–25 Hz` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`eval_b2w` (5 scenarios, realistic LiDAR)** | **Isaac Lab 2.3** | **100%** | `0.042` | `0.070` | `2.00` | `1.29°` | **`0.267 (0.209)`** | `0.93` | `0.193 / 0.127 / 0.132` |
| **`eval_b2w` (5 scenarios, nominal)** | **MuJoCo 4.1 (ONNX)** | **100%** | `0.040` | `0.046` | `2.16` | `1.30°` | **`0.238 (0.206)`** | `0.93` | `0.172 / 0.105 / 0.124` |
| **`flat` (5 dynamic clips)** | **MuJoCo 4.1 (ONNX)** | **100%** | `0.035` | `0.061` | `1.78` | `1.24°` | **`0.203 (0.159)`** | `1.27` | `0.136 / 0.094 / 0.115` |
| **`playground_diversity` (5 unseen OOD)** | **MuJoCo 4.1 (ONNX)** | **100%** | `0.040` | `0.040` | `2.11` | `1.56°` | **`0.207 (0.173)`** | `0.78` | `0.153 / 0.091 / 0.099` |

### 5.4 V3.1 Sim2Real & Cross-Engine Stress Suite (12/12 Isaac + 14/14 MuJoCo + 0–20 ms Sweep — 100% Survival)

| Stress Condition | Isaac Lab 2.3 (`b2w_scan_v31`) | MuJoCo 4.1 ONNX (`b2w_scan_v31`) |
| :--- | :---: | :---: |
| `nominal` (clean scan, `μ=1.0`, `0 ms`) | `100% / st=0.22 / tilt=1.4° / vx=0.05` | `100% / st=0.21 / tilt=1.3° / vx=0.04` |
| `realistic_lidar` (`3 cm` drift, `40 ms` lag, `10%` drop) | `100% / st=0.21 / tilt=1.3° / vx=0.04` | `100% / st=0.21 / tilt=1.3° / vx=0.04` |
| `const_goal` (ZOH joystick) | `100% / st=0.23 / tilt=1.4° / vx=0.07` | `100% / st=0.21 / tilt=1.3° / vx=0.06` |
| `delay_10ms` / `delay_20ms` | `—` / `100% / st=0.24 / tilt=1.4°` | `100% / st=0.22` / `100% / st=0.25` |
| `low_friction` (`μ=0.35`) | `100% / st=0.22 / tilt=1.9° / vx=0.05` | `100% / st=0.22 / tilt=2.0° / vx=0.05` |
| `payload_10kg` (`+10 kg`, `+5 cm` z CoM) | `100% / st=0.21 / tilt=1.6° / vx=0.05` | `100% / st=0.21 / tilt=1.5° / vx=0.05` |
| `sensor_bias` (joint + IMU zero offsets) | `100% / st=0.21 / tilt=2.4° / vx=0.06` | `100% / st=0.19 / tilt=4.4° / vx=0.05` |
| `push_disturb` (`±0.40 m/s` impulses) | `100% / st=0.23 / tilt=2.3° / vx=0.09` | `100% / st=0.22 / tilt=2.5° / vx=0.12` |
| `scan_drift_noise` / `scan_delay_80ms` / `scan_dropout_20pct` | `100%` (`st=0.22 / 0.20 / 0.22`) | `100%` (`lidar_severe_dropout st=0.22`) |
| `soft_contact_gravel` / `bouncy_hard_contact` / `raw_stiction` | `100%` (`high_restitution st=0.23`) | `100%` (`st=0.28 / 0.21 / 0.22`) |
| **`combined_real`** (low `μ` + lag + payload + ZOH + bias + LiDAR DR) | **`100% / st=0.20 / tilt=2.4° / vx=0.08`** | **`100% / st=0.19 / tilt=4.4° / vx=0.08`** |

- **V3.1 MuJoCo 0–20 ms Control Latency Sweep (`steady_a_mount_z_rms`)**: `0 ms: 0.206` · `5 ms: 0.214` · `10 ms: 0.216` · `15 ms: 0.232` · `20 ms: 0.246 m/s²` (**100% survival at all 5 latencies**).
- **V3.1 Artifacts in Repo**:
  - Smooth arm-mount `z_mount(t)` curves & keyframes: [`eval_b2w_scan_v31/eval_curves.png`](eval_b2w_scan_v31/eval_curves.png) (Isaac Lab), [`eval_b2w_scan_v31_mujoco/eval_curves.png`](eval_b2w_scan_v31_mujoco/eval_curves.png) (MuJoCo)
  - Metrics & training log: [`eval_b2w_scan_v31/eval_metrics.json`](eval_b2w_scan_v31/eval_metrics.json), [`eval_b2w_scan_v31/diag_sim2real.json`](eval_b2w_scan_v31/diag_sim2real.json), [`eval_b2w_scan_v31_mujoco/sim2sim_summary.json`](eval_b2w_scan_v31_mujoco/sim2sim_summary.json), [`logs/b2w_scan_v31/train_log.csv`](logs/b2w_scan_v31/train_log.csv), [`logs/b2w_scan_v31/ckpt_002000.json`](logs/b2w_scan_v31/ckpt_002000.json)
  - Earlier Stage 1 archives: [`logs/b2w_scan_v2/train_log.csv`](logs/b2w_scan_v2/train_log.csv), [`eval_b2w_scan_v1_compare/summary.md`](eval_b2w_scan_v1_compare/summary.md)

![V3.1 MuJoCo Smooth Arm-Mount Curves](eval_b2w_scan_v31_mujoco/eval_curves.png)

---

## 6. Roadmap

- [x] **Stage 1 — Bare B2-W LiDAR-Scan Smooth-Mount Locomotion (Isaac Lab + MuJoCo Sim2Sim)**:
  - Completed 91-pt wheel-aligned asymmetric LiDAR-Scan + agile compliant suspension + feedforward 14 cm step-over (`b2w_scan_v31`), verified true leg lifting over 14 cm thresholds (`13.65 cm` lift, `x_end = 6.29–6.36 m`), `16.1°` independent L/R leg decoupling on 8 cm split-level gravel (`tilt = 1.51–1.75°`, `az = 0.152 m/s²`), ultra-flat 360° turning (`tilt = 0.60°`), and **`0.207 m/s²`** unseen `playground_diversity` smoothness with **100% survival** across every Isaac Lab 2.3 and zero-shot MuJoCo 4.1 suite and stress condition.
- [ ] **Stage 2 — Bare B2-W Real Hardware Bring-Up**:
  - Completed first hardware standing handover, 500 Hz ZMQ bus bring-up, IMU/friction Real2Sim identification, and **`v8PRO`** full-stack upgrade (`b2w_v8pro/` — 88/88 500 Hz Real2Sim PASS, 15/15 Pivot+Terrain PASS, `0.351 N·m` handover delta, hardened 500 Hz teleop sender). Next: on-site `v8PRO` field rollout and live 32-line LiDAR + dual D435i elevation mapping over indoor thresholds, ramps, and outdoor gravel.
- [ ] **Stage 3 — Full B2-W + `b2w_mount` Console + Kinova Gen3 Whole-Body Stabilization**:
  - Integrate the full `b2w_mount` electronics console and Kinova Gen3 7-DoF manipulator URDF/MJCF across multiple arm poses/configurations, extending smooth-mount base locomotion to whole-body mobile manipulation stabilization.

---

## Acknowledgments

Architecture builds on [SuperMimic-Go2W](https://github.com/fortune-teller-wyh/supermimic-go2w) and is inspired by [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic), [RadiantForever/supermimic_wheelbipe](https://github.com/RadiantForever/supermimic_wheelbipe), [Zhengtianjin/go2-supermimic](https://github.com/Zhengtianjin/go2-supermimic), and [uwvwko-zzz/go2w-supermimic](https://github.com/uwvwko-zzz/go2w-supermimic). B2-W robot descriptions and meshes originate from [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) and [unitreerobotics/unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco).
