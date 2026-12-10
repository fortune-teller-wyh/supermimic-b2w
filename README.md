# SuperMimic-B2W

**Differentiable World-Model + BPTT Smooth-Mount Locomotion for the Unitree B2-W Wheeled Quadruped**  
*基于可微世界模型与 BPTT 的宇树 B2-W 轮足机器人高平顺载台运动控制（无 PPO / 无 Teacher / 无动捕）*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`supermimic-b2w` ports the SuperMimic differentiable world-model + 16-step BPTT control architecture to the **Unitree B2-W** (~82.4 kg heavy-duty four-wheeled quadruped) on **Isaac Sim 5.1 + Isaac Lab 2.3**, paired with a zero-PyTorch **MuJoCo + ONNX Runtime** cross-engine Sim2Sim verifier and hardware-ready `OnnxPolicyRunner`.

Unlike generic velocity-tracking controllers, Stage 1 trains a **77-point LiDAR elevation-scan** bare-robot locomotion policy explicitly minimizing 3-axis linear acceleration, angular pitch/roll acceleration, and jerk at the **future Kinova Gen3 manipulator mounting point** $r_{\text{mount}} = [0.1635,\; 0.0,\; 0.1198]^T\text{ m}$ (in `base_link` frame), producing a smooth low-pass vertical trajectory over 5–10 cm thresholds, oblique curbs, gravel, speed bumps, and asymmetric moguls.

---

## 1. Official B2-W URDF & MJCF Physical Audit

Every asset in [`assets/`](assets/) is audited directly against official [`unitreerobotics/unitree_ros`](https://github.com/unitreerobotics/unitree_ros) (`b2w_description`) and [`unitreerobotics/unitree_mujoco`](https://github.com/unitreerobotics/unitree_mujoco) (`unitree_robots/b2w`) with four critical Sim2Sim / Sim2Real fixes:

1. **Fixed Official MJCF Wheel Offset Bug**: Upstream `unitree_mujoco/b2w.xml` placed all four wheel collision geoms at `pos="0 -0.045816 0"` (inward on left legs, outward on right legs). Our [`assets/b2w_mjcf/b2w.xml`](assets/b2w_mjcf/b2w.xml) enforces exact left/right symmetry: `pos="0 +0.04582 0"` on `FL`/`RL` and `pos="0 -0.04582 0"` on `FR`/`RR`.
2. **Unified 82.42 kg Cross-Engine Mass & Inertia**: `b2w_description.urdf`, `b2w_primitive.urdf`, `b2w.xml`, and `b2w_primitive.xml` share exact link masses (`82.419857 kg`, URDF↔MJCF total delta `4.22e-12 kg`), parallel-axis merged torso inertia (`base_link + head_Link + tail_link = 40.0895 kg`), eigendecomposed principal inertias, and canonical joint names (`{FL,FR,RL,RR}_{hip,thigh,calf,foot}_joint`).
3. **Smooth Cylindrical Wheel Colliders & Symmetric Thighs**: Faceted `.dae`/`.STL` wheel collision meshes cause high-frequency `8–25 Hz` rolling chatter in PhysX and MuJoCo; all four wheels use exact smooth cylinders (`radius = 0.1129 m`, `width = 0.050 m`), and the minor `FL_thigh` upstream collision asymmetry is aligned with `FR`/`RL`/`RR`. Heavy visual meshes (including the 71 MB `base_link.dae`) are excluded from git and populated via [`assets/fetch_official_meshes.py`](assets/fetch_official_meshes.py) (which automatically detects and symlinks/copies locally cached URDF `.dae` meshes such as `robot_lab`'s `b2w_description/meshes` or `B2W_URDF_MESH_CACHE`, falling back to HTTPS sparse clones with SHA-256 verification); headless training and MuJoCo Sim2Sim automatically fall back to clean primitive visuals (`b2w_primitive.urdf` / `b2w_primitive.xml`) when meshes are not yet downloaded.
4. **Actuator Envelopes & Onboard Sensor Extrinsics** (`base_link` frame, `armature = 0.0`, light bearing friction `0.02` leg / `0.01` wheel):

| Component / Sensor | Specification / Extrinsics (`base_link` frame) |
| :--- | :--- |
| **Hip (`*_hip_joint`)** | `DCMotor`: `Kp = 200`, `Kd = 5.0`, `±200 Nm`, `23 rad/s`, `scale = 0.12 rad` |
| **Thigh (`*_thigh_joint`)** | `DCMotor`: `Kp = 150`, `Kd = 4.0`, `±200 Nm`, `23 rad/s`, `scale = 0.30 rad` |
| **Calf (`*_calf_joint`)** | `DCMotor`: `Kp = 150`, `Kd = 4.0`, `±320 Nm`, `14 rad/s`, `scale = 0.30 rad` |
| **Wheel (`*_foot_joint`)** | Velocity PD: `Kd = 1.0`, `±20 Nm`, `50 rad/s`, `scale = 12.0 rad/s`, `R = 0.1129 m` |
| **Kinova Gen3 Mount Ref (`r_mount`)** | `(0.1635, 0.0, 0.1198) m` — active-suspension stabilization target |
| **32-Line 3D LiDAR (`lidar`)** | `(0.34218, 0.0, 0.17851) m` — primary local elevation mapping |
| **Front / Rear Intel D435i** | Front `(0.42161, 0.025, 0.061851) m` / Rear `(-0.42244, -0.025, 0.038026) m` |
| **Onboard IMU (`imu`)** | `(0.0, -0.02341, 0.04927) m` |

---

## 2. Architecture Highlights

- **Asymmetric World-Model, 77-Point LiDAR-Scan & Route-2 Hybrid Turning**:
  - **11×7 Heading-Frame Elevation Grid (`TERRAIN_DIM = 77`)**: `x ∈ [-0.75, +1.50] m` (dense `0.20–0.28 m` forward lookahead covering wheel contact through 1.5 m ahead) × `y ∈ [-0.60, +0.60] m`, clipped to `±0.50 m`.
  - **Route-2 Hybrid Turning (`obs_dim = 52`)**: Appends a 2-dim pivot-gated diagonal trot clock (`1.6 Hz`, `4.5 cm` swing clearance, active only when `|vx| ~ 0, |wz| > 0.15 rad/s`) plus a differentiable wheelbase guard (`[0.54, 0.80] m`), enabling upright, symmetric in-place pivoting under the `±20 Nm` wheel torque envelope without front/rear leg scissors.
  - **Asymmetric Privileged Supervision**: `WorldModel(use_prev_action=True)` and `Critic` receive clean ground-truth `relief_true` + 10-dim privileged physics context `ξ`; `Policy` receives degraded `scan_obs` simulated with per-episode `(xy_drift, yaw_drift, z_bias)`, low-rate ZOH update period (`12.5–50 Hz`), perception latency (`0–60 ms`), Gaussian height noise, outlier spikes, and random point/patch dropout.
  - **Dedicated Scan Encoder**: `Policy` compresses the 77-dim scan through a `RunningNorm` + LayerNorm/ELU `scan_enc` MLP (`77 → 256 → 128 → 64`) before fusing with the 8-frame proprioceptive history and 10-frame lookahead goal; exports cleanly to standalone ONNX (`obs_hist`, `goal`, `scan` → `action`).
- **10-Dim Contact, Inertial & Actuator Domain Randomization (`XI_DIM = 10`)**:
  - Friction `μ ∈ [0.35, 1.15]` (`combine_mode="min"`), Hunt-Crossley contact restitution `e ∈ [0.0, 0.15]`, base payload `Δm ∈ [-8.0, +12.0] kg` with proportional inertia scaling, 3-axis CoM offset (`±6/5/4 cm`), `kp/kd` scaling (`[0.85, 1.15]` / `[0.80, 1.20]`), joint friction scaling (`[0.5, 2.0]`), sub-step control latency (`0–20 ms`), constant sensor zero-biases, planar velocity pushes (`±0.40 m/s`), and ZOH joystick lookahead (`const_goal_frac = 0.30`).
- **Rich Terrains & Multi-Suite Validation**:
  - **Training (`mixed_b2w`)**: 80×80 m (`0.04 m` resolution), 5×5 C¹-blended tiles spanning `flat`, `thresholds` (5–10 cm orthogonal & 45° oblique), `gravel` (high-frequency stone roughness), `bumps`, `moguls`, `low_steps`, `waves`, and `slopes` (6–12°).
  - **Primary Benchmark (`eval_b2w`, 7 lanes, `0.03 m` res)**: `flat_cruise`, `thresholds_5_10cm`, `oblique_thresholds`, `gravel_rough`, `speed_bumps`, `asym_moguls`, `turn_and_threshold`.
  - **Out-of-Distribution Diversity (`playground_diversity`, 5 lanes)** & **Flat Regression (`flat`, 5 dynamic clips)**: low steps up/down, gravel ramp, discrete stepping bumps, double oblique curbs, and compound waves+bumps.
- **Cross-Engine 14-Condition MuJoCo + ONNX Runtime Sim2Sim Benchmark (`tools/sim2sim_mujoco.py`)**:
  - Zero PyTorch / zero Isaac Sim dependencies; 400 Hz `implicitfast` elliptic-cone physics (`SIM_DT = 0.0025`, 8 substeps per 50 Hz step), exact 1:1 `<hfield>` raycast parity, DCMotor torque-speed envelope, and a NumPy LiDAR elevation-map simulator.
  - Stress-tests **14 conditions**: `nominal`, `realistic_lidar`, `const_goal`, `delay_10ms`, `delay_20ms`, `low_friction` (`μ=0.35`), `soft_contact_gravel` (compliant Kelvin-Voigt ground `solref="0.04 0.85"`), `bouncy_hard_contact` (`solref="0.008 0.55"`), `payload_10kg`, `sensor_bias`, `push_disturb`, `lidar_severe_dropout` (25% blind spots + 80 ms lag + 5 cm drift), `raw_stiction`, and `combined_real`, plus `flat` and `playground_diversity`.
  - Generates `eval_curves.png` featuring **arm-mount `z_mount(t)` vs low-pass smooth reference**, `vx` tracking & velocity smoothness, `a_mount_z(t)` + 3-band PSD (`<2 / 2–8 / 8–25 Hz`), body tilt, and hip deviation, along with headless MP4, keyframes, and interactive `--mode viewer`.

---

## 3. Repository Layout

```text
supermimic-b2w/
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
│   └── train.py                # SuperMimic Alg. A.1 training loop (default: 77-pt LiDAR Scan + DR)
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
- **Isaac Lab venv (`env_isaaclab`)**: Python 3.11, PyTorch 2.7+cu128, **Isaac Sim 5.1 + Isaac Lab 2.3**, `onnx`, `trimesh`, `scipy`, `imageio[ffmpeg]` (used for training, `calibrate.py`, `eval_video.py`, `diag_sim2real.py`, `export_onnx.py`).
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
# Each 50 Hz tick: scan is (77,) heading-frame elevation relative to ground under base (from local elevation map)
action, q_leg_tgt, v_wheel_tgt = runner.infer(q_leg, qd_leg, qd_wheel, w_b, g_b, goal, scan=scan)
```

---

## 5. Stage 1 Quantitative Results — V2 (`b2w_scan_v2`) vs V1 (`b2w_scan_v1`)

Trained from scratch in **~28 min** on a single RTX 5090 (`1024` envs, `7,000` iters, `mixed_b2w`, `scan_dim = 77`, `obs_dim = 52`, `xi_dim = 10`, `z_stand = 0.56 m`, `z_reset = 0.63 m`, `KP_THIGH/CALF = 150 / 4.0`, `delay_substeps_max = 4` (`0–20 ms`), `--compile 1 --amp bf16`). Stage 1 **V2** adds Route-2 hybrid turning (pivot-gated diagonal stepping + wheelbase guard `[0.54, 0.80] m`), exact arm-mount reference acceleration, and `20 ms` delay DR, achieving **100.0% survival** across every Isaac Lab 2.3 and zero-shot MuJoCo 4.1 + ONNX Runtime benchmark and stress condition while eliminating front/rear wheelbase collapse during in-place pivoting:

- **Cross-Engine Physics Parity**: PhysX total mass `82.420 kg` (`0.000 kg` URDF delta), FK wheel-axle error `0.0 mm`, MuJoCo `<hfield>` raycast parity `6.85e-09 m`.
- **Actuator Headroom & Inference Speed**: Peak nominal torque utilization `hip 43%`, `thigh 62%`, `calf 35%`, wheel saturation `0.6%` (`eval_b2w` MuJoCo); standalone ONNX runs at **`0.066 ms/step`** mean (`0.072 ms` p99) on CPU.

### 5.1 Stage 1 V2 vs V1 Headline Comparison (Zero-Shot MuJoCo 4.1 & Isaac Lab 2.3)

| Suite / Stress Condition | V1 MuJoCo (`b2w_scan_v1`) | **V2 MuJoCo (`b2w_scan_v2`)** | **V2 Isaac Lab (`b2w_scan_v2`)** |
| :--- | :---: | :---: | :---: |
| **`eval_b2w` (7 lanes, nominal / realistic)** | `100%`, `az=0.242`, `z_err=1.95cm`, `wb≈0.20m` | **`100%`**, **`az=0.233`** (`steady=0.165`), **`z_err=1.61cm`**, **`wb=0.511m`** | **`100%`**, `az=0.258` (`steady=0.168`), **`z_err=1.44cm`**, **`wb=0.514m`** |
| **`turn_and_threshold` (lane 6)** | `100%`, `az=0.320`, `wb≈0.20m` (scissor) | **`100%`**, **`az=0.278`** (`steady=0.238`), **`wb=0.530m`**, `sat=3.5%` | **`100%`**, **`az=0.324`** (`steady=0.269`), **`wb=0.514m`**, `tilt=1.70°` |
| **`flat` (5 dynamic clips)** | `100%`, `az=0.187`, `z_err=1.80cm` | **`100%`**, `az=0.195` (**`steady=0.077`**), **`z_err=1.30cm`**, **`wb=0.554m`** | **`100%`**, `az=0.214` (**`steady=0.065`**), **`z_err=1.08cm`**, **`wb=0.533m`** |
| **`playground_diversity` (5 unseen OOD)** | `100%`, `az=0.266`, `tilt=1.75°` | **`100%`**, **`az=0.226`** (**`steady=0.160`**), **`tilt=1.58°`**, **`wb=0.508m`** | — |
| **`bouncy_hard_contact`** | `100%`, `az=0.466`, `hip=4.55°` | **`100%`**, **`az=0.250`** (`steady=0.165`), **`hip=2.12°`** (**−46% vib**) | — |
| **`low_friction` (`μ = 0.35`)** | `100%`, `tilt=5.33°`, `vx=0.176` | **`100%`**, **`tilt=3.04°`**, **`vx=0.143`**, `steady=0.197` | **`100%`**, **`tilt=2.13°`**, **`vx=0.088`**, `steady=0.194` |
| **`delay_20ms`** | `100%`, `az=0.436` | **`100%`**, **`steady=0.215`** (full `0.481`, `wb=0.510m`) | **`100%`**, **`steady=0.222`** (full `0.505`, `wb=0.499m`) |
| **`combined_real`** | `100%`, `tilt=5.92°`, `az=0.340` | **`100%`**, **`tilt=4.38°`**, **`steady=0.264`** (`wb=0.409m`) | **`100%`**, **`tilt=2.27°`**, **`steady=0.204`** (`wb=0.402m`) |

### 5.2 V2 Route-2 Hybrid Turning Verification (Zero-Shot MuJoCo `turn_and_threshold`)

Upright, symmetric in-place pivoting at `±0.90 rad/s` under `±20 Nm` wheel torque (`wb_min = 0.530 m`, zero leg scissoring):

| Peak `+0.90 rad/s` Pivot (`t = 1.20 s`) | Peak `-0.90 rad/s` Reverse Pivot (`t = 2.30 s`) |
| :---: | :---: |
| ![V2 Positive Pivot](eval_b2w_scan_v2_mujoco/frames/turn_pivot_pos_1p2s.jpg) | ![V2 Negative Pivot](eval_b2w_scan_v2_mujoco/frames/turn_pivot_neg_2p3s.jpg) |

### 5.3 V2 Isaac Lab 2.3 vs Zero-Shot MuJoCo 4.1 Overall Performance

| Benchmark | Engine | Survival | `vx_rmse` (m/s) | `wz_rmse` (rad/s) | `z_mount` smooth RMSE (cm) | `tilt_rms` (deg) | **`a_mount_z_rms` (steady)** (m/s²) | `a_mount_p95` (m/s²) | PSD `<2 / 2–8 / 8–25 Hz` | `min_wb` (m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`eval_b2w` (7 lanes, realistic LiDAR)** | **Isaac Lab 2.3** | **100%** | `0.048` | `0.053` | `1.62` | `1.50°` | **`0.258 (0.168)`** | `0.93` | `0.163 / 0.156 / 0.121` | `0.514` |
| **`eval_b2w` (7 lanes, nominal)** | **MuJoCo 4.1 (ONNX)** | **100%** | `0.048` | `0.046` | `1.84` | `1.73°` | **`0.233 (0.165)`** | `0.90` | `0.151 / 0.143 / 0.099` | `0.511` |
| **`flat` (5 dynamic clips)** | **Isaac Lab 2.3** | **100%** | `0.046` | `0.092` | `1.17` | `1.24°` | **`0.214 (0.065)`** | `1.30` | `0.097 / 0.115 / 0.153` | `0.533` |
| **`flat` (5 dynamic clips)** | **MuJoCo 4.1 (ONNX)** | **100%** | `0.059` | `0.095` | `1.49` | `1.58°` | **`0.195 (0.077)`** | `1.35` | `0.114 / 0.112 / 0.111` | `0.554` |
| **`playground_diversity` (5 unseen OOD)** | **MuJoCo 4.1 (ONNX)** | **100%** | `0.050` | `0.032` | `1.85` | `1.58°` | **`0.226 (0.160)`** | `0.76` | `0.149 / 0.137 / 0.096` | `0.508` |

### 5.4 V2 Per-Lane `eval_b2w` Breakdown (`az` (`steady`) m/s² / `tilt` deg / `wb` m)

| Lane | Isaac Lab 2.3 (Realistic LiDAR) | MuJoCo 4.1 (Zero-Shot ONNX) |
| :--- | :---: | :---: |
| `flat_cruise` | `az=0.20 (0.06) / tilt=1.0° / wb=0.52m` | `az=0.16 (0.05) / tilt=1.2° / wb=0.57m` |
| `thresholds_5_10cm` | `az=0.37 (0.33) / tilt=1.6° / wb=0.54m` | `az=0.38 (0.36) / tilt=1.8° / wb=0.53m` |
| `oblique_thresholds` | `az=0.25 (0.18) / tilt=1.2° / wb=0.52m` | `az=0.25 (0.21) / tilt=1.4° / wb=0.51m` |
| `gravel_rough` | `az=0.19 (0.06) / tilt=1.2° / wb=0.59m` | `az=0.16 (0.05) / tilt=1.4° / wb=0.58m` |
| `speed_bumps` | `az=0.28 (0.21) / tilt=1.3° / wb=0.57m` | `az=0.24 (0.19) / tilt=1.3° / wb=0.57m` |
| `asym_moguls` | `az=0.20 (0.06) / tilt=2.5° / wb=0.59m` | `az=0.16 (0.06) / tilt=3.0° / wb=0.59m` |
| `turn_and_threshold` | `az=0.32 (0.27) / tilt=1.7° / wb=0.51m` | `az=0.28 (0.24) / tilt=1.8° / wb=0.53m` |

### 5.5 V2 Sim2Real & Cross-Engine Stress Suite (12/12 Isaac + 14/14 MuJoCo + 0–20 ms Sweep — 100% Survival)

| Stress Condition | Isaac Lab 2.3 (`b2w_scan_v2`) | MuJoCo 4.1 ONNX (`b2w_scan_v2`) |
| :--- | :---: | :---: |
| `nominal` (clean scan, `μ=1.0`, `0 ms`) | `100% / steady=0.16 / tilt=1.5° / vx=0.05` | `100% / steady=0.16 / tilt=1.7° / vx=0.05` |
| `realistic_lidar` (`3 cm` drift, `40 ms` lag, `10%` drop) | `100% / steady=0.17 / tilt=1.5° / vx=0.05` | `100% / steady=0.17 / tilt=1.7° / vx=0.05` |
| `const_goal` (ZOH joystick) | `100% / steady=0.16 / tilt=1.4° / vx=0.07` | `100% / steady=0.16 / tilt=1.7° / vx=0.07` |
| `delay_10ms` / `delay_20ms` | `—` / `100% / steady=0.22 / tilt=1.4°` | `100% / steady=0.18` / `100% / steady=0.22` |
| `low_friction` (`μ=0.35`) | `100% / steady=0.19 / tilt=2.1° / vx=0.09` | `100% / steady=0.20 / tilt=3.0° / vx=0.14` |
| `payload_10kg` (`+10 kg`, `+5 cm` z CoM) | `100% / steady=0.18 / tilt=1.7° / vx=0.05` | `100% / steady=0.17 / tilt=1.8° / vx=0.05` |
| `sensor_bias` (joint + IMU zero offsets) | `100% / steady=0.18 / tilt=2.3° / vx=0.05` | `100% / steady=0.17 / tilt=2.8° / vx=0.04` |
| `push_disturb` (`±0.40 m/s` impulses) | `100% / steady=0.18 / tilt=2.4° / vx=0.08` | `100% / steady=0.18 / tilt=2.6° / vx=0.10` |
| `scan_drift_noise` / `scan_delay_80ms` / `scan_dropout_20pct` | `100%` (`steady=0.17 / 0.19 / 0.19`) | `100%` (`lidar_severe_dropout steady=0.19`) |
| `soft_contact_gravel` / `bouncy_hard_contact` / `raw_stiction` | `100%` (`high_restitution steady=0.17`) | `100%` (`steady=0.17 / 0.17 / 0.18`) |
| **`combined_real`** (low `μ` + lag + payload + ZOH + bias + LiDAR DR) | **`100% / steady=0.20 / tilt=2.3° / vx=0.08`** | **`100% / steady=0.26 / tilt=4.4° / vx=0.11`** |

- **V2 MuJoCo 0–20 ms Control Latency Sweep (`steady_a_mount_z_rms`)**: `0 ms: 0.165` · `5 ms: 0.172` · `10 ms: 0.184` · `15 ms: 0.201` · `20 ms: 0.215 m/s²` (**100% survival at all 5 latencies**).
- **V2 Artifacts in Repo**:
  - Smooth arm-mount `z_mount(t)` curves & keyframes: [`eval_b2w_scan_v2/eval_curves.png`](eval_b2w_scan_v2/eval_curves.png) (Isaac Lab), [`eval_b2w_scan_v2_mujoco/eval_curves.png`](eval_b2w_scan_v2_mujoco/eval_curves.png) (MuJoCo), [`thresholds_5_10cm.jpg`](eval_b2w_scan_v2_mujoco/frames/thresholds_5_10cm.jpg)
  - Metrics & training log: [`eval_b2w_scan_v2/eval_metrics.json`](eval_b2w_scan_v2/eval_metrics.json), [`eval_b2w_scan_v2/diag_sim2real.json`](eval_b2w_scan_v2/diag_sim2real.json), [`eval_b2w_scan_v2_mujoco/sim2sim_summary.json`](eval_b2w_scan_v2_mujoco/sim2sim_summary.json), [`logs/b2w_scan_v2/train_log.csv`](logs/b2w_scan_v2/train_log.csv), [`logs/b2w_scan_v2/ckpt_007000.json`](logs/b2w_scan_v2/ckpt_007000.json)
  - Stage 1 V1 baseline archive: [`eval_b2w_scan_v1_compare/summary.md`](eval_b2w_scan_v1_compare/summary.md), [`logs/b2w_scan_v1/train_log.csv`](logs/b2w_scan_v1/train_log.csv)

![V2 MuJoCo Smooth Arm-Mount Curves](eval_b2w_scan_v2_mujoco/eval_curves.png)

---

## 6. Roadmap

- [x] **Stage 1 — Bare B2-W LiDAR-Scan Smooth-Mount Locomotion (Isaac Lab + MuJoCo Sim2Sim)**:
  - Completed 77-pt asymmetric LiDAR-Scan + Route-2 hybrid turning (`b2w_scan_v2`), verified smooth arm-mount trajectory `z_mount(t)` (`1.62–1.84 cm` smooth RMSE), **`0.165–0.168 m/s²`** steady-state vertical acceleration (`0.233–0.258 m/s²` full-clip), and upright symmetric turning (`wb_min = 0.511–0.554 m`) with **100% survival** across `eval_b2w` (7 lanes), `flat`, unseen `playground_diversity`, 12-condition Isaac stress, and 14-condition MuJoCo Sim2Sim.
- [ ] **Stage 2 — Bare B2-W Real Hardware Bring-Up**:
  - Deploy `ckpt_*.onnx` + `OnnxPolicyRunner` on the onboard Jetson Orin NX with Unitree SDK2 low-level motor control and live 32-line LiDAR + dual D435i elevation mapping over indoor thresholds, ramps, and outdoor gravel.
- [ ] **Stage 3 — Full B2-W + `b2w_mount` Console + Kinova Gen3 Whole-Body Stabilization**:
  - Integrate the full `b2w_mount` electronics console and Kinova Gen3 7-DoF manipulator URDF/MJCF across multiple arm poses/configurations, extending smooth-mount base locomotion to whole-body mobile manipulation stabilization.

---

## Acknowledgments

Architecture builds on [SuperMimic-Go2W](https://github.com/fortune-teller-wyh/supermimic-go2w) and is inspired by [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic), [RadiantForever/supermimic_wheelbipe](https://github.com/RadiantForever/supermimic_wheelbipe), [Zhengtianjin/go2-supermimic](https://github.com/Zhengtianjin/go2-supermimic), and [uwvwko-zzz/go2w-supermimic](https://github.com/uwvwko-zzz/go2w-supermimic). B2-W robot descriptions and meshes originate from [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) and [unitreerobotics/unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco).
