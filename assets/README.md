# Unitree B2-W Physical Assets (URDF & MuJoCo MJCF)

This directory contains clean, 1:1 physically aligned **Unitree B2-W** robot descriptions for **Isaac Lab / PhysX** (URDF) and **MuJoCo Sim2Sim** (MJCF), audited directly against Unitree Robotics' official repositories.

## Directory Layout

| Path | Purpose | External Meshes Needed? |
| --- | --- | --- |
| `b2w_urdf/b2w_description.urdf` | Official Unitree B2-W URDF with smooth analytical wheel cylinders & symmetric colliders | Yes (`b2w_urdf/meshes/*.dae`, ~79.4 MiB) |
| `b2w_urdf/b2w_primitive.urdf` | **Zero-mesh** headless/fallback URDF — 100% identical inertials, kinematics, joint limits & colliders | No |
| `b2w_mjcf/b2w.xml` | 1:1 URDF-aligned MuJoCo MJCF (`82.42 kg`, symmetric wheel cylinders, URDF joint names, sites) | Yes (`b2w_mjcf/assets/*.obj,*.STL`, ~32.1 MiB) |
| `b2w_mjcf/b2w_primitive.xml` | **Zero-mesh** MuJoCo MJCF — 100% identical physics, inertials, actuators, sites & colliders | No |
| `fetch_official_meshes.py` | Cross-platform sparse-clone fetcher + SHA-256 verifier for official visual meshes | — |

> **Why are raw `.dae`/`.obj`/`.STL` meshes excluded from git?**
> Official `base_link.dae` alone is `71.7 MB` (`79.4 MiB` total for URDF visuals + `32.1 MiB` for MJCF visuals). Both `supermimic_b2w/env.py` and `tools/sim2sim_mujoco.py` automatically fall back to the physically identical primitive models when meshes are absent.

## Fetching Official Visual Meshes

```bash
# Fetch both Isaac Lab URDF (.dae) and MuJoCo MJCF (.obj/.STL) visual meshes (~111.5 MiB total)
# Automatically reuses local cached meshes if present (e.g. robot_lab on eva-05 or B2W_URDF_MESH_CACHE),
# otherwise sparse-clones over HTTPS from unitreerobotics/unitree_ros & unitree_mujoco.
python assets/fetch_official_meshes.py

# Or fetch only one target (add --symlink to symlink instead of copying from local cache)
python assets/fetch_official_meshes.py --only mjcf
python assets/fetch_official_meshes.py --only urdf

# Verify integrity offline against pinned SHA-256 checksums
python assets/fetch_official_meshes.py --check
```

## Physical Audit & Upstream Bug Fixes

Every inertial, kinematic offset, actuator bound, and collider was cross-audited between `unitree_ros` and `unitree_mujoco`:

1. **Exact 1:1 URDF <-> MJCF Mass & Inertia Parity (`82.419857 kg`, `0.0000 kg` diff)**:
   - Official `unitree_mujoco/b2w.xml` had a `4.75 kg` total mass discrepancy (`87.17 kg` vs URDF `82.42 kg`) and a severe mass distribution error (`7.455 kg` per thigh and `0.679 kg` per calf, vs official URDF `4.536 kg` thigh and `2.291 kg` calf).
   - `b2w_mjcf/b2w.xml` and `b2w_primitive.xml` use the **exact parallel-axis merged `base_link + head_Link + tail_link` inertia** (`40.0895 kg`, CoM `(0.024253, 0.004667, 0.011787) m`, principal inertias `[1.72330, 1.65766, 0.33905] kg*m^2`) and exact eigendecomposed principal inertias from official `b2w_description.urdf` for every hip (`2.673 kg`), thigh (`4.536 kg`), calf (`2.2906 kg`), and wheel (`1.083 kg`).
2. **Fixed Upstream MJCF Wheel Offset Bug & Faceted Mesh Wheel Colliders**:
   - Upstream `unitree_mujoco/b2w.xml` mistakenly placed all 4 wheel collision meshes at `pos="0 -0.045816 0"` (wrong sign on FL and RL) and left the visual wheel mesh unmasked (double colliding).
   - Upstream `unitree_ros/b2w_description.urdf` used faceted `.dae` meshes for wheel collision, which inject high-frequency polygonal contact noise into rolling dynamics.
   - All 4 files here replace wheel collisions with exact smooth analytical cylinders: `radius = 0.1129 m`, `length = 0.050 m` (`half_length = 0.025 m`), centered symmetrically at `y = +0.04582 m` (`FL`/`RL`) and `y = -0.04582 m` (`FR`/`RR`).
3. **Fixed Upstream `FL_thigh` Collision Box Asymmetry**:
   - Upstream URDF & MJCF gave `FL_thigh` a larger, differently shifted collision box (`0.32 x 0.0445 x 0.054` at `(-0.025, 0, -0.16)`) than `FR/RL/RR_thigh` (`0.25 x 0.028 x 0.04` at `(-0.03, 0, -0.2)`). All 4 thighs are now strictly symmetric.
4. **Unified Joint Names, Actuator Limits & Joint Dynamics**:
   - Identical 16 actuated joint names across URDF and MJCF: `{FL,FR,RL,RR}_{hip,thigh,calf,foot}_joint`.
   - Fixed upstream MJCF calf torque cap (`±300 Nm` -> official URDF `±320 Nm`). Full limits: `hip ±200 Nm (23 rad/s)`, `thigh ±200 Nm (23 rad/s)`, `calf ±320 Nm (14 rad/s)`, `wheel ±20 Nm (50 rad/s)`.
   - Zero XML armature (`0.0`) and zero XML damping (`0.0`, controlled via explicit PD/DCMotor in Python); spec joint frictionloss (`0.02` leg, `0.01` wheel).
5. **Onboard Sensor & Arm-Mount Reference Sites (`base_link` frame)**:
   - `imu`: `(0.0, -0.02341, 0.04927) m`
   - `mount`: `(0.1635, 0.0, 0.1198) m` (future Kinova Gen3 arm base reference point)
   - `lidar`: `(0.34218, 0.0, 0.17851) m` (native 32-line 3D LiDAR)
   - `front_depth_cam`: `(0.42161, 0.025, 0.061851) m` (front Intel RealSense D435i)
   - `rear_depth_cam`: `(-0.42244, -0.025, 0.038026) m` (rear Intel RealSense D435i)

## Upstream Attribution & Checksums

- **URDF & `.dae` meshes**: [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) (`robots/b2w_description`), BSD-3-Clause License (see `LICENSE_unitree_ros`). Audited at commit `9f64f72886f224f1b9fb040aac9fa80c68864c99`.
- **MJCF visual `.obj`/`.STL` meshes**: [unitreerobotics/unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) (`unitree_robots/b2w/assets`), BSD-3-Clause License (see `LICENSE_unitree_mujoco`). Audited at commit `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d`.

### Reference SHA-256 Checksums — URDF Visual Meshes (`b2w_urdf/meshes/`, 17 files, 79.42 MiB)

> Text meshes (`.dae`, `.obj`) are verified using canonical LF-normalized SHA-256 digests so verification is identical across Linux/macOS (`LF`) and Windows `git core.autocrlf=true` (`CRLF`). Binary `.STL` meshes are hashed raw.

| File | LF Size (bytes) | Canonical LF SHA-256 |
| --- | ---: | --- |
| `base_link.dae` | 71,748,110 | `f5c0b686a93270e77a9edc7145f922b6e8e4bfc5c818ca92e9edad0d954c183a` |
| `FL_hip.dae` | 247,428 | `6eb84fd0647ae86aed557c8ec12e44c502a56ca892e061b6924f44ff4bbcac58` |
| `FL_thigh.dae` | 776,753 | `8dc0be62ea3ac04d1de915026b693d9ec0801c88c01bd211ceeeb171554dc681` |
| `FL_calf.dae` | 926,062 | `e5656785b3981ae2fe325e8a76ff7538724b29a7e71b9359fedd5239218f413b` |
| `FL_foot.dae` | 962,049 | `1d84b9d1deb3225a6aac7154ff4a78d6e33faa7d98c7ee93a6977c6a94bb1ef6` |
| `FR_hip.dae` | 247,539 | `8ba46a2ddf23416ecf9508e9d78958287a59e7df352b47b6c4ec23b880f3b7db` |
| `FR_thigh.dae` | 776,797 | `8c26c85c53944ef8b41f8044575eb86843711fdebe898e9eb3ed26d028a74447` |
| `FR_calf.dae` | 900,212 | `8b7e1d19a828147a24fe5d0ede135e27b9da4ab0268bf985069d3932c5a00878` |
| `FR_foot.dae` | 928,144 | `52035b4913e82932f47526b1346e64c4e0fd2c52373b3259fec1f6b3acaba5ce` |
| `RL_hip.dae` | 243,923 | `f33ee7ffbc6ecd236ac9344962bd4c4f94610faed98d4f28b1e39d00e1134368` |
| `RL_thigh.dae` | 776,166 | `339ad86ed96c0b5fd6ec31071b22ecef09f9a5186f2093f37fae766a27301736` |
| `RL_calf.dae` | 926,062 | `e5656785b3981ae2fe325e8a76ff7538724b29a7e71b9359fedd5239218f413b` |
| `RL_foot.dae` | 962,049 | `9fe492ffdbedbb5626d4a086f5de3d775ddcfddf2d38e8f03f908201e7cde5eb` |
| `RR_hip.dae` | 245,102 | `ae01fb34bd57c3c29a657537f7aa81c5fd7d4629cdb7ff8ffe9cc193661dd04b` |
| `RR_thigh.dae` | 776,438 | `6f8938173ffe0aeaaa005a82f082fa95994ca8d7e4e344495dcc6f21b6b2e5f4` |
| `RR_calf.dae` | 900,212 | `8b7e1d19a828147a24fe5d0ede135e27b9da4ab0268bf985069d3932c5a00878` |
| `RR_foot.dae` | 928,144 | `e7c45104d3fd29c578aa3e3707ff0ac72cfeb45107f3900488ab4d5e9fa33ca6` |

### Reference SHA-256 Checksums — MJCF Visual Meshes (`b2w_mjcf/assets/`, 28 files, 31.54 MiB LF)

| File | LF / Raw Size (bytes) | Canonical LF (`.obj`) / Raw (`.STL`) SHA-256 |
| --- | ---: | --- |
| `base_link.obj` | 16,748,391 | `5bd2e7c234ca56777c7170b89baf879dad84fc68683711920eb0ef8c6c3b264f` |
| `logo_left.obj` | 272,124 | `0887aa24c5178af99fd95742a6177c5697f7f49eb9dd5862ca27867d66887bd2` |
| `logo_right.obj` | 272,963 | `c94c9b364a612c91521fa65f82e51fc9b1720ca9ad16740ed49d3fa3dca448e9` |
| `unitree_ladar.obj` | 9,252 | `e951dd0f9487e378a70f4f6bed7af1912fe56d5afae3acd8ae06c39474791cfe` |
| `f_dc_link.obj` | 3,010 | `24993a575ae7dbaebf21c72fc11ee91d80eb65044d19bc1ca5dc26126a1501e9` |
| `r_dc_link.obj` | 2,943 | `32629150f572e434cbd135de454aeaa14454871f5897fd865460b5b94d1356b7` |
| `f_oc_link.obj` | 7,653 | `f6e8e5851e3b3af7dc21f87cd28e20b23217d47e342d455a4db4ef40e87e7538` |
| `r_oc_link.obj` | 7,737 | `c2448a40b0e697f827067ee8a3e0772b29aa48249da091b07311687253b9ca1a` |
| `FL_hip.obj` | 168,726 | `5e3942ae305c6f9f0fa074f9c92195345948bc953a5a40e7005656730133a41a` |
| `FL_thigh.obj` | 656,761 | `b794d94f88310d331016855dcd91df3abdad965a81f668d25fcfc7cdcc85762b` |
| `FL_thigh_protect.obj` | 407,319 | `96b7881bd5664640bfea00fa74419903639f128a39fb24d8fe20a56950e11be4` |
| `FL_calf.STL` | 2,041,384 | `13f4d59bccf7fadd4f4f779cf3f7c9a0fca210018b65f8af8b420c3051cce447` |
| `FL_wheel.STL` | 263,984 | `c756f5c79c0e840c91169b6beac7f6e081b4d1cb0532d586abb1db953fd8811f` |
| `FR_hip.obj` | 168,209 | `23b89b015a6c30bc8423a81d547ed41cfe0fa0d1d60f922c9dd8379139d22b83` |
| `FR_thigh.obj` | 1,516,972 | `c7caaa7ec3b143dbcda8980bd440217f30340cce739990f6883a3569b0b18af9` |
| `FR_thigh_protect.obj` | 408,074 | `9be071bbcac19c8c0d4063c7903b54fb3820e551180e297bee993e45362e1552` |
| `FR_calf.STL` | 1,979,584 | `25bb9d923f20350b82243c16b780883b17207df7800be099b83358ce494d6a58` |
| `FR_wheel.STL` | 263,984 | `d85ad60f4d30eb073336c1f2ecbc19ba350d901f4b0de653690f33dd6d17778a` |
| `RL_hip.obj` | 165,316 | `6e2879adc22ac042a5496cc34e4b33899629bba7551409694e63ac6000c553a0` |
| `RL_thigh.obj` | 656,761 | `b794d94f88310d331016855dcd91df3abdad965a81f668d25fcfc7cdcc85762b` |
| `RL_thigh_protect.obj` | 407,319 | `96b7881bd5664640bfea00fa74419903639f128a39fb24d8fe20a56950e11be4` |
| `RL_calf.STL` | 2,041,384 | `6be9fd064e8bbc72d86f8047a82d9b788b60e58842e9d17efc040105a92b2ead` |
| `RL_wheel.STL` | 263,984 | `1b032811cda44f156870e3f6b39e92f3701e93e000dfcc2dcc05895725684303` |
| `RR_hip.obj` | 165,423 | `8518c8bc919782381dce1dcc170e5d2c0621e8bf6de40d78ec98d8b48ba8eadf` |
| `RR_thigh.obj` | 1,516,972 | `c7caaa7ec3b143dbcda8980bd440217f30340cce739990f6883a3569b0b18af9` |
| `RR_thigh_protect.obj` | 408,074 | `9be071bbcac19c8c0d4063c7903b54fb3820e551180e297bee993e45362e1552` |
| `RR_calf.STL` | 1,979,584 | `245fe111bc8ab20ff7e0290b312f70cca73da9d1a5588923682f63276bafdf69` |
| `RR_wheel.STL` | 263,984 | `b82e44d23fbef9cc2c91e8711a805d7e8226b1dfb191f3794d6162d2a2167b0c` |
