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

| File | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `base_link.dae` | 71,748,384 | `d08d36f15e5da4d48b4f8bb2b57d13e7e4e006bc79fe39a142bab95b6ea2cf4b` |
| `FL_hip.dae` | 247,529 | `f73ea3b0690942ad26f29e37d8fa153d84050477beb0e1ca0788df900fcb8142` |
| `FL_thigh.dae` | 776,884 | `4a44a9ae1aad0c1666b373835782bdabb76730d0f7a7c80380d955ec98a385b6` |
| `FL_calf.dae` | 926,162 | `cf4dae4597684c197b5def5c40078e3b51a7c1da2f56485f1dafd6943fa962d4` |
| `FL_foot.dae` | 962,149 | `bdc72fd044c33e74df5584dd377c4aca8cbd7c11d415da2dd0d27387f869c538` |
| `FR_hip.dae` | 247,640 | `06980e669857f6a96a26be09ddbb83e1f17d94402ffb05677c907a5c67feb2c7` |
| `FR_thigh.dae` | 776,928 | `3a35e2cd088bb886dc7d181eb51df64cb9ea1553b88867cba9bdb9492b196ccd` |
| `FR_calf.dae` | 900,315 | `9a25536958da92fd9a18eac178bd569ae97725c42af9ea1915ae25d3d5240b0d` |
| `FR_foot.dae` | 928,244 | `de8388327b9ecd0b022b1d9b1d3e617fce402a33cf6b22697c8bb2cd76d0298d` |
| `RL_hip.dae` | 244,024 | `68d92085b787fce9dc0b2b8bf17b736a495cb14d182ce10d7004b3259db2fb42` |
| `RL_thigh.dae` | 776,297 | `fcc47c4b24c4aa47e243158a64664c01752fe620d463ee95104c06d82a0a89cc` |
| `RL_calf.dae` | 926,162 | `cf4dae4597684c197b5def5c40078e3b51a7c1da2f56485f1dafd6943fa962d4` |
| `RL_foot.dae` | 962,149 | `56f9a187a365be3e27ccfa43d0d8a5620ac8d3fb9b74811a75c76b9992a708eb` |
| `RR_hip.dae` | 245,203 | `4978221ef20418eb05d22f7692808286be2c2120b83bd5dc58169d0c36204075` |
| `RR_thigh.dae` | 776,569 | `057c7c299aaa27c7ede7b8c5179c298f59124cdc4cf50f97636c2df21cd1f8db` |
| `RR_calf.dae` | 900,315 | `9a25536958da92fd9a18eac178bd569ae97725c42af9ea1915ae25d3d5240b0d` |
| `RR_foot.dae` | 928,244 | `1efbcda0413574a8903bde0ecb24727921d77ffb20a2f5bdb7376f7c10a1c572` |

### Reference SHA-256 Checksums — MJCF Visual Meshes (`b2w_mjcf/assets/`, 28 files, 32.13 MiB)

| File | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `base_link.obj` | 17,157,328 | `b8eb8598b1a3ac8d42020fde4202b0cda505ae9e89f977be5408de63e7b5d138` |
| `logo_left.obj` | 280,832 | `695e824930ac28828cdb723a4fc15e323c9f9ffc84fd5caa465806bf0a75f896` |
| `logo_right.obj` | 281,671 | `e044dd85cb16c6eb51f3f42bad9b935049b63d7070b760d18638364204ec590a` |
| `unitree_ladar.obj` | 9,571 | `d4d1db2eb911cad09a8509afa6f15d5b167251d66b79f46e7c13cc7ea04afe6c` |
| `f_dc_link.obj` | 3,117 | `20ecdec2d7ed95c9fb75acf6b24b84fd1dc25f1b52fc08a13ae5b4bdf2e65074` |
| `r_dc_link.obj` | 3,045 | `cc9c25a320191caf59acd808ae60a3f5e1b5fe588b1ce1f04b95987233ba3a02` |
| `f_oc_link.obj` | 7,923 | `3e0f1e3ced2dbf0803906fb9b67ad9c471cbcacfbf760b00844947d85800063c` |
| `r_oc_link.obj` | 8,007 | `5d3b6fc9442d38e537b85a383ce7cc9c091c48968f4ff53b65cc79678f900d93` |
| `FL_hip.obj` | 173,759 | `1167328d99acc0058c0550bf5f00f9711fc81a91e1ecfe0204e5ef1133b07874` |
| `FL_thigh.obj` | 676,566 | `397dbf439a4f5c9d79a646d2db732b05d5232b2614bbc1ee934ce084ad104fd2` |
| `FL_thigh_protect.obj` | 420,218 | `4e30789b1f8d038e877d209274921adc33a7dbb47c1d0fe9bd3612129353f9af` |
| `FL_calf.STL` | 2,041,384 | `13f4d59bccf7fadd4f4f779cf3f7c9a0fca210018b65f8af8b420c3051cce447` |
| `FL_wheel.STL` | 263,984 | `c756f5c79c0e840c91169b6beac7f6e081b4d1cb0532d586abb1db953fd8811f` |
| `FR_hip.obj` | 173,226 | `6e9b9811869b40a8945b2937f5442985544f671fa3f5b120af08245eff07890f` |
| `FR_thigh.obj` | 1,561,606 | `df5df734cd709a6afe6ebeb91afd3a5fb4ab0732726df8013ccb258ac44f2525` |
| `FR_thigh_protect.obj` | 420,972 | `05f04a1026dae8d534e88aa6f85e4be8b20b7cea88f9fd42aa19fe40912311c1` |
| `FR_calf.STL` | 1,979,584 | `25bb9d923f20350b82243c16b780883b17207df7800be099b83358ce494d6a58` |
| `FR_wheel.STL` | 263,984 | `d85ad60f4d30eb073336c1f2ecbc19ba350d901f4b0de653690f33dd6d17778a` |
| `RL_hip.obj` | 170,245 | `04304bef44f50f70ffcc8db70125d574320f3c34cc9dd2ac24a4792a8bc98973` |
| `RL_thigh.obj` | 676,566 | `397dbf439a4f5c9d79a646d2db732b05d5232b2614bbc1ee934ce084ad104fd2` |
| `RL_thigh_protect.obj` | 420,218 | `4e30789b1f8d038e877d209274921adc33a7dbb47c1d0fe9bd3612129353f9af` |
| `RL_calf.STL` | 2,041,384 | `6be9fd064e8bbc72d86f8047a82d9b788b60e58842e9d17efc040105a92b2ead` |
| `RL_wheel.STL` | 263,984 | `1b032811cda44f156870e3f6b39e92f3701e93e000dfcc2dcc05895725684303` |
| `RR_hip.obj` | 170,361 | `647c8d23ac4f6fb5d39abc06eda571a7043eece2162ad934b5b7b23e23f4687c` |
| `RR_thigh.obj` | 1,561,606 | `df5df734cd709a6afe6ebeb91afd3a5fb4ab0732726df8013ccb258ac44f2525` |
| `RR_thigh_protect.obj` | 420,972 | `05f04a1026dae8d534e88aa6f85e4be8b20b7cea88f9fd42aa19fe40912311c1` |
| `RR_calf.STL` | 1,979,584 | `245fe111bc8ab20ff7e0290b312f70cca73da9d1a5588923682f63276bafdf69` |
| `RR_wheel.STL` | 263,984 | `b82e44d23fbef9cc2c91e8711a805d7e8226b1dfb191f3794d6162d2a2167b0c` |
