# B2-W `v8PRO` · 500 Hz Real2Sim 轮足平滑控制与真机部署栈

`b2w_v8pro/` 是面向宇树 **Unitree B2-W** 真机底层参数（500 Hz ZMQ 控制环、腿部 `Kp=1000 / Kd=10`、轮毂速度 PD `Kp=0 / Kd=10`、实测轮毂静摩擦与前后轴重心偏置）全面审计并重构的新一代策略与部署栈。

- **发布资产（GitHub Release `v8PRO`）**：
  - ONNX 策略权重 [`v8pro.onnx`](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v8PRO/v8pro.onnx)（`2,389,408 B`，SHA-256 `ed8471b815ca1e5b1285aca69c3dfd9618e6d5b3c837cf45befed1b91f89baf6`）
  - 500 Hz 现场即用部署包 [`B2W-v8PRO-Field-Deploy-500Hz.zip`](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v8PRO/B2W-v8PRO-Field-Deploy-500Hz.zip)
  - 500 Hz Real2Sim 4 场景演示视频 [`B2W-v8PRO-Real2Sim.mp4`](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v8PRO/B2W-v8PRO-Real2Sim.mp4)
- **一键拉取并校验权重**：
  ```bash
  python b2w_v8pro/fetch_weights.py
  ```

---

## 1. 代码与模型缺陷审计总览（10 项核心修复）

`v8PRO` 针对 `V4.4` / `V5 RC6` 与历史 500 Hz 部署脚本暴露出的实机问题，逐项完成了根因定位与闭环修复：

| 编号 | 历史版本缺陷 | `v8PRO` 修复方案 | 实测收益 |
| :--- | :--- | :--- | :--- |
| **M1a** | `forecast` 延迟补偿头基于 400 Hz 无摩擦 `kd=1` 训练，真机 `kd=10` 下 `delay_ms > 10` 时易发散 | 使用 500 Hz Real2Sim (`kd=10`) 轨迹重训 `ForecastV8`（`val_mae=0.0121` vs persistence `0.0257`） | 16 ms 延迟套件 `contact4` 由 `84.94% → 100.0%`，`vx_ratio` `0.806 → 0.978` |
| **M1b** | 状态化航向偏航补偿器在 `vx < 0.28 m/s` 时被强制关断，整个键盘低速遥操作与倒车区间完全失效 | 放宽至双向 `|vx| >= 0.06` 或 `|wz| >= 0.08` 激活，静站 `gz` 偏置限幅扩至 `±0.010 rad/s`（覆盖真机实测 `0.0075 rad/s`） | 非对称摩擦 14 s 偏航误差 `1.661° → 0.429°`（turn-gate） |
| **M1c** | `Predict` 与 `Height` 预测头仅对正向 `vx > 0.15/0.20` 开启，倒车与慢速完全无补偿 | 重训双向 `PredictV8`（`val_rmse=0.0545`）与 `HeightV8`（`val_mm=0.272 mm`），门控降为 `|vx| >= 0.08/0.10` | 倒车 `vx_rmse` `0.0203 → 0.0076 m/s`，`vx_ratio` `0.951 → 0.996` |
| **M2** | 低速轮毂静摩擦导致 10–15% 速度拖尾（`RC6` 实测 `vx_ratio = 0.87`） | C++ Teacher 轮毂前馈静摩擦/粘滞补偿 + ONNX `memory[:,4:5]` 带防打滑保护与停车清零的纵向低速 PI（`|vx| <= 0.45 m/s`） | 低速直行 `vx_ratio` `0.871 → 0.985`，`vx_rmse` `0.0804 → 0.0054 m/s`（**14.9×**） |
| **M3** | 直行时仍残留 3.56 Hz 节律性小碎步（`calf_ptp = 0.155 rad`），导致腿部高频抖动与四轮瞬时离地 | `roll_v8pro.cc` 引入 `turn_intent` 直行小碎步抑制 + 高速缓弯平滑卸载（`|v| >= 0.42`）+ 30% `turn-gate` 随机化训练 | 低速直行 `calf_ptp` `0.1549 → 0.0220 rad`（**7.0× 平顺**），`contact4` `94.98% → 100.0%` |
| **M4** | 旧发送端在键盘原地转向 `Q`/`E` 时硬编码 `ctx[0,2]=0`，策略未进入 pivot 模式，转向严重超调（指令 `0.35` 实转 `0.652`） | 双重修复：发送端新增 `PivotScheduler`（`--pivot-mode auto`）自动切换 pivot 状态，同时训练策略原生支持零速差速转向 | `skid_turn_wz_rmse` `0.3492 → 0.0545 rad/s`（**6.4×**），`turn_tilt_max` `5.62° → 2.74°` |
| **C1** | 不同采集/通信后端混用 `perf_counter_ns()` 与 `monotonic_ns()` 时钟域 | 全部统一为 `time.monotonic_ns()`，消除延迟估计跳变 | 延迟监测与看门狗零时钟漂移 |
| **C2** | 默认 `--wheel-kd 5.0`（导致交接增益阶跃与动力偏软）、`--teleop-vy 0.10`（非转向轮 OOD 侧移指令）、硬编码单一 RC6 SHA | 默认更新为 `--wheel-kd 10.0`、`--teleop-vy 0.0`，支持 `KNOWN_MODEL_SHAS` / `SHA256SUMS` / `--expected-sha256` | 500 Hz 交接峰值力矩跳变 `1.69 → 0.351 N·m`（**4.8× 更柔顺**） |
| **C3** | `run_safe_return` 在 1.0 s 平滑回站期间未监测实时倾角 `tilt_deg` | 每个 2 ms tick 轮询 `read_state()`，超限时立即急停并关闭 ZMQ | 异常回站具备毫秒级倾角保护 |
| **C4–C6** | 500 Hz 环路内调用 `pickle` 做 roundtrip 序列化；`Transfer` 进入空闲态时单拍将轮速突降为 0；`tools/sim2sim_mujoco.py` 缺少 Real2Sim 参数 | 零 `pickle` 的 `adapter.action_to_fields()` + 双向平滑轮速斜坡（`150` 拍淡入 / `75` 拍淡出）+ `sim2sim_mujoco.py` 向后兼容扩展 | 500 Hz 环路零 GC/序列化抖动，CPU ORT 推理仅 **`0.119 ms` p50** |

---

## 2. ONNX 接口契约（与 RC6 100% 兼容）

`v8pro.onnx` 保持与 `rc6.onnx` 完全一致的有状态单图张量签名，可直接无缝替换：

| 方向 | 名称 | 形状 & 类型 | 说明 |
| :--- | :--- | :--- | :--- |
| Input | `history` | `[B, 20, 57]` `float32` | 20 帧 50 Hz 本体观测历史（关节角/速、角速度、重力投影、步态相、上一拍动作） |
| Input | `context` | `[B, 95]` `float32` | `[v_cmd, w_cmd, pivot_flag, h_offset, 91-pt scan]` |
| Input | `memory` | `[B, 25]` `float32` | 跨步内部状态（含航向积分、静站陀螺偏置、`memory[:,4:5]` 防打滑低速纵向 PI、`PredictV8`/`HeightV8` 状态） |
| Input | `delay_ms` | `[B, 1]` `float32` | 实测控制环路总延迟（ms），超过阈值自动启用 `ForecastV8` |
| Output | `action` | `[B, 16]` `float32` | 12 腿关节目标偏置 + 4 轮目标角速度（经比例系数映射后下发） |
| Output | `next_memory` | `[B, 25]` `float32` | 下一拍传入的持久化状态 |

---

## 3. 500 Hz Real2Sim 与全场景定量验证结果

![B2-W v8PRO vs V5 RC6 500 Hz Real2Sim 对比曲线](results/v8pro_vs_rc6_curves.png)

### 3.1 22 场景 × 4 工况 500 Hz Real2Sim 综合基准（88/88 全通过，0 跌倒）

原始数据见 [`results/real2sim_v8pro_vs_rc6.json`](results/real2sim_v8pro_vs_rc6.json)：

| 指标（`kd10_run_8ms` 主工况） | V5 RC6 | **`v8PRO`** | 提升倍数 / 变化 |
| :--- | :---: | :---: | :---: |
| 22 场景通过率（4 套合计 88 场景） | 88 / 88 | **88 / 88** | 0 失败 |
| 低速直行速度跟踪比 `low_straight_vx_ratio` | `0.8714` | **`0.9845`** | `+11.3%`（消除静摩擦拖尾） |
| 低速直行速度误差 `low_straight_vx_rmse` | `0.0804 m/s` | **`0.0054 m/s`** | **14.9× 降低** |
| 低速直行小腿抖动 `low_straight_calf_ptp` | `0.1549 rad` | **`0.0220 rad`** | **7.0× 更平顺（消除小碎步）** |
| 低速直行四轮同时接地率 `low_straight_contact4` | `94.98%` | **`100.0%`** | 全程稳态四轮贴地 |
| 14 s 非对称摩擦直行速度比 / 航向误差 | `0.8506` / `0.422°` | **`0.9865` / `0.442°`** | 速度精度大幅提升（turn-gate 下航向 `1.661° → 0.429°`） |
| 倒车速度跟踪比 / RMSE | `0.9512` / `0.0203` | **`0.9956` / `0.0076 m/s`** | **2.7× 降低** |
| 巡航速度 RMSE / 小腿峰峰值 | `0.0496` / `0.0914` | **`0.0165 m/s` / `0.0237 rad`** | **3.0× / 3.9× 改善** |
| 转向最大倾角 `turn_tilt_max` / `turn_wz_rmse` | `5.62°` / `0.1842` | **`2.74°` / `0.0510 rad/s`** | **2.1× 更稳 / 3.6× 更准** |
| 零速遥操作差速转向 `skid_turn_wz_rmse` (`tilt`) | `0.3492` (`2.96°`) | **`0.0545 rad/s` (`2.32°`)** | **6.4× 降低** |
| 外力推扰最大倾角 `push_tilt_max` | `4.68°` | **`3.95°`** | 更强抗扰裕度 |
| 轮毂 99 分位力矩 `all_wheel_tau_p99` | `10.93 N·m` | **`7.91 N·m`** | **降低 27.6%** |

其余 3 套 Real2Sim 工况汇总：
- **`kd10_turngate_8ms`**（相位门控开启）：`0/22` 失败，`vx_ratio=0.9873`，`vx_rmse=0.0061 m/s`，`contact4=100.0%`，`asym14s_heading_err=0.429°`（RC6 为 `1.661°`、`calf_ptp=0.202 rad`）。
- **`kd8_run_8ms`**（轮毂阻尼失配 `kd=8`）：`0/22` 失败，`vx_ratio=0.9726`，`contact4=100.0%`，`turn_tilt_max=2.58°`（RC6 为 `7.39°`）。
- **`kd10_run_16ms_forecast`**（16 ms 延迟激活 `ForecastV8`）：`0/22` 失败，`vx_ratio=0.9783`，`contact4=100.0%`（RC6 降至 `84.94%`），`turn_tilt_max=2.34°`，`asym14s_heading_err=0.373°`。

### 3.2 40 场景标准 500 Hz（`kd=10`）、15 场景地形/原地转与 Plan-A 交接验证

原始数据见 [`results/standard40_500hz.json`](results/standard40_500hz.json) 与 [`results/handover_and_terrain_500hz.json`](results/handover_and_terrain_500hz.json)：

| 验证项 | V5 RC6 | **`v8PRO`** |
| :--- | :---: | :---: |
| 20 条标准 0.8 m/s 圆弧均值：`path_cm` / `height_mm` / `jerk50` / `wz_rmse` | `7.86 cm` / `12.07 mm` / `11.17` / `0.1117` | **`4.89 cm` / `3.90 mm` / `4.81 m/s³` / `0.0502`** |
| 20 条圆弧最差项：`path_cm` / `height_mm` / `jerk50` | `12.62 cm` / `14.71 mm` / `18.67` | **`6.65 cm` / `8.27 mm` / `10.91 m/s³`** |
| 15 场景 Pivot + 复杂地形（500 Hz Real2Sim `kd=10`，含 `route_90`/`route_180`/14 cm 高坎/斜坡/碎石） | — | **15 / 15 全通过（0 失败）** |
| 500 Hz Plan-A 站立交接：`first_delta_nm` / **`max_handover_delta_nm`** / `handover_tilt` / `min_touch` | `0.0` / `1.69 N·m` / — / `4` | **`0.0` / `0.351 N·m` / `0.97°` / `4`** |
| CPU ONNX Runtime 单步延迟（48 组一致性向量误差 `0`） | — | **`cold=0.145 ms`, `p50=0.119 ms`, `p99=0.128 ms`** |

---

## 4. 离线复现与测试命令

```bash
# 1. 下载并校验 v8PRO 权重（写入 b2w_v8pro/v8pro.onnx）
python b2w_v8pro/fetch_weights.py

# 2. 运行 500 Hz 部署栈自检 + 完整单元测试（含 ORT 精度/延迟、零 pickle、双向轮速斜坡、PivotScheduler、SafeReturn 倾角保护与 dry-run ZMQ 回环）
python b2w_v8pro/deploy_500hz/selftest.py
python -m unittest b2w_v8pro/deploy_500hz/test_v8pro_deploy.py -v

# 3. （可选）从零复现 C++ Teacher、DAgger 采样、GPU 训练、基准评测与 4 场景演示视频（需 Linux + MuJoCo + PyTorch CUDA）
bash b2w_v8pro/build.sh
python b2w_v8pro/collect.py shards valid 128 16 400000
python b2w_v8pro/collect.py shards data 1152 16 100000
python b2w_v8pro/train.py backbone d0_v8 12000 0.0012 data
python b2w_v8pro/collect.py shards dagger1 896 16 200000 b2w_v8pro/work/d0_v8.onnx 0.35
python b2w_v8pro/train.py backbone d1_v8 15000 0.0008 data,dagger1 b2w_v8pro/work/d0_v8.pt
python b2w_v8pro/collect.py heads motion b2w_v8pro/work/d1_v8.onnx 576 16
python b2w_v8pro/train.py predict d1_v8
python b2w_v8pro/collect.py heads height b2w_v8pro/work/p100_v8pro.onnx 384 16
python b2w_v8pro/train.py finalize
python b2w_v8pro/benchmark.py --v8pro b2w_v8pro/v8pro.onnx --workers 8
MUJOCO_GL=egl python b2w_v8pro/render_demo.py
```

---

## 5. 真机 500 Hz Plan-A 上机操作指南

> **安全边界**：切勿改动机载 `motor.py`；首次上电或更换策略前，务必先完成静站抓包检查与 `--mode dry-run` 验证，全程准备硬件急停遥控器。

```bash
# Step 1: 上机前离线自检（验证 SHA-256、48 组 parity 向量与 CPU 推理耗时）
python b2w_v8pro/deploy_500hz/selftest.py

# Step 2: 机器狗由原厂站立程序站稳后，先仅订阅抓包校验关节序号与 IMU 静偏置，并导出 standing snapshot
python b2w_v8pro/deploy_500hz/check_captured_stand.py --prefix stand_now

# Step 3: ZMQ 离线干跑（不发布任何电机指令）
python b2w_v8pro/deploy_500hz/v8pro_sender_500hz.py \
  --mode dry-run \
  --model b2w_v8pro/v8pro.onnx \
  --duration-s 3.5 \
  --wheel-ramp

# Step 4: 确认无误后进入真机 500 Hz 键盘遥操作（默认 wheel-kd=10.0, teleop-vy=0.0, pivot-mode=auto）
# 键位：W/S 前进后退 | Q/E 自动切换原地转向（支持行进间微调与静止自动进入 pivot）| Space 急停清零 | Esc 倾角监测平滑回站
python b2w_v8pro/deploy_500hz/v8pro_sender_500hz.py \
  --mode teleop \
  --allow-motion \
  --model b2w_v8pro/v8pro.onnx \
  --standing-snapshot stand_now_standing_snapshot.json \
  --wheel-kd 10.0 \
  --wheel-ramp \
  --pivot-mode auto
```
