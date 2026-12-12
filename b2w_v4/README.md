# B2-W V4 轮腿协同控制

[60 秒演示](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v4.0.0/B2W-V4-60s.mp4) · [完整视频](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v4.0.0/B2W-V4.mp4) · [分地形观测记录](results/terrain.md)

V4 组合了 V3.2 第 400 轮行驶模型、V3.4 的轮位对齐和 V3.5 的 39 参数原地转向策略。控制频率为 50 Hz，MuJoCo 物理积分频率为 400 Hz。以下命令在仓库根目录运行，参考环境为 Linux 和 Python 3.11，无需启动 Isaac Lab。

## 准备模型与环境

```bash
python -m pip install -r b2w_v4/requirements.txt
curl -fL https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v4.0.0/ckpt_000400.onnx -o b2w_v4/ckpt_000400.onnx
echo "6a2ac0dcb125856ef0ddbe8a91fd73a1d67623c1001210701845017935fcaf5d  b2w_v4/ckpt_000400.onnx" | sha256sum -c -
python assets/fetch_official_meshes.py --only mjcf
```

## 复现地形测试

```bash
python -m b2w_v4.backtest logs/b2w_v4/reference 1.0
python -m b2w_v4.backtest logs/b2w_v4/fast 1.30
```

两组各含 12 段地形和一次平地原地转向。倍率仅改变前向行驶指令。每组在输出目录的 `data/` 下保存逐场景轨迹和 `metrics.json`。检查每项的 `valid`，可与[原速](results/terrain-100.json)和[提速](results/terrain-130.json)的记录对照。行驶均速取各自 NPZ 的 `speed[start:stop]` 平均值，跨地形汇总时各段等权，排除转向。

## 验证控制器

```bash
python -m b2w_v4.evaluate logs/b2w_v4/main
python -m b2w_v4.evaluate logs/b2w_v4/stress --mu 0.65 --noise
python -m b2w_v4.verify logs/b2w_v4/main logs/b2w_v4/stress
```

[常规组](results/main.json)和[低摩擦加噪组](results/stress.json)各 16 项均通过。只跑单项可执行 `python -m b2w_v4.evaluate logs/b2w_v4/corner --only route_90`。完整验收要求目录含全部 16 项。每个场景独立初始化，衔接动作之间不重置物理状态。不同硬件及接触求解版本可能产生数值差异。

## 接口与边界

入口为 b2w_v4.controller.V4.control，输入为当前观测、地形扫描、前一帧指令、未来 10 帧目标和原地转向模式标志。控制指令按前向速度、横向速度、偏航角速度、机身高度排列，单位为 SI。输出为 16 维归一化动作。每个新回合先调用 reset。只运行 ONNX 不会包含轮位对齐、转向或模式衔接。

- 行驶使用扫描与镜像动作融合。在连续弯道中根据累积指令角与当前朝向修正角速度，修正幅度不超过 0.22 rad/s。
- 原地转向读取仿真位姿和速度，使用对角交替支撑。通过预设指令段显式选择模式。切换时要求速度指令为零，用 12 个控制周期做余弦过渡。实测切换速度另行检查。
- 原地转向限平地，未验证在障碍上切换、实机状态估计、硬件延迟或导航自主决策。V4 是组合策略，未重新训练行驶网络。
- 主测试采用摩擦系数 0.90 和干净扫描。压力测试采用 0.65 和 realistic 扫描，种子 0。原地转向本身不依赖扫描。两档仅代表选定的仿真工况。

## 渲染提速版视频

先完成提速组地形测试。需要 FFmpeg、ffprobe、EGL 渲染设备和 Ubuntu 的 Noto Sans CJK、DejaVu Sans 字体。

```bash
export MUJOCO_GL=egl
O=logs/b2w_v4/fast
mkdir -p "$O/side"
python -m b2w_v4.backfilm "$O" render {0..12}
python -m b2w_v4.backhud "$O" compose {0..12}
python -m b2w_v4.backhud "$O" short 0 1 2 3 5 7 11 12
python -m b2w_v4.backjoin "$O" full
python -m b2w_v4.backjoin "$O" short
```

输出为 `B2W-V4-back-full.mp4` 和 `B2W-V4-back-60s.mp4`，均为 1920 × 1080、25 fps、原速回放。每两步控制状态取一帧，镜头仅水平跟随。绿色测点位于背部安装点，曲线显示升降、横滚、俯仰和垂直加速度。

## 数据

每个 results.json 保存逐场景指标，每个 NPZ 保存控制周期的关节和基座状态、指令、动作、轮心坐标投影、轴距、净空及姿态等。转向误差按转向段的展开角增量与指令积分比较，整段返程航向与回到起点的距离另计。障碍检查以最后一只轮胎后缘越过指定末端为准，斜交路缘按法向距离计算。碎石与波浪地形检查的是规定路段结束线。各项阈值详见 verify.py。机器人几何和网格来源及授权见 assets 目录。
