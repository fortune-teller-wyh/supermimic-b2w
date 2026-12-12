# B2-W V4.4 单机转弯视频与代码

对应成片 B2W-V4.4-Jerk.mp4，SHA-256 为 7677293dc66267d90369e87096e11b8a67120d485c8e81a947df2d4b9578432e。

## 获取配套资源

V4.4 将内外侧步长差、轮速差和预测补偿结合，用于平地前进中的转向。当前仅完成仿真验证，未做实机测试。

在 MuJoCo 平地仿真中，前进速度指令为 0.8 m/s，10 档半径覆盖 0.8–20 m，每档各测一次左转和右转。20 条圆弧的轨迹误差 RMS 平均为 **1.08 cm**，背部测点垂直位移峰峰值平均为 **1.90 mm**，垂直 Jerk RMS 平均为 **3.49 m/s³**。 参见[逐项结果](../verified/main.json)。

[下载 60 秒演示视频](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v4.4.0/B2W-V4.4-Jerk.mp4) 或[下载完整复现包](https://github.com/fortune-teller-wyh/supermimic-b2w/releases/download/v4.4.0/B2W-V4.4-Jerk-code.zip)。建议将完整复现包解压到独立目录，再按下文操作。GitHub 自动生成的 Source code 压缩包不含 ONNX、网格和六段仿真记录。

若已检出 `v4.4.0`，也可在仓库根目录执行以下命令，仅补齐缺失的资源。需要 GitHub CLI 和 unzip。

~~~bash
gh release download v4.4.0 -R fortune-teller-wyh/supermimic-b2w -p B2W-V4.4-Jerk-code.zip
echo "976e0c6ccb266954092e8d41fb2951a1e49165efd425b3efc7d2ba0a4991c901  B2W-V4.4-Jerk-code.zip" | sha256sum -c - &&
  unzip -n B2W-V4.4-Jerk-code.zip 'b2w_v4/ckpt_000400.onnx' 'assets/b2w_mjcf/assets/*' 'verified/*/*.npz'
~~~

复测时请显式传入 `mixed`。本版只附带融合策略参数，省略模式参数会尝试加载未随包提供的纯步长差分参数。

## 重现 60 秒视频

在 Linux x86-64 下解压，使用 Python 3.11、g++、OpenMP、EGL、FFmpeg、Noto Sans CJK 和 DejaVu Sans。从解压根目录执行以下命令。

~~~bash
python -m pip install -r b2w_v4/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. MUJOCO_GL=egl
bash b2w_v42/build.sh
bash b2w_v44/build.sh
python solo/solo.py
~~~

视频写入 solo/B2W-V4.4-Jerk.mp4。若只想预览，给最后一条命令加 --preview。脚本按 50 帧/秒原速渲染，使用 verified 下六段 V4.4 仿真记录，片尾汇总取自 verified/main.json 中的二十条圆弧。背部垂直 jerk 由测点垂直速度按 50 Hz 二阶后向差分计算，未滤波。图表固定在 ±100 m/s³，每格 50 m/s³。不同机器、驱动和编码器可能造成画面及文件散列值差异。

## V4.4 模型与训练

b2w_v44/controller.py 中的 Turn('mixed') 是融合策略入口，读取 b2w_v44/mixed.json 和 b2w_v43/turn43.json。b2w_v42、b2w_v41 和 b2w_v4 中的代码及资源供控制、仿真、轨迹和画面绘制使用。保留原始模块路径，便于直接导入。组件中的其他控制模式不属于本包的复现范围。

~~~bash
python -m b2w_v44.evaluate replay mixed
python -m b2w_v44.train experiment/train
python -m b2w_v44.refine experiment/refine
~~~

第一条命令在仿真中复测融合策略，其余两条用于重训。重新训练的融合参数输出到 experiment/refine/mixed.json。渲染成片不需要重新训练。此包仅用于仿真，不含实机控制接口。
