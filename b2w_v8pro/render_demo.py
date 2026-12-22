"""Generate publication-grade comparison plots and 1080p 500 Hz Real2Sim showcase MP4 for SuperMimic B2-W v8PRO."""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from b2w_v41.sweep import smooth
from b2w_v8pro.benchmark import StatefulSession
from b2w_v8pro.collect import PIVOT_HZ, ROLL_HZ
from b2w_v8pro.sim_real2sim import (
    NOMINAL_COM_X_DELTA,
    NOMINAL_DELAY_TICKS,
    NOMINAL_GYRO_BIAS,
    NOMINAL_IMU_RPY_DEG,
    NOMINAL_MU,
    NOMINAL_WHEEL_DAMPING,
    NOMINAL_WHEEL_FRICTION,
    Real2SimCfg,
    _rot_rp,
    build_command_profile,
    make_env_500hz,
    step_500hz_with_metrics,
)

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent


def trace_episode(model_path: str, cmd: np.ndarray, pivot: bool = False, push_events=()):
    cfg = Real2SimCfg(
        wheel_kd=10.0,
        wheel_frictionloss=NOMINAL_WHEEL_FRICTION,
        wheel_damping=NOMINAL_WHEEL_DAMPING,
        com_x_delta=NOMINAL_COM_X_DELTA,
        mu=NOMINAL_MU,
        delay_ticks=NOMINAL_DELAY_TICKS,
        gyro_bias=NOMINAL_GYRO_BIAS,
        imu_rpy_deg=NOMINAL_IMU_RPY_DEG,
        sensor_noise=False,
        push_events=list(push_events),
    )
    env, meta = make_env_500hz(cfg, seed=2026)
    env.reset(0.0, 0.0, lidar_seed=2026)
    sess = StatefulSession(model_path)
    sess.delay_ms = 8.0
    R_imu = _rot_rp(math.radians(cfg.imu_rpy_deg[0]), math.radians(cfg.imu_rpy_deg[1]))
    g_bias = np.asarray(cfg.gyro_bias, dtype=np.float64)
    push_map = {si: (dvx, dvy) for si, dvx, dvy in cfg.push_events}

    prev = np.zeros(16)
    hist = np.zeros((20, 57), dtype=np.float32)
    imu_acc = env.data.sensor("imu_acc").data

    ts, vx_c, vx_a, wz_c, wz_a, tilts, calf0, c4s, qpos_log = [], [], [], [], [], [], [], [], []
    for j, c in enumerate(cmd[1:]):
        s = env.read_state()
        w_obs = (R_imu @ s["w_b"] + g_bias).astype(np.float32)
        g_obs = (R_imu @ s["g_b"]).astype(np.float32)
        acc_obs = (R_imu @ imu_acc).astype(np.float32)
        obs = np.concatenate((s["q_leg"], s["qd_leg"], s["qd_whl"], w_obs, g_obs, acc_obs, prev, c)).astype(np.float32)
        if j == 0:
            hist[:] = obs
        else:
            hist[:-1] = hist[1:]
            hist[-1] = obs
        ctx = np.zeros(95, dtype=np.float32)
        hz = PIVOT_HZ if pivot else ROLL_HZ
        ph = 2.0 * math.pi * 0.02 * j * hz
        ctx[:4] = [math.sin(ph), math.cos(ph), float(pivot), 0.0]
        act = sess.run(None, {"history": hist[None], "context": ctx[None]})[0][0].astype(np.float64)
        sm_m = step_500hz_with_metrics(env, meta, act, prev, cfg.delay_ticks, push_dv=push_map.get(j))
        prev = act
        st = env.read_state()
        R = st["R"]
        ts.append((j + 1) * 0.02)
        vx_c.append(float(c[0]))
        vx_a.append(float((R.T @ st["v"])[0]))
        wz_c.append(float(c[2]))
        wz_a.append(float(st["w_w"][2]))
        tilts.append(float(math.degrees(math.acos(np.clip(R[2, 2], -1.0, 1.0)))))
        calf0.append(float(st["q_leg"][8]))
        c4s.append(100.0 * float(sm_m["touch4_frac"]))
        qpos_log.append(env.data.qpos.copy())
    env.close()
    return dict(
        t=np.asarray(ts), vx_c=np.asarray(vx_c), vx_a=np.asarray(vx_a),
        wz_c=np.asarray(wz_c), wz_a=np.asarray(wz_a),
        tilt=np.asarray(tilts), calf=np.asarray(calf0), c4=np.asarray(c4s),
        qpos=np.asarray(qpos_log),
    )


def make_comparison_figure():
    v8_path = str(ROOT / "v8pro.onnx")
    rc6_path = str(REPO_ROOT / "v5/field/rc6.onnx")

    # 1. Low-speed straight 0.18 m/s
    cmd_low = build_command_profile(8.0, [(0.8, 6.4, 0.18, 0.0)], ramp_s=0.7)
    t_v8_low = trace_episode(v8_path, cmd_low)
    t_r6_low = trace_episode(rc6_path, cmd_low)

    # 2. Sustained turn vx=0.60, wz=+0.40 (teammate 214804 stress case)
    cmd_trn = build_command_profile(8.5, [(0.8, 6.8, 0.60, 0.0)], ramp_s=0.8)
    tt = np.arange(len(cmd_trn)) * 0.02
    cmd_trn[:, 2] = (0.40 * smooth((tt - 1.8) / 0.6) * smooth((6.3 - tt) / 0.6)).astype(np.float32)
    t_v8_trn = trace_episode(v8_path, cmd_trn)
    t_r6_trn = trace_episode(rc6_path, cmd_trn)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.8), dpi=150)
    fig.patch.set_facecolor("#0B1622")
    for ax in axes.ravel():
        ax.set_facecolor("#122334")
        ax.grid(True, color="#243B53", linewidth=0.7, alpha=0.8)
        ax.tick_params(colors="#CBD5E1", labelsize=9.5)
        for sp in ax.spines.values():
            sp.set_color("#334E68")

    # Panel 1: Low-speed velocity tracking (0.18 m/s under 4-5.5 Nm stiction)
    ax = axes[0, 0]
    ax.plot(t_v8_low["t"], t_v8_low["vx_c"], "--", color="#94A3B8", lw=1.6, label="Command (0.18 m/s)")
    ax.plot(t_r6_low["t"], t_r6_low["vx_a"], color="#F97316", lw=1.6, alpha=0.9, label="V5 RC6 (kd=10)")
    ax.plot(t_v8_low["t"], t_v8_low["vx_a"], color="#38BDF8", lw=2.1, label="v8PRO (kd=10)")
    ax.set_title("Low-Speed Velocity Tracking (Real2Sim 500 Hz, 4-5.5 N·m Stiction)", color="#F8FAFC", fontsize=11, fontweight="bold")
    ax.set_ylabel("Forward Speed vx (m/s)", color="#E2E8F0")
    ax.legend(facecolor="#0F172A", edgecolor="#334E68", labelcolor="#F8FAFC", fontsize=8.8)

    # Panel 2: Straight-line calf oscillation (micro-stepping suppression)
    ax = axes[0, 1]
    ax.plot(t_r6_low["t"], t_r6_low["calf"], color="#F97316", lw=1.5, alpha=0.9, label="V5 RC6 FL_calf (micro-stepping)")
    ax.plot(t_v8_low["t"], t_v8_low["calf"], color="#34D399", lw=2.1, label="v8PRO FL_calf (pure rolling)")
    ax.set_title("Straight-Line Calf Micro-Stepping Elimination (0.18 m/s)", color="#F8FAFC", fontsize=11, fontweight="bold")
    ax.set_ylabel("FL Calf Angle (rad)", color="#E2E8F0")
    ax.legend(facecolor="#0F172A", edgecolor="#334E68", labelcolor="#F8FAFC", fontsize=8.8)

    # Panel 3: Sustained turn body tilt (vx=0.60, wz=+0.40)
    ax = axes[1, 0]
    ax.plot(t_r6_trn["t"], t_r6_trn["tilt"], color="#F97316", lw=1.7, label=f"V5 RC6 (peak {t_r6_trn['tilt'].max():.2f}°)")
    ax.plot(t_v8_trn["t"], t_v8_trn["tilt"], color="#38BDF8", lw=2.1, label=f"v8PRO (peak {t_v8_trn['tilt'].max():.2f}°)")
    ax.set_title("Sustained Turn Body Tilt (vx=0.60 m/s, wz=+0.40 rad/s)", color="#F8FAFC", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)", color="#E2E8F0")
    ax.set_ylabel("Body Tilt (deg)", color="#E2E8F0")
    ax.legend(facecolor="#0F172A", edgecolor="#334E68", labelcolor="#F8FAFC", fontsize=8.8)

    # Panel 4: Sustained turn yaw-rate tracking
    ax = axes[1, 1]
    ax.plot(t_v8_trn["t"], t_v8_trn["wz_c"], "--", color="#94A3B8", lw=1.6, label="Command wz (+0.40 rad/s)")
    ax.plot(t_r6_trn["t"], t_r6_trn["wz_a"], color="#F97316", lw=1.6, alpha=0.9, label="V5 RC6")
    ax.plot(t_v8_trn["t"], t_v8_trn["wz_a"], color="#34D399", lw=2.1, label="v8PRO")
    ax.set_title("Sustained Turn Yaw-Rate Tracking (Real2Sim 500 Hz)", color="#F8FAFC", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)", color="#E2E8F0")
    ax.set_ylabel("Yaw Rate wz (rad/s)", color="#E2E8F0")
    ax.legend(facecolor="#0F172A", edgecolor="#334E68", labelcolor="#F8FAFC", fontsize=8.8)

    plt.tight_layout(pad=1.5)
    out_png = ROOT / "results/v8pro_vs_rc6_curves.png"
    fig.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved comparison plot ->", out_png)


def render_showcase_mp4():
    v8_path = str(ROOT / "v8pro.onnx")
    clips = [
        ("1/4  Low-Speed Pure Rolling (0.18 m/s, 4-5.5 Nm Stiction)",
         build_command_profile(6.0, [(0.6, 5.2, 0.18, 0.0)], ramp_s=0.6), False, []),
        ("2/4  Sustained Turn & Push Recovery (0.50 m/s, wz=+0.40 + Push)",
         None, False, [(145, 0.0, -0.35)]),
        ("3/4  Teleop W+Q -> Q Skid-Turn Transition (pivot=0 Safety)",
         None, False, []),
        ("4/4  Stationary Auto-Pivot 1.6 Hz Gait (vx=0, wz=-0.50)",
         build_command_profile(5.5, [(0.6, 4.8, 0.0, -0.50)], ramp_s=0.45), True, []),
    ]
    # Fill custom commands for clips 2 and 3
    c2 = build_command_profile(6.5, [(0.6, 5.8, 0.50, 0.0)], ramp_s=0.7)
    t2 = np.arange(len(c2)) * 0.02
    c2[:, 2] = (0.40 * smooth((t2 - 1.2) / 0.5) * smooth((5.4 - t2) / 0.5)).astype(np.float32)
    clips[1] = (clips[1][0], c2, False, clips[1][3])

    c3 = build_command_profile(6.0, [(0.6, 2.8, 0.22, 0.0)], ramp_s=0.5)
    t3 = np.arange(len(c3)) * 0.02
    c3[:, 2] = (0.35 * smooth((t3 - 1.0) / 0.45) * smooth((5.2 - t3) / 0.45)).astype(np.float32)
    clips[2] = (clips[2][0], c3, False, [])

    env, _ = make_env_500hz(Real2SimCfg(wheel_kd=10.0, sensor_noise=False), seed=1)
    W, H = 1280, 720
    out_mp4 = ROOT / "work/B2W-v8PRO-Real2Sim.mp4"
    out_mp4.parent.mkdir(exist_ok=True, parents=True)

    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "50",
            "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20",
            "-movflags", "+faststart", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    font = ImageFont.load_default()
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(env.model, cam)
    cam.distance = 2.25
    cam.elevation = -22
    cam.azimuth = 132

    with mj.Renderer(env.model, height=H, width=W) as renderer:
        for title, cmd, is_piv, pushes in clips:
            tr = trace_episode(v8_path, cmd, pivot=is_piv, push_events=pushes)
            for k in range(len(tr["t"])):
                env.data.qpos[:] = tr["qpos"][k]
                mj.mj_forward(env.model, env.data)
                cam.lookat[:] = [env.data.qpos[0], env.data.qpos[1], 0.45]
                renderer.update_scene(env.data, camera=cam)
                im = Image.fromarray(renderer.render())
                dr = ImageDraw.Draw(im)
                dr.rectangle((18, 16, 820, 108), fill=(11, 22, 34))
                dr.text((32, 26), f"SuperMimic B2-W v8PRO  |  500 Hz Real2Sim (wheel_kd=10.0, delay=8ms)", fill=(91, 229, 198), font=font)
                dr.text((32, 50), title, fill=(242, 247, 250), font=font)
                dr.text(
                    (32, 74),
                    f"t={tr['t'][k]:4.2f}s  vx={tr['vx_a'][k]:+.2f}/{tr['vx_c'][k]:+.2f} m/s  "
                    f"wz={tr['wz_a'][k]:+.2f}/{tr['wz_c'][k]:+.2f} rad/s  tilt={tr['tilt'][k]:4.2f} deg  4-wheel={tr['c4'][k]:5.1f}%",
                    fill=(255, 193, 125),
                    font=font,
                )
                proc.stdin.write(im.tobytes())
    proc.stdin.close()
    proc.wait(timeout=30)
    env.close()
    print("Rendered MP4 ->", out_mp4, f"({out_mp4.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    make_comparison_figure()
    render_showcase_mp4()
