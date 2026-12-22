"""500 Hz Real2Sim DAgger & Downstream Head Data Collector for SuperMimic B2-W v8PRO."""
from __future__ import annotations

import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from tools import sim2sim_mujoco as sm
from b2w_v4.scenes import scenes
from b2w_v41.sweep import smooth
from b2w_v8pro.sim_real2sim import (
    Real2SimCfg,
    ZERO_SCAN,
    _rot_rp,
    make_env_500hz,
    step_500hz_with_metrics,
)
from b2w_v8pro.teacher import TurnV8Pro

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
BANK = scenes()
TERRAIN = [
    "low_threshold", "high_threshold", "asym_gravel", "steps_updown", "gravel_ramp_9deg",
    "discrete_bumps", "double_oblique_curbs", "compound_waves_bumps", "flat_fwd_bwd",
]
PIVOT = ["pivot_360", "pivot_90", "pivot_switch", "pivot_reverse", "route_90", "route_180"]
ROLL_HZ = float(json.loads((REPO_ROOT / "b2w_v44/mixed.json").read_text())["x"][0])
PIVOT_HZ = float(json.loads((REPO_ROOT / "b2w_v4/policy.json").read_text())["frequency"])
NOISE = np.r_[[0.0008] * 12, [0.012] * 12, [0.035] * 4, [0.003] * 3, [0.0015] * 3, [0.065] * 3]


def route_v8pro(seed: int):
    """Multi-regime command generator:
      42% Real-world teleop (low-speed straight, stop-go, turns, reverse, quiet-launch, skid-turn transitions)
      40% High-speed rolling / arcs / S-turns / weaves (0.32 - 0.94 m/s)
      10% Pivot scenes
       8% Terrain scenes
    """
    rng = np.random.default_rng(seed)
    bucket = seed % 100

    if bucket >= 90:
        name = str(rng.choice(PIVOT))
        _, _, c, span = BANK[name]
        c = c.copy()
        c[:, 2] *= rng.choice([-1.0, 1.0]) * rng.uniform(0.65, 1.0)
        return name, c, span

    if bucket >= 82:
        name = str(rng.choice(TERRAIN))
        _, _, c, span = BANK[name]
        return name, c.copy(), span

    if bucket < 42:
        sub = bucket % 7
        t = np.arange(501) * 0.02  # 10.0 s
        c = np.zeros((len(t), 4), dtype=np.float32)
        c[:, 3] = 0.55

        if sub == 0:
            # Low-speed straight (0.08 - 0.40 m/s)
            v = rng.uniform(0.08, 0.40)
            t0, t1 = rng.uniform(0.4, 1.3), rng.uniform(7.4, 8.8)
            ramp = rng.uniform(0.6, 1.1)
            c[:, 0] = v * smooth((t - t0) / ramp) * smooth((t1 - t) / ramp)
        elif sub == 1:
            # Stop-and-go two-pulse cycle
            v1, v2 = rng.uniform(0.09, 0.34), rng.uniform(0.14, 0.46)
            ramp = rng.uniform(0.5, 0.85)
            c[:, 0] = (
                v1 * smooth((t - 0.8) / ramp) * smooth((3.8 - t) / ramp)
                + v2 * smooth((t - 5.5) / ramp) * smooth((8.8 - t) / ramp)
            )
        elif sub in (2, 3):
            # Low/medium-speed turn + S-turn + sustained wz=0.4
            v = rng.uniform(0.18, 0.65)
            w = rng.choice([-1.0, 1.0]) * min(0.80, v * rng.uniform(0.25, 1.25))
            ramp = rng.uniform(0.6, 1.0)
            c[:, 0] = v * smooth((t - 0.6) / ramp) * smooth((8.6 - t) / ramp)
            if sub == 3 and rng.random() < 0.5:
                c[:, 2] = w * (1.0 - 2.0 * smooth((t - 4.8) / 0.8)) * smooth((t - 1.5) / 0.6) * smooth((8.0 - t) / 0.6)
            else:
                c[:, 2] = w * smooth((t - 1.5) / 0.6) * smooth((8.0 - t) / 0.6)
        elif sub == 4:
            # Gentle reverse (-0.35 to -0.10 m/s), straight or mild curve
            v = -rng.uniform(0.10, 0.35)
            ramp = rng.uniform(0.6, 1.0)
            c[:, 0] = v * smooth((t - 0.8) / ramp) * smooth((8.2 - t) / ramp)
            if rng.random() < 0.45:
                w = rng.choice([-1.0, 1.0]) * abs(v) * rng.uniform(0.15, 0.65)
                c[:, 2] = w * smooth((t - 1.8) / 0.6) * smooth((7.4 - t) / 0.6)
        elif sub == 5:
            # Quiet standstill dwell (2.5-4.2s) -> smooth launch -> stop
            v = rng.uniform(0.10, 0.38)
            t0 = rng.uniform(2.5, 4.2)
            c[:, 0] = v * smooth((t - t0) / 0.8) * smooth((8.6 - t) / 0.8)
            if rng.random() < 0.4:
                w = rng.choice([-1.0, 1.0]) * min(0.42, v * rng.uniform(0.2, 1.0))
                c[:, 2] = w * smooth((t - (t0 + 0.8)) / 0.6) * smooth((8.0 - t) / 0.6)
        else:
            # Fix M4: Zero-speed / ultra-low-speed skid-stride turning & teleop W+Q -> Q transition (pivot=0)
            w = rng.choice([-1.0, 1.0]) * rng.uniform(0.15, 0.45)
            c[:, 2] = w * smooth((t - 1.0) / 0.5) * smooth((8.2 - t) / 0.5)
            if rng.random() < 0.55:
                v = rng.uniform(0.10, 0.30)
                c[:, 0] = v * smooth((t - 0.8) / 0.6) * smooth((4.5 - t) / 0.7)
            else:
                v = rng.choice([0.0, 0.0, rng.uniform(0.03, 0.10)])
                c[:, 0] = v * smooth((t - 1.0) / 0.6) * smooth((8.0 - t) / 0.6)
        return "roll", c, (0, 0)

    # 12% Dedicated high-speed straight & gentle-to-medium arcs (0.62 - 0.92 m/s, k in 0..0.55, preventing +/-0.10/0.15 scrub)
    if 42 <= bucket < 54:
        t = np.arange(651) * 0.02
        c = np.zeros((len(t), 4), dtype=np.float32)
        c[:, 3] = 0.55
        v = rng.uniform(0.62, 0.92)
        c[:, 0] = v * smooth((t - rng.uniform(0.2, 0.6)) / rng.uniform(0.8, 1.4)) * smooth((11.8 - t) / 1.3)
        k_curv = 0.0 if (seed % 4 == 0) else rng.choice([-1.0, 1.0]) * rng.uniform(0.07, 0.55)
        c[:, 2] = v * k_curv * smooth((t - 1.8) / 0.8) * smooth((10.4 - t) / 0.8)
        return "roll", c, (0, 0)

    # 28% High-speed rolling / sharp arcs / weaves (0.35 - 0.94 m/s)
    t = np.arange(601) * 0.02
    v = rng.uniform(0.32, 0.94)
    c = np.zeros((len(t), 4), dtype=np.float32)
    c[:, 3] = 0.55
    c[:, 0] = v * smooth((t - 0.4) / rng.uniform(0.9, 1.5)) * smooth((11.0 - t) / 1.4)
    w = rng.choice([-1.0, 1.0]) * min(0.99, v * rng.uniform(0.0, 1.25))
    k = seed % 8
    if k == 0:
        c[:, 0] *= 1.0 - smooth(t - 4.0) * smooth(7.0 - t)
        w = 0.0
    elif k in (1, 2):
        w *= np.sin(rng.uniform(0.6, 1.75) * (t - 2.0))
    elif k in (3, 4):
        w *= 1.0 - 2.0 * smooth(t - 5.2)
        c[:, 0] *= 1.0 - 0.28 * smooth(t - 3.0) * smooth(8.0 - t)
    elif k == 5:
        w = 0.0
    c[:, 2] = w * smooth(t - 1.9) * smooth(9.5 - t)
    return "roll", c, (0, 0)


def sample_real2sim_cfg(rng: np.random.Generator, rolling: bool, force_zero_delay: bool = False) -> Real2SimCfg:
    """Sample 500 Hz Real2Sim DR locked around deployment wheel_kd=10.0 (+/-12%)."""
    clean_regime = rng.random() < 0.16

    kd_base = float(rng.uniform(8.8, 11.2))
    if clean_regime:
        wheel_kd = (kd_base,) * 4
        w_fric = tuple(float(rng.uniform(0.01, 0.6)) for _ in range(4))
        w_damp = tuple(float(rng.uniform(0.0, 0.15)) for _ in range(4))
        com_x = float(rng.uniform(-0.015, 0.005))
        mu = float(rng.uniform(0.75, 1.02))
        delay_ticks = 0 if force_zero_delay else int(rng.choice([0, 1, 2, 3, 4]))
        payload = float(rng.uniform(0.0, 1.5))
        calf_bias = (0.0, 0.0, 0.0, 0.0)
        gyro_bias = (0.0, 0.0, 0.0)
        imu_rpy = (0.0, 0.0)
        sensor_noise = rng.random() < 0.5
    else:
        wheel_kd = tuple(float(kd_base * rng.uniform(0.95, 1.05)) for _ in range(4))
        w_fric = tuple(float(rng.uniform(1.0, 6.5)) for _ in range(4))
        w_damp = tuple(float(rng.uniform(0.0, 1.0)) for _ in range(4))
        com_x = float(rng.uniform(-0.05, 0.01))
        mu = float(rng.uniform(0.45, 1.05))
        delay_ticks = 0 if force_zero_delay else int(rng.choice([2, 3, 3, 4, 4, 4, 5, 5, 6, 7]))
        payload = float(rng.uniform(0.0, 3.0))
        calf_bias = tuple(float(rng.uniform(-8.0, 8.0)) for _ in range(4)) if rng.random() < 0.5 else (0.0,) * 4
        gyro_bias = (
            float(rng.uniform(-0.009, 0.009)),
            float(rng.uniform(-0.004, 0.004)),
            float(rng.uniform(-0.0085, 0.0085)),
        )
        imu_rpy = (float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.4, 0.4)))
        sensor_noise = True

    push_events = []
    if rolling and not force_zero_delay and rng.random() < 0.22:
        step_i = int(rng.integers(80, 360))
        push_events.append((step_i, float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.36, 0.36))))

    return Real2SimCfg(
        wheel_kd=wheel_kd,
        wheel_frictionloss=w_fric,
        wheel_damping=w_damp,
        com_x_delta=com_x,
        mu=mu,
        payload_kg=payload,
        delay_ticks=delay_ticks,
        gyro_bias=gyro_bias,
        imu_rpy_deg=imu_rpy,
        calf_torque_bias_nm=calf_bias,
        sensor_noise=sensor_noise,
        push_events=push_events,
    )


def episode_v8pro(seed: int, student=None, beta: float = 1.0):
    if hasattr(student, "reset"):
        student.reset()
    rng = np.random.default_rng(7800000 + seed)
    name, cmd, (enter, leave) = route_v8pro(seed)
    rolling = name == "roll"
    field = None
    origin = (0.0, 0.0)
    if not rolling and (not leave or enter):
        suite, lane, _, _ = BANK[name]
        field = sm.build_terrain_numpy(suite)
        origin = dict(field.eval_lanes)[lane]

    cfg = sample_real2sim_cfg(rng, rolling=rolling)
    env, meta = make_env_500hz(cfg, terrain=field, seed=seed)
    env.reset(*origin, lidar_seed=seed)

    if hasattr(student, "delay_ms"):
        student.delay_ms = float(min(20.0, cfg.delay_ticks * 2.0))

    kd_mean = float(np.mean(cfg.wheel_kd))
    stic_target = 0.80 * float(np.mean(cfg.wheel_frictionloss))
    turn = (
        TurnV8Pro(wheel_kd=kd_mean, tau_div=4.0, ki_mult=3.2, integ_lim=0.60, stiction_nm=0.0)
        if rolling
        else None
    )
    runner = env.runner

    use_turn_gate_phase = rolling and (rng.random() < 0.30)
    phase_acc = 0.0

    R_imu = _rot_rp(math.radians(cfg.imu_rpy_deg[0]), math.radians(cfg.imu_rpy_deg[1]))
    g_bias = np.asarray(cfg.gyro_bias, dtype=np.float64)
    push_map = {st_i: (dvx, dvy) for st_i, dvx, dvy in cfg.push_events}

    prev = np.zeros(16, dtype=np.float64)
    rows = np.empty((len(cmd) - 1, 168), dtype=np.float32)
    hist = np.empty((20, 57), dtype=np.float32)
    failed = False
    imu_acc = env.data.sensor("imu_acc").data

    for j, c in enumerate(cmd[1:]):
        i = j + 1
        s = env.read_state()
        pivot = enter <= i < leave
        legacy = not rolling and not pivot
        scan = env.sample_scan(s["p"], s["R"]) if legacy else ZERO_SCAN

        if use_turn_gate_phase:
            g_ph = float(np.clip(abs(float(c[2])) / 0.08, 0.0, 1.0))
            if g_ph > 0.0:
                phase_acc += 0.02 * 2.0 * math.pi * ROLL_HZ
            ph_sin, ph_cos = g_ph * math.sin(phase_acc), g_ph * math.cos(phase_acc)
        else:
            phase = 2.0 * math.pi * 0.02 * (
                j * ROLL_HZ if rolling else (i - max(1, enter)) * PIVOT_HZ if pivot else 0.0
            )
            ph_sin, ph_cos = math.sin(phase), math.cos(phase)

        w_obs = (R_imu @ s["w_b"] + g_bias).astype(np.float32)
        g_obs = (R_imu @ s["g_b"]).astype(np.float32)
        acc_obs = (R_imu @ imu_acc).astype(np.float32)

        r = rows[j]
        r[:57] = np.concatenate((s["q_leg"], s["qd_leg"], s["qd_whl"], w_obs, g_obs, acc_obs, prev, c))
        if cfg.sensor_noise:
            r[:37] += (rng.normal(size=37) * NOISE).astype(np.float32)
        r[57:61] = [ph_sin, ph_cos, float(pivot), float(legacy)]
        r[61:152] = scan

        if rolling:
            turn.stiction_nm = min(j / 4.0, 1.0) * stic_target
            target = turn.control(env, s, c)
        else:
            goals = cmd[np.minimum(i + np.arange(runner.K), len(cmd) - 1)]
            target = runner.control(s, scan, cmd[j], goals, pivot)
        r[152:] = target

        action = target
        if student is not None:
            if j == 0:
                hist[:] = r[:57]
            else:
                hist[:-1] = hist[1:]
                hist[-1] = r[:57]
            pred = student.run(None, {"history": hist[None], "context": r[None, 57:152]})[0][0]
            action = beta * target + (1.0 - beta) * pred
            if not rolling:
                runner.previous = action.copy()
                runner.a_prev = action.astype(np.float32)

        if not np.isfinite(action).all():
            raise ValueError((seed, j, "nonfinite action"))

        step_500hz_with_metrics(
            env, meta, action, prev, cfg.delay_ticks,
            calf_bias_nm=cfg.calf_torque_bias_nm,
            push_dv=push_map.get(j),
        )
        prev = action

        if env.data.xmat[1, 8] < 0.87 or env.data.qpos[2] < 0.32 or not np.isfinite(env.data.qpos).all():
            failed = True
            break

    env.close()
    if turn is not None:
        turn.close()

    rows = rows[: j + 1]
    if not np.isfinite(rows).all():
        raise ValueError((seed, "nonfinite rows"))
    return rows, dict(
        seed=int(seed),
        name=name,
        n=len(rows),
        failed=failed,
        wheel_kd=round(kd_mean, 2),
        mu=round(cfg.mu, 2),
        delay_ms=cfg.delay_ticks * 2.0,
    )


_STUDENT = None
_BETA = 1.0


def _init_worker(model: str | None, weight: float):
    global _STUDENT, _BETA
    _STUDENT, _BETA = None, weight
    if model:
        import onnxruntime as ort
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        _STUDENT = ort.InferenceSession(model, sess_options=opt, providers=["CPUExecutionProvider"])


def _shard(job):
    dest, idx, start = job
    path = dest / f"{idx:04d}.npz"
    if not path.exists():
        data, meta = [], []
        for seed in range(start, start + 16):
            x, info = episode_v8pro(seed, _STUDENT, _BETA)
            if info["failed"]:
                if _STUDENT is None or len(x) < 50:
                    continue
                x = x[:-20]
                info["n"] = len(x)
            data.append(x)
            meta.append(info)
        if not data:
            raise RuntimeError(("no valid episodes", job))
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(f, rows=np.concatenate(data), lengths=np.array([len(a) for a in data]), meta=json.dumps(meta))
        tmp.replace(path)
    with np.load(path) as f:
        return idx, int(f["lengths"].sum()), len(f["lengths"])


def collect_shards(folder: str, shards: int, offset: int, workers: int, model: str | None = None, weight: float = 1.0):
    dest = ROOT / "work" / folder
    dest.mkdir(exist_ok=True, parents=True)
    jobs = [(dest, i, offset + 16 * i) for i in range(shards)]
    t0 = time.monotonic()
    n = episodes = 0
    with Pool(workers, initializer=_init_worker, initargs=(model, weight)) as pool:
        for count, (_, size, qty) in enumerate(pool.imap_unordered(_shard, jobs), 1):
            n += size
            episodes += qty
            if count % 8 == 0 or count == shards:
                print(f"{folder} {count}/{shards} shards | {episodes} eps | {n} frames | {time.monotonic()-t0:.1f}s", flush=True)
    (dest / "done.json").write_text(json.dumps(dict(samples=n, episodes=episodes, beta=weight, model=model), indent=2))


def _head_episode(args):
    i, seed_base = args
    rng = np.random.default_rng(seed_base + i)
    t = np.arange(601) * 0.02
    c = np.zeros((len(t), 4), dtype=np.float32)
    if i % 9 == 0:
        speed = -rng.uniform(0.10, 0.32)
        rate = rng.choice([-1.0, 1.0]) * abs(speed) * rng.uniform(0.0, 0.5)
    else:
        speed = rng.uniform(0.10, 0.94)
        rate = rng.choice([-1.0, 1.0]) * min(0.95, speed * rng.uniform(0.02, 1.25))
    if i % 3 == 0:
        rate *= np.sin(rng.uniform(0.55, 1.65) * (t - 2.0))
    if i % 5 == 0:
        rate = 0.0
    c[:, 0] = speed * smooth((t - 0.4) / 1.2) * smooth((11.4 - t) / 1.4)
    c[:, 2] = rate * smooth(t - 2.0) * smooth(9.8 - t)
    c[:, 3] = 0.55

    force_zero_delay = (i % 2 == 0)
    cfg = sample_real2sim_cfg(rng, rolling=True, force_zero_delay=force_zero_delay)
    cfg.push_events = []
    env, meta = make_env_500hz(cfg, terrain=None, seed=seed_base + i)
    env.reset(0.0, 0.0, lidar_seed=seed_base + i)

    R_imu = _rot_rp(math.radians(cfg.imu_rpy_deg[0]), math.radians(cfg.imu_rpy_deg[1]))
    g_bias = np.asarray(cfg.gyro_bias, dtype=np.float64)

    prev = np.zeros(16, dtype=np.float64)
    rows = np.empty((600, 168), dtype=np.float32)
    hist = np.empty((20, 57), dtype=np.float32)
    imu_acc = env.data.sensor("imu_acc").data
    mount_z = np.empty(600, dtype=np.float64)
    mount_vz = np.empty(600, dtype=np.float64)

    for j, cmd_c in enumerate(c[1:]):
        s = env.read_state()
        w_obs = (R_imu @ s["w_b"] + g_bias).astype(np.float32)
        g_obs = (R_imu @ s["g_b"]).astype(np.float32)
        acc_obs = (R_imu @ imu_acc).astype(np.float32)

        r = rows[j]
        r[:57] = np.concatenate((s["q_leg"], s["qd_leg"], s["qd_whl"], w_obs, g_obs, acc_obs, prev, cmd_c))
        if cfg.sensor_noise:
            r[:37] += (rng.normal(size=37) * NOISE).astype(np.float32)
        phase = 2.0 * math.pi * 0.02 * j * ROLL_HZ
        r[57:61] = [math.sin(phase), math.cos(phase), 0.0, 0.0]
        r[61:152] = ZERO_SCAN
        r[152:] = 0.0

        if j == 0:
            hist[:] = r[:57]
        else:
            hist[:-1] = hist[1:]
            hist[-1] = r[:57]

        act = _STUDENT.run(None, {"history": hist[None], "context": r[None, 57:152]})[0][0].astype(np.float64)
        step_500hz_with_metrics(env, meta, act, prev, cfg.delay_ticks, calf_bias_nm=cfg.calf_torque_bias_nm)
        prev = act

        mount_z[j] = float(env.data.site("mount").xpos[2])
        mount_vz[j] = float(env.data.sensor("mount_linvel").data[2])

        if env.data.xmat[1, 8] < 0.87 or env.data.qpos[2] < 0.32 or not np.isfinite(env.data.qpos).all():
            env.close()
            return None

    env.close()
    a = np.diff(mount_vz, prepend=0.0) * 50.0
    rows[:, 152] = a
    rows[:, 153] = a - gaussian_filter1d(a, 2.2)
    rows[:, 154] = mount_vz
    rows[:, 155] = float(cfg.delay_ticks)
    rows[:, 156] = mount_z
    return rows


def collect_heads(kind: str, model_path: str, n_eps: int, workers: int):
    work = ROOT / "work"
    work.mkdir(exist_ok=True, parents=True)
    seed_base = 8100000 if kind == "motion" else 8200000
    out_path = work / f"{kind}_v8pro.npz"
    t0 = time.monotonic()
    items = []
    with Pool(workers, initializer=_init_worker, initargs=(model_path, 0.0)) as pool:
        for idx, res in enumerate(pool.imap(_head_episode, [(i, seed_base) for i in range(n_eps)], chunksize=2), 1):
            if res is not None:
                items.append(res)
            if idx % 96 == 0 or idx == n_eps:
                print(f"{kind}_v8pro {idx}/{n_eps} ok={len(items)} {time.monotonic()-t0:.1f}s", flush=True)
    np.savez(out_path, rows=np.concatenate(items), lengths=np.full(len(items), 600))
    print(f"Saved {out_path} ({len(items)} eps)", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "shards":
        collect_shards(
            sys.argv[2],
            int(sys.argv[3]),
            int(sys.argv[4]),
            int(sys.argv[5]),
            *([sys.argv[6], float(sys.argv[7])] if len(sys.argv) > 6 else []),
        )
    elif mode == "heads":
        collect_heads(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        raise ValueError(f"Unknown mode: {mode}")
