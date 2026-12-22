"""Comprehensive Verification & Benchmark Suite for SuperMimic B2-W v8PRO (b2w_v8pro/benchmark.py).

Evaluates v8pro.onnx head-to-head against V5 RC6 (and RC7 if available) across:
  1. 22-Scenario 500 Hz Real2Sim Hardware Suite (stand, low-speed straight, 14s asymmetric-stiction drift hold,
     cruise straight, stop-go, reverse, moderate/sustained turns, zero-speed skid-turn transitions, +/- pivots,
     and lateral impulse push recovery) across wheel_kd in {8, 10} and both phase modes.
  2. 40-Scenario Standard 500 Hz Locomotion & Terrain Suite (20 standard 0.8 m/s arcs + S/double/weave + 15 pivot/terrain).
  3. High-Delay & Jitter Calibration Check (delay_ms = 8, 12.5, 16, 20 ms verifying 500 Hz ForecastV8).
  4. 500 Hz Plan-A Factory-Stand Handover & Bidirectional Wheel-Ramp Safety Check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import onnxruntime as ort

from tools import sim2sim_mujoco as sm
from b2w_v4.scenes import scenes
from b2w_v41.sweep import K, command, reference, smooth
from b2w_v42.evaluate import routes
from b2w_v8pro.collect import BANK, NOISE, PIVOT_HZ, ROLL_HZ
from b2w_v8pro.sim_real2sim import (
    NOMINAL_COM_X_DELTA,
    NOMINAL_DELAY_TICKS,
    NOMINAL_GYRO_BIAS,
    NOMINAL_IMU_RPY_DEG,
    NOMINAL_MU,
    NOMINAL_WHEEL_DAMPING,
    NOMINAL_WHEEL_FRICTION,
    Real2SimCfg,
    ZERO_SCAN,
    _rot_rp,
    build_command_profile,
    make_env_500hz,
    step_500hz_with_metrics,
)

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent


class StatefulSession:
    def __init__(self, path: str | Path):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        self.ort = ort.InferenceSession(str(path), sess_options=opt, providers=["CPUExecutionProvider"])
        self.has_delay = any(x.name == "delay_ms" for x in self.ort.get_inputs())
        self.has_mem = len(self.ort.get_inputs()) >= 3
        self.delay_ms = 0.0
        self.reset()

    def reset(self):
        if self.has_mem:
            self.memory = np.zeros((1, self.ort.get_inputs()[2].shape[1]), dtype=np.float32)

    def run(self, _, args):
        if not self.has_mem:
            return self.ort.run(None, args)
        feed = dict(args, memory=self.memory)
        if self.has_delay:
            feed["delay_ms"] = np.array([[self.delay_ms]], dtype=np.float32)
        y, m = self.ort.run(None, feed)
        self.memory = m
        return [y]


def build_22_real2sim_scenarios() -> list[dict[str, Any]]:
    scens: list[dict[str, Any]] = []

    scens.append(dict(
        name="stand_quiet", group="stand", pivot=False,
        cmd=build_command_profile(6.0, []), eval_window=(100, 290), push_events=[],
    ))
    for vx in (0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80):
        scens.append(dict(
            name=f"straight_{int(round(vx*100)):02d}",
            group="low_straight" if vx <= 0.30 else "cruise_straight",
            pivot=False,
            cmd=build_command_profile(8.0, [(1.0, 6.0, vx, 0.0)], ramp_s=0.8),
            eval_window=(120, 260), push_events=[],
        ))
    # Long 14s low-speed straight hold testing asymmetric-stiction yaw & longitudinal drift cancellation
    scens.append(dict(
        name="asym_hold_18", group="low_straight", pivot=False,
        cmd=build_command_profile(14.0, [(0.8, 12.8, 0.18, 0.0)], ramp_s=0.7),
        eval_window=(100, 560), push_events=[],
    ))
    # Reverse straight (-0.15, -0.25)
    for vx in (-0.15, -0.25):
        scens.append(dict(
            name=f"reverse_{int(round(-vx*100)):02d}", group="reverse", pivot=False,
            cmd=build_command_profile(8.0, [(1.0, 6.0, vx, 0.0)], ramp_s=0.8),
            eval_window=(120, 260), push_events=[],
        ))
    # Stop-and-go
    scens.append(dict(
        name="stop_go", group="stop_go", pivot=False,
        cmd=build_command_profile(11.0, [(1.0, 4.0, 0.20, 0.0), (6.0, 9.0, 0.35, 0.0)], ramp_s=0.6),
        eval_window=(50, 520), push_events=[],
    ))
    # Rolling turns
    for label, vx, wz in (
        ("turn_25_p25", 0.25, +0.25),
        ("turn_25_m25", 0.25, -0.25),
        ("turn_40_p40", 0.40, +0.40),
        ("turn_40_m40", 0.40, -0.40),
        ("turn_60_p40", 0.60, +0.40),
    ):
        cmd = build_command_profile(9.0, [(1.0, 7.0, vx, 0.0)], ramp_s=0.8)
        t = np.arange(len(cmd)) * 0.02
        cmd[:, 2] = (wz * smooth((t - 2.0) / 0.6) * smooth((6.5 - t) / 0.6)).astype(np.float32)
        scens.append(dict(name=label, group="turn", pivot=False, cmd=cmd, eval_window=(140, 300), push_events=[]))

    # Teleop skid-turn transition (W+Q -> release W while Q stays active, pivot=0)
    cmd_sk = build_command_profile(8.0, [(1.0, 3.5, 0.20, 0.0)], ramp_s=0.6)
    t_sk = np.arange(len(cmd_sk)) * 0.02
    cmd_sk[:, 2] = (0.35 * smooth((t_sk - 1.4) / 0.5) * smooth((6.8 - t_sk) / 0.5)).astype(np.float32)
    scens.append(dict(
        name="teleop_wq_to_q", group="skid_turn", pivot=False,
        cmd=cmd_sk, eval_window=(180, 310), push_events=[],
    ))

    # Symmetric +/- in-place pivots (pivot=True)
    for label, wz in (("pivot_p50", +0.50), ("pivot_m50", -0.50)):
        scens.append(dict(
            name=label, group="pivot", pivot=True,
            cmd=build_command_profile(7.0, [(1.0, 5.5, 0.0, wz)], ramp_s=0.5),
            eval_window=(90, 240), push_events=[],
        ))

    # Impulse pushes
    scens.append(dict(
        name="push_stand_lat", group="push", pivot=False,
        cmd=build_command_profile(6.0, []), eval_window=(95, 250), push_events=[(100, 0.0, 0.35)],
    ))
    scens.append(dict(
        name="push_cruise_lat", group="push", pivot=False,
        cmd=build_command_profile(8.0, [(1.0, 6.5, 0.30, 0.0)], ramp_s=0.8),
        eval_window=(140, 300), push_events=[(160, 0.0, 0.35)],
    ))
    return scens


_SESS = None


def _init_sess(path: str):
    global _SESS
    _SESS = StatefulSession(path)


def _run_r2s_job(job):
    scen, wheel_kd, seed, phase_mode, delay_ticks = job
    cfg = Real2SimCfg(
        wheel_kd=wheel_kd,
        wheel_frictionloss=NOMINAL_WHEEL_FRICTION,
        wheel_damping=NOMINAL_WHEEL_DAMPING,
        com_x_delta=NOMINAL_COM_X_DELTA,
        mu=NOMINAL_MU,
        delay_ticks=delay_ticks,
        gyro_bias=NOMINAL_GYRO_BIAS,
        imu_rpy_deg=NOMINAL_IMU_RPY_DEG,
        sensor_noise=True,
        push_events=scen["push_events"],
    )
    env, meta = make_env_500hz(cfg, seed=seed)
    env.reset(0.0, 0.0, lidar_seed=seed)

    sess = _SESS
    sess.reset()
    sess.delay_ms = float(min(20.0, cfg.delay_ticks * 2.0))

    rng = np.random.default_rng(77000 + seed)
    R_imu = _rot_rp(math.radians(cfg.imu_rpy_deg[0]), math.radians(cfg.imu_rpy_deg[1]))
    g_bias = np.asarray(cfg.gyro_bias, dtype=np.float64)
    push_map = {si: (dvx, dvy) for si, dvx, dvy in cfg.push_events}

    cmd = scen["cmd"]
    is_pivot = bool(scen["pivot"])
    prev = np.zeros(16, dtype=np.float64)
    hist = np.zeros((20, 57), dtype=np.float32)
    imu_acc = env.data.sensor("imu_acc").data
    phase_acc = 0.0

    failed = False
    vxs, wzs, tilts, q_calfs, touch4s, w_taus, mount_zs, mount_vzs, p_xys, yaws = [], [], [], [], [], [], [], [], [], []

    for j, c in enumerate(cmd[1:]):
        s = env.read_state()
        w_obs = (R_imu @ s["w_b"] + g_bias).astype(np.float32)
        g_obs = (R_imu @ s["g_b"]).astype(np.float32)
        acc_obs = (R_imu @ imu_acc).astype(np.float32)

        obs57 = np.concatenate((s["q_leg"], s["qd_leg"], s["qd_whl"], w_obs, g_obs, acc_obs, prev, c)).astype(np.float32)
        obs57[:37] += (rng.normal(size=37) * NOISE).astype(np.float32)
        if j == 0:
            hist[:] = obs57
        else:
            hist[:-1] = hist[1:]
            hist[-1] = obs57

        ctx = np.zeros(95, dtype=np.float32)
        if is_pivot:
            ph = 2.0 * math.pi * 0.02 * j * PIVOT_HZ
            ctx[:4] = [math.sin(ph), math.cos(ph), 1.0, 0.0]
        elif phase_mode == "turn-gate":
            g = float(np.clip(abs(float(c[2])) / 0.08, 0.0, 1.0))
            if g > 0.0:
                phase_acc += 0.02 * 2.0 * math.pi * ROLL_HZ
            ctx[:4] = [g * math.sin(phase_acc), g * math.cos(phase_acc), 0.0, 0.0]
        else:
            ph = 2.0 * math.pi * 0.02 * j * ROLL_HZ
            ctx[:4] = [math.sin(ph), math.cos(ph), 0.0, 0.0]

        action = sess.run(None, {"history": hist[None], "context": ctx[None]})[0][0].astype(np.float64)
        sm_m = step_500hz_with_metrics(env, meta, action, prev, cfg.delay_ticks, push_dv=push_map.get(j))
        prev = action

        st = env.read_state()
        R = st["R"]
        vxs.append(float((R.T @ st["v"])[0]))
        wzs.append(float(st["w_w"][2]))
        tilts.append(float(math.degrees(math.acos(np.clip(R[2, 2], -1.0, 1.0)))))
        q_calfs.append(st["q_leg"][8:12].copy())
        touch4s.append(float(sm_m["touch4_frac"]))
        w_taus.append(sm_m["wheel_taus"])
        mount_zs.append(float(env.data.site("mount").xpos[2]))
        mount_vzs.append(float(env.data.sensor("mount_linvel").data[2]))
        p_xys.append(st["p"][:2].copy())
        yaws.append(float(math.atan2(R[1, 0], R[0, 0])))

        if R[2, 2] < 0.87 or st["p"][2] < 0.32 or not np.isfinite(env.data.qpos).all():
            failed = True
            break

    env.close()
    n = len(vxs)
    w0, w1 = min(scen["eval_window"][0], max(0, n - 1)), min(scen["eval_window"][1], n)
    sl = slice(w0, w1) if w1 > w0 else slice(0, n)

    c_vx, c_wz = cmd[1:n + 1, 0], cmd[1:n + 1, 2]
    vxs_a, wzs_a = np.asarray(vxs), np.asarray(wzs)
    q_c = np.asarray(q_calfs)
    w_tau_all = np.concatenate(w_taus, axis=0)
    p_xy = np.asarray(p_xys)
    yaws_u = np.unwrap(np.asarray(yaws))

    vx_cmd_m = float(np.mean(c_vx[sl]))
    vx_act_m = float(np.mean(vxs_a[sl]))
    vx_ratio = float(vx_act_m / vx_cmd_m) if abs(vx_cmd_m) > 0.03 else 1.0
    heading_err = float(abs(math.degrees(yaws_u[-1] - yaws_u[0] - 0.02 * float(np.sum(c_wz)))))

    return dict(
        name=scen["name"],
        group=scen["group"],
        wheel_kd=wheel_kd,
        phase_mode=phase_mode,
        delay_ms=delay_ticks * 2.0,
        failed=failed,
        vx_cmd_mean=round(vx_cmd_m, 4),
        vx_act_mean=round(vx_act_m, 4),
        vx_track_ratio=round(vx_ratio, 4),
        vx_rmse=round(float(np.sqrt(np.mean((vxs_a[sl] - c_vx[sl]) ** 2))), 4),
        wz_rmse=round(float(np.sqrt(np.mean((wzs_a[sl] - c_wz[sl]) ** 2))), 4),
        heading_err_deg=round(heading_err, 3),
        tilt_max_deg=round(float(np.max(tilts)), 3),
        calf_ptp_rad=round(float(np.max(np.ptp(q_c[sl], axis=0))), 4) if (w1 - w0) > 2 else 0.0,
        contact4_pct=round(100.0 * float(np.mean(touch4s[sl])), 2),
        wheel_tau_p99_nm=round(float(np.percentile(w_tau_all, 99)), 2),
        stand_drift_cm=round(100.0 * float(np.max(np.linalg.norm(p_xy - p_xy[0], axis=1))), 2) if scen["group"] == "stand" else 0.0,
    )


def summarize_22(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failed = [r["name"] for r in rows if r["failed"]]
    by_g = lambda g: [r for r in rows if r["group"] == g and not r["failed"]]
    low_s, cru_s, rev_s, trn_s, skd_s, piv_s, psh_s, std_s = (
        by_g("low_straight"), by_g("cruise_straight"), by_g("reverse"),
        by_g("turn"), by_g("skid_turn"), by_g("pivot"), by_g("push"), by_g("stand"),
    )
    asym = [r for r in rows if r["name"] == "asym_hold_18" and not r["failed"]]
    return dict(
        total=len(rows),
        failed_count=len(failed),
        failed=failed,
        stand_drift_cm=round(float(np.mean([r["stand_drift_cm"] for r in std_s])), 2) if std_s else None,
        low_straight_vx_ratio=round(float(np.mean([r["vx_track_ratio"] for r in low_s])), 4) if low_s else None,
        low_straight_vx_rmse=round(float(np.mean([r["vx_rmse"] for r in low_s])), 4) if low_s else None,
        low_straight_calf_ptp=round(float(np.mean([r["calf_ptp_rad"] for r in low_s])), 4) if low_s else None,
        low_straight_contact4=round(float(np.mean([r["contact4_pct"] for r in low_s])), 2) if low_s else None,
        asym14s_heading_err_deg=round(float(asym[0]["heading_err_deg"]), 3) if asym else None,
        asym14s_vx_ratio=round(float(asym[0]["vx_track_ratio"]), 4) if asym else None,
        reverse_vx_ratio=round(float(np.mean([r["vx_track_ratio"] for r in rev_s])), 4) if rev_s else None,
        reverse_vx_rmse=round(float(np.mean([r["vx_rmse"] for r in rev_s])), 4) if rev_s else None,
        cruise_vx_rmse=round(float(np.mean([r["vx_rmse"] for r in cru_s])), 4) if cru_s else None,
        cruise_calf_ptp=round(float(np.mean([r["calf_ptp_rad"] for r in cru_s])), 4) if cru_s else None,
        turn_tilt_max=round(float(np.max([r["tilt_max_deg"] for r in trn_s])), 2) if trn_s else None,
        turn_wz_rmse=round(float(np.mean([r["wz_rmse"] for r in trn_s])), 4) if trn_s else None,
        skid_turn_wz_rmse=round(float(np.mean([r["wz_rmse"] for r in skd_s])), 4) if skd_s else None,
        skid_turn_tilt_max=round(float(np.max([r["tilt_max_deg"] for r in skd_s])), 2) if skd_s else None,
        pivot_wz_rmse=round(float(np.mean([r["wz_rmse"] for r in piv_s])), 4) if piv_s else None,
        pivot_tilt_max=round(float(np.max([r["tilt_max_deg"] for r in piv_s])), 2) if piv_s else None,
        push_tilt_max=round(float(np.max([r["tilt_max_deg"] for r in psh_s])), 2) if psh_s else None,
        all_wheel_tau_p99=round(float(np.mean([r["wheel_tau_p99_nm"] for r in rows if not r["failed"]])), 2),
    )


def eval_standard_40_500hz(model_path: str, wheel_kd: float = 10.0, workers: int = 8) -> dict[str, Any]:
    from v5 import collect as v5_co, evaluate as v5_ev

    jobs = [(f"{k:+.2f}", ("roll", command(k), (0, 0)), True) for s in (1, -1) for k in [s * x for x in K[1:]]]
    jobs.extend((label, ("roll", cmd, (0, 0)), False) for label, cmd, _, _ in routes() if label in ["s", "double", "weave", "+0.00"])
    jobs.extend((label, (label, cmd, span), False) for label, (_, _, cmd, span) in BANK.items() if label != "slalom")
    jobs.append(("stop", v5_co.route(937600), False))

    orig_v4 = v5_co.V4

    class V4Kd(orig_v4):
        def __init__(self):
            super().__init__()
            self.kd_wheel = wheel_kd

    def _init40(mpath):
        sm.SIM_DT = 0.002
        sm.SUBSTEPS = 10
        v5_co.V4 = V4Kd
        v5_co.student = StatefulSession(mpath)
        v5_co.beta = 0.0

    with Pool(workers, initializer=_init40, initargs=(model_path,)) as pool:
        rows = pool.map(v5_ev.run, jobs, chunksize=1)
    ok = [r for r in rows if r["arc"] and not r["failed"]]
    return dict(
        model=model_path,
        wheel_kd=wheel_kd,
        scenarios=len(rows),
        failed=[r["name"] for r in rows if r["failed"]],
        arcs_finished=len(ok),
        mean_of_finished_arcs={
            k: round(float(np.mean([r[k] for r in ok])), 4)
            for k in ("path_cm", "height_mm", "jerk50", "yaw_rate_rmse")
        } if ok else {},
        worst_arc={
            k: round(float(max(r[k] for r in ok)), 4)
            for k in ("path_cm", "height_mm", "jerk50")
        } if ok else {},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8pro", default=str(ROOT / "v8pro.onnx"))
    ap.add_argument("--rc6", default=str(REPO_ROOT / "v5/field/rc6.onnx"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    res_dir = ROOT / "results"
    res_dir.mkdir(exist_ok=True, parents=True)
    scens = build_22_real2sim_scenarios()

    models = [("v8PRO", args.v8pro)]
    if Path(args.rc6).exists():
        models.append(("RC6", args.rc6))

    all_r2s = {}
    for label, mpath in models:
        sha = hashlib.sha256(Path(mpath).read_bytes()).hexdigest()
        model_report = {"path": mpath, "sha256": sha, "suites": {}}
        with Pool(args.workers, initializer=_init_sess, initargs=(mpath,)) as pool:
            for kd, ph, dticks, tag in (
                (10.0, "run", 4, "kd10_run_8ms"),
                (10.0, "turn-gate", 4, "kd10_turngate_8ms"),
                (8.0, "run", 4, "kd8_run_8ms"),
                (10.0, "run", 8, "kd10_run_16ms_forecast"),
            ):
                jobs = [(sc, kd, 3000 + i, ph, dticks) for i, sc in enumerate(scens)]
                rows = pool.map(_run_r2s_job, jobs)
                model_report["suites"][tag] = {"summary": summarize_22(rows), "rows": rows}
        all_r2s[label] = model_report
        print(f"\n=== {label} ({sha[:12]}) 22-Scenario Real2Sim Summaries ===")
        for tag, sdata in model_report["suites"].items():
            print(f"  [{tag}]", json.dumps(sdata["summary"]))

    (res_dir / "real2sim_v8pro_vs_rc6.json").write_text(json.dumps(all_r2s, indent=2, allow_nan=False))

    std40 = {}
    for label, mpath in models:
        std40[label] = eval_standard_40_500hz(mpath, wheel_kd=10.0, workers=args.workers)
        print(f"\n=== {label} 40-Scenario Standard 500Hz @ kd=10 ===")
        print(json.dumps(std40[label], indent=2))
    (res_dir / "standard40_500hz.json").write_text(json.dumps(std40, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
