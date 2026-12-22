"""500 Hz Real2Sim MuJoCo environment wrapper (isolated in b2w_v8pro, zero edits to v5/tools)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from tools import sim2sim_mujoco as sm
from b2w_v4.controller import V4
from b2w_v41.sweep import smooth
from v5 import collect as co

HZ = 500
DT = 1.0 / HZ
SUBSTEPS = 10  # 20 ms control step @ 500 Hz
ZERO_SCAN = np.zeros(91, dtype=np.float32)

# Measured 2026-12-18 + 2026-12-19 nominal Real2Sim physical parameters (FL, FR, RL, RR order)
NOMINAL_WHEEL_FRICTION = (4.0, 4.5, 5.5, 4.2)  # FL, FR, RL(worst 5.42 Nm), RR
NOMINAL_WHEEL_DAMPING = (0.5, 0.5, 0.5, 0.5)
NOMINAL_COM_X_DELTA = -0.03
NOMINAL_MU = 0.60
NOMINAL_DELAY_TICKS = 4  # 8 ms @ 500 Hz
NOMINAL_GYRO_BIAS = (0.0075, 0.0014, 0.0035)  # rad/s from stand_now_lowstate.csv
NOMINAL_IMU_RPY_DEG = (0.33, 0.58)  # roll, pitch deg from stand_now_lowstate.csv


@dataclass
class Real2SimCfg:
    wheel_kd: float | tuple[float, float, float, float] = 10.0
    wheel_frictionloss: tuple[float, float, float, float] = NOMINAL_WHEEL_FRICTION
    wheel_damping: tuple[float, float, float, float] = NOMINAL_WHEEL_DAMPING
    com_x_delta: float = NOMINAL_COM_X_DELTA
    com_z_delta: float = 0.0
    mu: float = NOMINAL_MU
    payload_kg: float = 0.0
    delay_ticks: int = NOMINAL_DELAY_TICKS
    gyro_bias: tuple[float, float, float] = NOMINAL_GYRO_BIAS
    imu_rpy_deg: tuple[float, float] = NOMINAL_IMU_RPY_DEG
    leg_frictionloss: float | None = None
    calf_torque_bias_nm: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    sensor_noise: bool = True
    push_events: list[tuple[int, float, float]] = field(default_factory=list)


def _rot_rp(roll_rad: float, pitch_rad: float) -> np.ndarray:
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    return ry @ rx


def apply_real2sim_physics(env: sm.B2WMuJoCoEnv, cfg: Real2SimCfg) -> dict[str, Any]:
    """Mutate env.model and env.runner in place for 500 Hz Real2Sim physics."""
    m = env.model
    d = env.data
    m.opt.timestep = DT

    # Resolve wheel DOF order explicitly to FL, FR, RL, RR
    whl_vadr = env.info["whl_vadr"]
    leg_names = ("FL", "FR", "RL", "RR")
    vadr_by_leg: dict[str, int] = {}
    for jid in range(m.njnt):
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if "foot" in jname or "wheel" in jname:
            for pfx in leg_names:
                if jname.startswith(pfx + "_"):
                    vadr_by_leg[pfx] = int(m.jnt_dofadr[jid])

    # Apply per-wheel frictionloss and passive damping in FL, FR, RL, RR order
    for idx, pfx in enumerate(leg_names):
        if pfx in vadr_by_leg:
            va = vadr_by_leg[pfx]
            m.dof_frictionloss[va] = float(cfg.wheel_frictionloss[idx])
            m.dof_damping[va] = float(cfg.wheel_damping[idx])

    # Optional leg frictionloss
    if cfg.leg_frictionloss is not None:
        for va in env.info["leg_vadr"]:
            m.dof_frictionloss[int(va)] = float(cfg.leg_frictionloss)

    # Shift base_link CoM
    base_bid = env.info["base_bid"]
    if cfg.com_x_delta != 0.0 or cfg.com_z_delta != 0.0:
        m.body_ipos[base_bid, 0] += float(cfg.com_x_delta)
        m.body_ipos[base_bid, 2] += float(cfg.com_z_delta)
        mujoco.mj_setConst(m, d)

    # Update wheel_kd on runner (mapped in runner wheel order, which is FL, FR, RL, RR)
    if np.ndim(cfg.wheel_kd) == 0:
        env.runner.kd_wheel = float(cfg.wheel_kd)
    else:
        env.runner.kd_wheel = np.asarray(cfg.wheel_kd, dtype=np.float64)

    # Resolve ground & wheel geom ids for 4-wheel contact measurement
    ground_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    wheel_geom_ids = []
    for gid in range(m.ngeom):
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gid])) or ""
        if (m.geom_contype[gid] or m.geom_conaffinity[gid]) and ("wheel" in bname or "foot" in bname or "wheel" in gname or "foot" in gname):
            wheel_geom_ids.append(gid)

    return {
        "ground_id": ground_id,
        "wheel_geom_ids": wheel_geom_ids,
        "vadr_by_leg": vadr_by_leg,
        "whl_vadr": whl_vadr,
    }


def make_env_500hz(cfg: Real2SimCfg, terrain=None, seed: int = 0) -> tuple[sm.B2WMuJoCoEnv, dict[str, Any]]:
    sm.SIM_DT = DT
    sm.SUBSTEPS = SUBSTEPS
    runner = V4()
    env = sm.B2WMuJoCoEnv(
        runner,
        terrain=terrain,
        mu=float(cfg.mu),
        payload_kg=float(cfg.payload_kg),
        lidar_cfg=sm.LidarSimCfg.realistic() if cfg.sensor_noise else sm.LidarSimCfg.clean(),
        seed=seed,
    )
    meta = apply_real2sim_physics(env, cfg)
    return env, meta


def step_500hz_with_metrics(
    env: sm.B2WMuJoCoEnv,
    meta: dict[str, Any],
    a_cur: np.ndarray,
    a_prev: np.ndarray,
    delay_ticks: int,
    calf_bias_nm: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    push_dv: tuple[float, float] | None = None,
) -> dict[str, Any]:
    if push_dv is not None:
        env.data.qvel[0] += float(push_dv[0])
        env.data.qvel[1] += float(push_dv[1])

    m, d = env.model, env.data
    leg_qadr = env.info["leg_qadr"]
    leg_vadr = env.info["leg_vadr"]
    whl_vadr = env.info["whl_vadr"]
    leg_act = env.info["leg_act"]
    whl_act = env.info["whl_act"]
    calf_local = env.runner.calf_local_idx
    bias_arr = np.asarray(calf_bias_nm, dtype=np.float64)
    has_calf_bias = bool(np.any(bias_arr != 0.0))

    ground_id = meta["ground_id"]
    w_gids = meta["wheel_geom_ids"]
    wheel_taus = []
    touch4_count = 0
    min_touch = 4

    for sub in range(SUBSTEPS):
        a_eff = a_prev if sub < delay_ticks else a_cur
        q_l = d.qpos[leg_qadr]
        qd_l = d.qvel[leg_vadr]
        qd_w = d.qvel[whl_vadr]
        tau_l, tau_w = env.runner.compute_torques(q_l, qd_l, qd_w, a_eff)
        if has_calf_bias:
            tau_l = tau_l.copy()
            tau_l[calf_local] = np.clip(
                tau_l[calf_local] + bias_arr,
                -env.runner.leg_effort_limit[calf_local],
                env.runner.leg_effort_limit[calf_local],
            )
        d.ctrl[leg_act] = tau_l
        d.ctrl[whl_act] = tau_w
        mujoco.mj_step(m, d)
        wheel_taus.append(np.abs(tau_w).copy())

        if ground_id >= 0 and w_gids:
            ncon = d.ncon
            if ncon > 0:
                pairs = d.contact.geom[:ncon]
                hit = pairs[np.any(pairs == ground_id, axis=1)]
                touching = sum(1 for gid in w_gids if np.any(hit == gid))
            else:
                touching = 0
            min_touch = min(min_touch, touching)
            if touching >= 4:
                touch4_count += 1

    mujoco.mj_forward(m, d)
    return {
        "wheel_taus": np.asarray(wheel_taus, dtype=np.float64),
        "touch4_frac": touch4_count / SUBSTEPS,
        "min_touch": min_touch,
    }


def build_command_profile(
    total_s: float,
    segments: list[tuple[float, float, float, float]],
    ramp_s: float = 0.8,
) -> np.ndarray:
    """Build smooth [N, 4] command array (vx, vy=0, wz, z=0.55) at 50 Hz.

    segments: list of (t_start, t_end, vx, wz).
    """
    n = int(round(total_s * 50)) + 1
    t = np.arange(n, dtype=np.float64) * 0.02
    cmd = np.zeros((n, 4), dtype=np.float32)
    cmd[:, 3] = 0.55
    for t0, t1, vx, wz in segments:
        gate = smooth((t - t0) / ramp_s) * smooth((t1 - t) / ramp_s)
        cmd[:, 0] += (vx * gate).astype(np.float32)
        cmd[:, 2] += (wz * gate).astype(np.float32)
    return cmd
