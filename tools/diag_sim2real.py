# SPDX-License-Identifier: MIT
"""Zero-retrain 12-condition Sim2Real + LiDAR stress-test, 3-band PSD & WorldModel diagnostic for SuperMimic-B2W.

Evaluates a trained B2-W Scan checkpoint across 12 physical + LiDAR perception stress conditions:
   1. nominal            : clean scan, mu=1.0, rest=0.0, delay=0 ms, payload=0, oracle lookahead
   2. const_goal         : zero-order-hold joystick lookahead (repeats current cmd[f] K times)
   3. delay_20ms         : 1-control-step (20 ms) actuator latency
   4. low_friction       : slippery gravel / wet tile friction (mu=0.35)
   5. high_restitution   : elastic / bouncy contact (restitution=0.15)
   6. payload_10kg       : +10 kg base payload (proportional inertia) & +5 cm z CoM shift
   7. sensor_bias        : fixed per-episode joint zero-offset (+/-0.03 rad) + IMU tilt/gyro bias
   8. push_disturb       : periodic lateral/longitudinal velocity impulses (+/-0.40 m/s)
   9. scan_drift_noise   : 4 cm xy drift + 2.5 cm z bias + 0.035 rad yaw drift + 1.5 cm Gaussian noise + spikes
  10. scan_delay_80ms    : 12.5 Hz ZOH map refresh (period=4) + 80 ms perception lag (delay=4 steps)
  11. scan_dropout_20pct : 20% blind-spot cell dropout + 2x2 occlusion patches + 1.2 cm noise
  12. combined_real      : mu=0.50 + rest=0.08 + 10 ms delay + +6 kg payload (+3 cm z CoM) + const_goal
                           + sensor_bias + realistic LiDAR degradation (3 cm drift, 2 cm z bias, 40 ms lag, 10% dropout)

Also computes:
  - 3-band PSD of arm-mount vertical acceleration `a_mount_z` (<2 Hz, 2-8 Hz, 8-25 Hz)
  - Steady-cruise velocity smoothness `vx_std` and worst speed dip `vx_drop_max`
  - First/second-order action smoothness (`da1_rms`, `da2_rms`) & peak joint torque utilization
  - Deterministic WorldModel vs real PhysX 1-step & 8-step state error & reward parity
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description="12-condition Sim2Real + LiDAR stress & WM parity diagnostic for B2-W")
parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (.pt)")
parser.add_argument("--terrain", type=str, default="eval_b2w", choices=["flat", "eval_b2w", "playground_diversity"])
parser.add_argument("--terrain_scale", type=float, default=1.0)
parser.add_argument("--prefer_primitive", type=int, default=0, choices=[0, 1])
parser.add_argument("--out_json", type=str, default=None, help="Optional path to save diagnostic JSON")
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402

import supermimic_b2w.networks as networks  # noqa: E402
from supermimic_b2w import exit_fast  # noqa: E402
from supermimic_b2w.command import CMD_DIM, CommandLib  # noqa: E402
from supermimic_b2w.env import B2WSim, make_b2w_robot_cfg, make_material, make_scene_cfg, make_sim_cfg  # noqa: E402
from supermimic_b2w.mdp import MDP, XI_DIM, RewardCfg, normalize_xi  # noqa: E402
from supermimic_b2w.networks import Policy, WorldModel  # noqa: E402
from supermimic_b2w.spec import (  # noqa: E402
    ACTION_SCALE_HIP,
    ACTION_SCALE_WHEEL,
    CONTROL_DT,
    DECIMATION,
    EFFORT_LIMIT_WHEEL,
    KD_CALF,
    KD_HIP,
    KD_THIGH,
    KD_WHEEL,
    KP_CALF,
    KP_HIP,
    KP_THIGH,
    WHEEL_VEL_LIMIT,
    Z_RESET_DEFAULT,
    Z_STAND_DEFAULT,
    build_spec,
)
from supermimic_b2w.terrain import TERRAIN_DIM, build_terrain  # noqa: E402


def _t(v):
    return v.torch if hasattr(v, "torch") else v


def _infer_mlp_dims(state_dict: dict[str, torch.Tensor], prefix: str) -> tuple[list[int], int | None]:
    linear_keys = []
    for k, v in state_dict.items():
        if k.startswith(prefix) and k.endswith(".weight") and v.ndim == 2:
            parts = k[len(prefix) :].split(".")
            if parts and parts[0].isdigit():
                linear_keys.append((int(parts[0]), k))
    linear_keys.sort(key=lambda item: item[0])
    if not linear_keys:
        return [], None
    outs = [int(state_dict[k].shape[0]) for _, k in linear_keys]
    return outs[:-1], outs[-1]


def _make_world_stress(
    sim_cfg,
    terrain,
    kp_hip: float = KP_HIP,
    kd_hip: float = KD_HIP,
    kp_thigh: float = KP_THIGH,
    kd_thigh: float = KD_THIGH,
    kp_calf: float = KP_CALF,
    kd_calf: float = KD_CALF,
    use_armature: bool = True,
    prefer_primitive: bool = False,
):
    """Spawn world with ground mu=1.2 (combine='min') & rest=0.0 (combine='max') so robot shapes control contact."""
    robot_cfg = make_b2w_robot_cfg(
        kp_hip=kp_hip,
        kd_hip=kd_hip,
        kp_thigh=kp_thigh,
        kd_thigh=kd_thigh,
        kp_calf=kp_calf,
        kd_calf=kd_calf,
        use_armature=use_armature,
        prefer_primitive=prefer_primitive,
    )
    sim = SimulationContext(sim_cfg)
    if terrain is not None:
        from isaaclab.terrains.utils import create_prim_from_mesh

        mesh = terrain.to_trimesh()
        create_prim_from_mesh(
            "/World/ground",
            mesh,
            physics_material=make_material(1.2, combine_mode="min", restitution=0.0, restitution_combine_mode="max"),
        )
    scene_cfg = make_scene_cfg(
        num_envs=1,
        robot_cfg=robot_cfg,
        env_spacing=3.5,
        friction=1.2,
        use_ground_plane=(terrain is None),
        friction_combine="min",
        restitution=0.0,
        restitution_combine="max",
    )
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    return sim, scene, scene["robot"]


def _band_rms(x: np.ndarray, dt: float = CONTROL_DT) -> dict[str, float]:
    """Split signal RMS into frequency bands (<2 Hz, 2-8 Hz, 8-25 Hz) using Parseval's theorem."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 8:
        return {"lt2Hz": 0.0, "2_8Hz": 0.0, "8_25Hz": 0.0, "total_rms": 0.0}
    freqs = np.fft.rfftfreq(n, d=dt)
    fft = np.fft.rfft(x)
    psd = (np.abs(fft) ** 2) / (n * n)
    if n % 2 == 0:
        psd[1:-1] *= 2.0
    else:
        psd[1:] *= 2.0
    return {
        "lt2Hz": float(np.sqrt(psd[freqs < 2.0].sum())),
        "2_8Hz": float(np.sqrt(psd[(freqs >= 2.0) & (freqs < 8.0)].sum())),
        "8_25Hz": float(np.sqrt(psd[freqs >= 8.0].sum())),
        "total_rms": float(np.sqrt(np.mean(x**2))),
    }


def _configure_scan_condition(env: B2WSim, profile: str) -> None:
    if profile == "clean":
        env.set_scan_profile(
            xy_drift=(0.0, 0.0), yaw_drift=0.0, z_bias=0.0, noise_std=0.0,
            dropout_prob=0.0, outlier_prob=0.0, outlier_amp=0.0, blur_alpha=0.0,
            update_period=1, delay_steps=0, patch_dropout_prob=0.0,
        )
    elif profile == "drift_noise":
        env.set_scan_profile(
            xy_drift=(0.04, -0.03), yaw_drift=0.035, z_bias=0.025, noise_std=0.015,
            dropout_prob=0.0, outlier_prob=0.015, outlier_amp=0.08, blur_alpha=0.15,
            update_period=1, delay_steps=0, patch_dropout_prob=0.0,
        )
    elif profile == "delay_80ms":
        env.set_scan_profile(
            xy_drift=(0.0, 0.0), yaw_drift=0.0, z_bias=0.0, noise_std=0.010,
            dropout_prob=0.0, outlier_prob=0.0, outlier_amp=0.0, blur_alpha=0.10,
            update_period=4, delay_steps=4, patch_dropout_prob=0.0,
        )
    elif profile == "dropout_20pct":
        env.set_scan_profile(
            xy_drift=(0.0, 0.0), yaw_drift=0.0, z_bias=0.0, noise_std=0.012,
            dropout_prob=0.20, outlier_prob=0.010, outlier_amp=0.07, blur_alpha=0.10,
            update_period=1, delay_steps=0, patch_dropout_prob=0.45,
        )
    elif profile == "realistic":
        env.set_scan_profile(
            xy_drift=(0.03, -0.02), yaw_drift=0.025, z_bias=0.020, noise_std=0.012,
            dropout_prob=0.10, outlier_prob=0.010, outlier_amp=0.07, blur_alpha=0.15,
            update_period=3, delay_steps=2, patch_dropout_prob=0.25,
        )
    else:
        raise ValueError(f"Unknown scan profile: {profile}")


def main() -> None:
    dev = args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    meta = ck.get("args", {})
    pi_sd = ck["pi"]
    z_stand = float(ck.get("z_stand", Z_STAND_DEFAULT))
    z_reset = max(float(ck.get("z_reset", meta.get("z_reset", Z_RESET_DEFAULT))), 0.595)
    hip_scale = float(meta.get("hip_action_scale", ACTION_SCALE_HIP))
    kp_hip = float(ck.get("kp_hip", meta.get("kp_hip", KP_HIP)))
    kd_hip = float(ck.get("kd_hip", meta.get("kd_hip", KD_HIP)))
    kp_thigh = float(ck.get("kp_thigh", meta.get("kp_thigh", KP_THIGH)))
    kd_thigh = float(ck.get("kd_thigh", meta.get("kd_thigh", KD_THIGH)))
    kp_calf = float(ck.get("kp_calf", meta.get("kp_calf", KP_CALF)))
    kd_calf = float(ck.get("kd_calf", meta.get("kd_calf", KD_CALF)))
    use_armature = bool(ck.get("use_armature", True))
    use_prev_action = bool(ck.get("use_prev_action", True))
    xi_dim = int(ck.get("xi_dim", XI_DIM))
    K = int(meta.get("goal_frames", 10))
    Hh = int(meta.get("hist", 8))
    scan_dim = int(ck.get("scan_dim", TERRAIN_DIM if int(meta.get("policy_scan", 1)) else 0))
    terrain_dim = int(ck.get("terrain_dim", TERRAIN_DIM if args.terrain != "flat" else 0))
    networks.AMP_DTYPE = torch.bfloat16 if meta.get("amp", "none") == "bf16" else None

    enc_h, z_d = _infer_mlp_dims(pi_sd, "enc.")
    dec_h, _ = _infer_mlp_dims(pi_sd, "dec.")
    sc_h, sc_z = _infer_mlp_dims(pi_sd, "scan_enc.")
    scan_z_dim = int(ck.get("scan_z_dim", sc_z if sc_z is not None else meta.get("scan_z_dim", 64)))
    scan_hidden = list(ck.get("scan_hidden", sc_h if sc_h else meta.get("scan_hidden", [256, 128])))

    terrain = build_terrain(args.terrain, device=dev, scale=args.terrain_scale)
    sim_cfg = make_sim_cfg(dev, friction=1.2, combine_mode="min", restitution=0.0, restitution_combine_mode="max")
    sim, scene, robot = _make_world_stress(
        sim_cfg,
        terrain,
        kp_hip=kp_hip,
        kd_hip=kd_hip,
        kp_thigh=kp_thigh,
        kd_thigh=kd_thigh,
        kp_calf=kp_calf,
        kd_calf=kd_calf,
        use_armature=use_armature,
        prefer_primitive=bool(args.prefer_primitive),
    )

    lim = _t(robot.data.joint_pos_limits)
    qd_lim = _t(robot.data.joint_vel_limits)
    default_q = _t(robot.data.default_joint_pos)[0].clone()
    spec = build_spec(
        robot.joint_names,
        q_lo=lim[0, :, 0].clone(),
        q_hi=lim[0, :, 1].clone(),
        hip_action_scale=hip_scale,
        kp_hip=kp_hip,
        kd_hip=kd_hip,
        kp_thigh=kp_thigh,
        kd_thigh=kd_thigh,
        kp_calf=kp_calf,
        kd_calf=kd_calf,
    )

    if args.terrain == "eval_b2w":
        cmd = CommandLib.eval_suite_b2w(device=dev, z_stand=z_stand)
    elif args.terrain == "playground_diversity":
        cmd = CommandLib.eval_suite_playground(device=dev, z_stand=z_stand)
    else:
        cmd = CommandLib.eval_suite_flat(device=dev, z_stand=z_stand)

    mdp = MDP(
        spec,
        cmd,
        default_q=default_q,
        cfg=RewardCfg(term_height=max(0.28, z_stand - 0.26)),
        xi_dim=xi_dim,
        qd_limit=qd_lim[0] * 1.5,
        terrain=terrain,
    )
    env = B2WSim(
        sim,
        scene,
        robot,
        spec,
        cmd,
        mdp,
        eval_mode=True,
        reset_noise=False,
        z_stand=z_reset,
        friction=1.0,
        scan_dr=False,
        terrain=terrain,
    )

    pi_obs_dim = int(pi_sd["obs_norm.mean"].shape[0])
    pi = Policy(
        pi_obs_dim,
        spec.na,
        CMD_DIM * K,
        hist=Hh,
        z_dim=int(z_d or 32),
        enc_hidden=enc_h or (512, 256),
        scan_dim=scan_dim,
        scan_z_dim=scan_z_dim,
        scan_hidden=scan_hidden,
        dec_hidden=dec_h or (1024, 512, 256),
    ).to(dev)
    pi.load_state_dict(pi_sd)
    pi.eval()

    wm = None
    if "wm" in ck:
        wm_hidden = meta.get("wm_hidden", [1024, 1024, 1024])
        wm = WorldModel(
            mdp.inv_dim,
            spec.na,
            xi_dim,
            mdp.wm_out_dim,
            hidden=wm_hidden,
            terrain_dim=terrain_dim,
            use_prev_action=use_prev_action,
        ).to(dev)
        wm.load_state_dict(ck["wm"])
        wm.eval()

    base_id = env._find_base_body_id()
    assert base_id is not None
    orig_masses = robot.root_physx_view.get_masses().clone()
    orig_inertias = robot.root_physx_view.get_inertias().clone()
    orig_coms = robot.root_physx_view.get_coms().clone()
    orig_mats = robot.root_physx_view.get_material_properties().clone()
    print(
        f"[diag] ckpt={args.ckpt} (it={ck.get('iteration')}, scan_dim={scan_dim}, xi_dim={xi_dim}) | "
        f"base_mass={float(orig_masses[0, base_id]):.2f}kg (total={float(orig_masses[0].sum()):.2f}kg)",
        flush=True,
    )

    def set_robot_physics(mu: float, restitution: float, extra_mass_kg: float, extra_com_z: float) -> None:
        ids = torch.tensor([0], dtype=torch.int32, device=orig_mats.device)
        mats = orig_mats.clone()
        mats[..., 0] = float(mu)
        mats[..., 1] = float(mu)
        if mats.shape[-1] >= 3:
            mats[..., 2] = float(restitution)
        robot.root_physx_view.set_material_properties(mats, ids)

        masses = orig_masses.clone()
        old_m = float(masses[0, base_id])
        new_m = max(15.0, old_m + float(extra_mass_kg))
        masses[0, base_id] = new_m
        robot.root_physx_view.set_masses(masses, ids)

        try:
            inertias = orig_inertias.clone()
            inertias[0, base_id] *= new_m / max(old_m, 1.0)
            robot.root_physx_view.set_inertias(inertias, ids)
        except Exception:  # noqa: BLE001
            pass

        coms = orig_coms.clone()
        coms[0, base_id, 2] += float(extra_com_z)
        robot.root_physx_view.set_coms(coms, ids)

    rng = np.random.default_rng(args.seed)
    q_bias_vec = torch.from_numpy(rng.uniform(-0.03, 0.03, size=(1, spec.nq)).astype(np.float32)).to(dev)
    g_bias_vec = torch.from_numpy(np.array([[0.025, -0.020, 0.0]], dtype=np.float32)).to(dev)
    w_bias_vec = torch.from_numpy(np.array([[0.035, -0.030, 0.025]], dtype=np.float32)).to(dev)

    # 12-condition Sim2Real + LiDAR perception stress suite
    conditions = [
        {"name": "nominal",            "mu": 1.00, "rest": 0.00, "delay_sub": 0, "mass":  0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": False, "scan": "clean"},
        {"name": "const_goal",         "mu": 1.00, "rest": 0.00, "delay_sub": 0, "mass":  0.0, "com_z": 0.00, "const_goal": True,  "bias": False, "push": False, "scan": "clean"},
        {"name": "delay_20ms",         "mu": 1.00, "rest": 0.00, "delay_sub": 4, "mass":  0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": False, "scan": "clean"},
        {"name": "low_friction",       "mu": 0.35, "rest": 0.00, "delay_sub": 0, "mass":  0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": False, "scan": "clean"},
        {"name": "high_restitution",   "mu": 1.00, "rest": 0.15, "delay_sub": 0, "mass":  0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": False, "scan": "clean"},
        {"name": "payload_10kg",       "mu": 1.00, "rest": 0.00, "delay_sub": 0, "mass": 10.0, "com_z": 0.05, "const_goal": False, "bias": False, "push": False, "scan": "clean"},
        {"name": "sensor_bias",        "mu": 1.00, "rest": 0.00, "delay_sub": 0, "mass":  0.0, "com_z": 0.00, "const_goal": False, "bias": True,  "push": False, "scan": "clean"},
        {"name": "push_disturb",       "mu": 1.00, "rest": 0.00, "delay_sub": 0, "mass":  0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": True,  "scan": "clean"},
        {"name": "scan_drift_noise",   "mu": 1.00, "rest": 0.00, "delay_sub": 0, "mass":  0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": False, "scan": "drift_noise"},
        {"name": "scan_delay_80ms",    "mu": 1.00, "rest": 0.00, "delay_sub": 0, "mass":  0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": False, "scan": "delay_80ms"},
        {"name": "scan_dropout_20pct", "mu": 1.00, "rest": 0.00, "delay_sub": 0, "mass":  0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": False, "scan": "dropout_20pct"},
        {"name": "combined_real",      "mu": 0.50, "rest": 0.08, "delay_sub": 2, "mass":  6.0, "com_z": 0.03, "const_goal": True,  "bias": True,  "push": False, "scan": "realistic"},
    ]

    env_id0 = torch.tensor([0], dtype=torch.long, device=dev)
    lane_map = {name: xy for name, xy in (terrain.eval_lanes if terrain is not None else [])}
    leg_kp = torch.tensor(spec.leg_kp, device=dev)
    leg_kd = torch.tensor(spec.leg_kd, device=dev)
    leg_eff = torch.tensor(spec.leg_effort_limit, device=dev)
    leg_scales = torch.tensor(spec.leg_action_scales, device=dev)
    hip_loc = torch.tensor(spec.hip_local_idx, dtype=torch.long, device=dev)
    thigh_loc = torch.tensor(spec.thigh_local_idx, dtype=torch.long, device=dev)
    calf_loc = torch.tensor(spec.calf_local_idx, dtype=torch.long, device=dev)
    r_mount_b = torch.tensor(spec.back_offset, dtype=torch.float32, device=dev)
    mount_z_off = float(spec.back_offset[2])

    results = {
        "ckpt": args.ckpt,
        "terrain": args.terrain,
        "terrain_scale": args.terrain_scale,
        "scan_dim": scan_dim,
        "conditions": {},
    }

    for cond in conditions:
        set_robot_physics(cond["mu"], cond["rest"], cond["mass"], cond["com_z"])
        _configure_scan_condition(env, cond["scan"])
        delay_sub = int(cond["delay_sub"])
        env.delay_substeps_max = delay_sub
        env.delay_substeps.fill_(delay_sub)

        per_clip = {}
        wm_1step_errs, wm_8step_errs = [], []
        sim_rew_norm_all, imag_rew_norm_all = [], []

        for c_idx, cname in enumerate(cmd.names):
            start_f = int(cmd.clip_start[c_idx])
            length = int(cmd.clip_len[c_idx]) - 1
            reset_xy = torch.tensor([lane_map[cname]], dtype=torch.float32, device=dev) if cname in lane_map else None
            env.reset(env_id0, frames=torch.tensor([start_f], dtype=torch.long, device=dev), reset_xy=reset_xy)
            # Re-pin exact substep delay after reset (reset samples 0..delay_substeps_max)
            env.delay_substeps.fill_(delay_sub)

            obs_hist = None
            a_prev1 = torch.zeros(1, spec.na, device=dev)
            a_prev2 = torch.zeros(1, spec.na, device=dev)

            vx_l, vxc_l, wz_e, h_mnt_e, tilt_l, ab_l, hip_l, hip_m = [], [], [], [], [], [], [], []
            da1_l, da2_l, tau_hip_u, tau_thigh_u, tau_calf_u, tau_whl_u = [], [], [], [], [], []
            min_wb_m = 10.0
            wheel_sat_steps = 0
            traj_S, traj_a = [], []
            failed = False

            for step_i in range(length):
                if cond["push"] and step_i > 25 and step_i % 125 == 0:
                    sign = 1.0 if ((step_i // 125 + c_idx) % 2 == 0) else -1.0
                    vel = env._root_vel(robot.data).clone()
                    vel[0, 1] += sign * 0.40
                    vel[0, 0] += 0.25 * sign
                    robot.write_root_link_velocity_to_sim(vel, env_ids=env_id0)

                S = env.state()
                f = env.f
                cur_cmd = cmd.cmd_at(f)
                o = mdp.obs(S, a_prev1, gait_phase=env.gait_phase())
                if o.shape[-1] > pi_obs_dim:
                    o = o[..., :pi_obs_dim]
                if cond["bias"]:
                    o = mdp.add_obs_bias(o, q_bias_vec, g_bias_vec, w_bias_vec)

                if obs_hist is None:
                    obs_hist = o.unsqueeze(1).repeat(1, Hh, 1)
                else:
                    obs_hist = torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), dim=1)

                scan = None
                if scan_dim > 0:
                    scan = env.get_policy_scan(S=S, advance=True) if terrain is not None else torch.zeros(1, scan_dim, device=dev)

                g = cur_cmd.repeat(1, K) if cond["const_goal"] else cmd.goal(f, K)
                with torch.no_grad():
                    a_cmd = torch.clamp(pi(obs_hist, g, scan=scan), -spec.action_clip, spec.action_clip)

                # env.step uses env.delay_substeps (0..4 substeps = 0..20 ms) smoothly!
                out = env.step(a_cmd, scan_obs=scan)
                S1 = mdp.unflatten_state(out["s1"])
                p1, R1, v1, w1, q1, qd1 = S1
                f_next = torch.minimum(f + 1, cmd.clip_end[cmd.clip_id[f]])
                next_cmd = cmd.cmd_at(f_next)
                fx, fy = R1[0, 0, 0], R1[0, 1, 0]
                fn = math.sqrt(float(fx * fx + fy * fy) + 1e-8)
                v_fwd = float((v1[0, 0] * fx + v1[0, 1] * fy) / fn)
                wz_val = float((R1[0].T @ w1[0])[2])
                tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(R1[0, 2, 2])))))
                h_sm = float(terrain.smooth_height(p1[:, :2])[0]) if terrain is not None else 0.0
                z_mnt = float((p1[0] + R1[0] @ r_mount_b)[2])
                z_mnt_ref = h_sm + float(next_cmd[0, 3]) + mount_z_off

                vx_l.append(v_fwd)
                vxc_l.append(float(next_cmd[0, 0]))
                wz_e.append(wz_val - float(next_cmd[0, 2]))
                h_mnt_e.append(z_mnt - z_mnt_ref)
                tilt_l.append(tilt_deg)
                ab_l.append(out["a_back"][0].cpu().numpy())
                hip_l.append(math.degrees(float(out["terms"]["hip_dev_rms"][0])))
                hip_m.append(math.degrees(float(out["terms"]["hip_dev_max"][0])))
                if "min_wheelbase_m" in out["terms"]:
                    min_wb_m = min(min_wb_m, float(out["terms"]["min_wheelbase_m"][0]))
                da1_l.append(float((a_cmd - a_prev1).norm()))
                if step_i >= 2:
                    da2_l.append(float((a_cmd - 2.0 * a_prev1 + a_prev2).norm()))

                q_tgt = mdp.default_q_leg + leg_scales * a_cmd[0, : spec.nl]
                tau_leg = (leg_kp * (q_tgt - q1[0]) - leg_kd * qd1[0, : spec.nl]).abs() / leg_eff
                v_w_tgt = torch.clamp(ACTION_SCALE_WHEEL * a_cmd[0, spec.nl :], -WHEEL_VEL_LIMIT, WHEEL_VEL_LIMIT)
                tau_whl = (KD_WHEEL * (v_w_tgt - qd1[0, spec.nl :])).abs() / EFFORT_LIMIT_WHEEL
                tau_hip_u.append(float(tau_leg[hip_loc].max()))
                tau_thigh_u.append(float(tau_leg[thigh_loc].max()))
                tau_calf_u.append(float(tau_leg[calf_loc].max()))
                tw_max_step = float(tau_whl.max())
                tau_whl_u.append(tw_max_step)
                if tw_max_step >= 0.98:
                    wheel_sat_steps += 1

                if cond["name"] == "nominal":
                    sim_rew_norm_all.append(float(out["r"][0] / mdp.max_step_reward))
                    traj_S.append(tuple(t.clone() for t in S))
                    traj_a.append(a_cmd.clone())

                a_prev2 = a_prev1
                a_prev1 = a_cmd
                if bool(out["term"][0]):
                    failed = True

            ab_arr = np.asarray(ab_l, dtype=np.float64)
            vx_arr, vxc_arr = np.asarray(vx_l, dtype=np.float64), np.asarray(vxc_l, dtype=np.float64)
            cruise_mask = np.abs(vxc_arr) > 0.30
            if np.any(cruise_mask):
                vx_std = float(np.std(vx_arr[cruise_mask] - vxc_arr[cruise_mask]))
                signed_drop = np.sign(vxc_arr[cruise_mask]) * (vxc_arr[cruise_mask] - vx_arr[cruise_mask])
                vx_drop_max = float(np.max(np.maximum(signed_drop, 0.0)))
            else:
                vx_std = float(np.std(vx_arr - vxc_arr))
                vx_drop_max = 0.0

            psd = _band_rms(ab_arr[:, 2], CONTROL_DT)
            az_rms = float(np.sqrt(np.mean(ab_arr[:, 2] ** 2)))
            steady_az_rms = float(np.sqrt(np.mean(ab_arr[25:, 2] ** 2))) if len(ab_arr) > 25 else az_rms
            a_p95 = float(np.percentile(np.linalg.norm(ab_arr, axis=-1), 95))
            per_clip[cname] = {
                "vx_rmse": float(np.sqrt(np.mean((vx_arr - vxc_arr) ** 2))),
                "vx_std": vx_std,
                "vx_drop_max": vx_drop_max,
                "wz_rmse": float(np.sqrt(np.mean(np.square(wz_e)))),
                "z_mount_smooth_rmse": float(np.sqrt(np.mean(np.square(h_mnt_e)))),
                "tilt_rms_deg": float(np.sqrt(np.mean(np.square(tilt_l)))),
                "a_mount_z_rms": az_rms,
                "steady_a_mount_z_rms": steady_az_rms,
                "a_back_z_rms": az_rms,
                "a_mount_p95": a_p95,
                "a_back_p95": a_p95,
                "hip_dev_rms_deg": float(np.sqrt(np.mean(np.square(hip_l)))),
                "hip_dev_max_deg": float(np.max(hip_m)),
                "min_wheelbase_m": float(min_wb_m),
                "wheel_sat_frac": float(wheel_sat_steps / max(length, 1)),
                "da1_rms": float(np.sqrt(np.mean(np.square(da1_l)))),
                "da2_rms": float(np.sqrt(np.mean(np.square(da2_l)))) if da2_l else 0.0,
                "tau_util": {
                    "hip_max": float(np.max(tau_hip_u)),
                    "thigh_max": float(np.max(tau_thigh_u)),
                    "calf_max": float(np.max(tau_calf_u)),
                    "wheel_max": float(np.max(tau_whl_u)),
                },
                "az_psd": psd,
                "survived": not failed,
            }

            # Deterministic WorldModel 1-step & 8-step parity check on nominal trajectory
            if cond["name"] == "nominal" and wm is not None and len(traj_S) >= 20:
                xi_raw = torch.zeros(1, xi_dim, device=dev)
                xi_raw[0, 0] = 1.0
                if xi_dim >= 10:
                    xi_raw[0, 1] = 0.0
                    xi_raw[0, 7] = 1.0
                    xi_raw[0, 8] = 1.0
                    xi_raw[0, 9] = 1.0
                elif xi_dim >= 8:
                    xi_raw[0, 6] = 1.0
                    xi_raw[0, 7] = 1.0
                xi_n = normalize_xi(xi_raw)
                std = wm.out_norm.std().clamp_min(1e-3)
                with torch.no_grad():
                    for t0 in range(10, len(traj_S) - 9, 30):
                        S_hat = traj_S[t0]
                        ab_prev_i = torch.zeros(1, 3, device=dev)
                        for h_i in range(8):
                            rel = terrain.relief(S_hat[0], S_hat[1]) if (terrain is not None and terrain_dim > 0) else None
                            hg = terrain.height(S_hat[0][..., :2]) if (terrain is not None and terrain_dim > 0) else None
                            ap = traj_a[t0 + h_i - 1] if (t0 + h_i > 0) else torch.zeros_like(traj_a[0])
                            ap2 = traj_a[t0 + h_i - 2] if (t0 + h_i > 1) else torch.zeros_like(traj_a[0])
                            S_next = mdp.sanitize(wm.step(S_hat, traj_a[t0 + h_i], xi_n, relief=rel, h_ground=hg, a_prev=ap))
                            e_norm = float(((wm.state_error(S_next, traj_S[t0 + h_i + 1]) / std) ** 2).mean())
                            if h_i == 0:
                                wm_1step_errs.append(e_norm)
                            if h_i == 7:
                                wm_8step_errs.append(e_norm)
                            f_step = torch.tensor([start_f + t0 + h_i + 1], dtype=torch.long, device=dev)
                            r_i, ab_i = mdp.reward(
                                S_hat, S_next, f_step, traj_a[t0 + h_i], ap, a_back_prev=ab_prev_i, a_prev2=ap2, terms=False
                            )
                            if h_i >= 1:
                                imag_rew_norm_all.append(float(r_i[0] / mdp.max_step_reward))
                            ab_prev_i = ab_i
                            S_hat = S_next

        ov_keys = [
            "vx_rmse", "vx_std", "wz_rmse", "z_mount_smooth_rmse",
            "tilt_rms_deg", "a_mount_z_rms", "steady_a_mount_z_rms", "a_back_z_rms", "a_mount_p95", "a_back_p95",
            "hip_dev_rms_deg", "wheel_sat_frac", "da1_rms", "da2_rms",
        ]
        ov = {k: float(np.mean([per_clip[c][k] for c in per_clip])) for k in ov_keys}
        ov["vx_drop_max"] = float(np.max([per_clip[c]["vx_drop_max"] for c in per_clip]))
        ov["hip_dev_max_deg"] = float(np.max([per_clip[c]["hip_dev_max_deg"] for c in per_clip]))
        ov["min_wheelbase_m"] = float(np.min([per_clip[c]["min_wheelbase_m"] for c in per_clip]))
        ov["survival_rate"] = float(np.mean([1.0 if per_clip[c]["survived"] else 0.0 for c in per_clip]))
        ov["az_psd"] = {
            bk: float(np.mean([per_clip[c]["az_psd"][bk] for c in per_clip]))
            for bk in ("lt2Hz", "2_8Hz", "8_25Hz", "total_rms")
        }
        ov["tau_util"] = {
            tk: float(np.max([per_clip[c]["tau_util"][tk] for c in per_clip]))
            for tk in ("hip_max", "thigh_max", "calf_max", "wheel_max")
        }
        if cond["name"] == "nominal" and wm_1step_errs:
            ov["wm_parity"] = {
                "wm_err1_det": float(np.mean(wm_1step_errs)),
                "wm_err8_det": float(np.mean(wm_8step_errs)),
                "sim_rew_det": float(np.mean(sim_rew_norm_all)),
                "imag_rew_det": float(np.mean(imag_rew_norm_all)),
            }

        # Emit `_overall` so compare_runs.py parses stress conditions natively
        results["conditions"][cond["name"]] = {"_overall": ov, "per_clip": per_clip}
        print(
            f"[diag] {cond['name']:18s} | surv={ov['survival_rate']*100:5.1f}% | "
            f"vx={ov['vx_rmse']:.3f}(std {ov['vx_std']:.3f} drop {ov['vx_drop_max']:.2f}) wz={ov['wz_rmse']:.3f} | "
            f"tilt={ov['tilt_rms_deg']:4.2f}deg | az={ov['a_mount_z_rms']:.3f} p95={ov['a_mount_p95']:.2f} | "
            f"hip={ov['hip_dev_rms_deg']:.2f}(max {ov['hip_dev_max_deg']:4.1f}) | "
            f"PSD={ov['az_psd']['lt2Hz']:.3f}/{ov['az_psd']['2_8Hz']:.3f}/{ov['az_psd']['8_25Hz']:.3f}",
            flush=True,
        )
        if "wm_parity" in ov:
            wp = ov["wm_parity"]
            print(
                f"[diag]   WM deterministic parity: err1={wp['wm_err1_det']:.3f} err8={wp['wm_err8_det']:.3f} | "
                f"sim_rew_det={wp['sim_rew_det']:.3f} vs imag_rew_det={wp['imag_rew_det']:.3f} | "
                f"tau_max(hip/thigh/calf/whl)={ov['tau_util']['hip_max']:.2f}/{ov['tau_util']['thigh_max']:.2f}/"
                f"{ov['tau_util']['calf_max']:.2f}/{ov['tau_util']['wheel_max']:.2f}",
                flush=True,
            )

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f_out:
            json.dump(results, f_out, indent=2)
        print(f"[diag] saved 12-condition diagnostic JSON: {args.out_json}", flush=True)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        code = 1
    th = threading.Thread(target=simulation_app.close, daemon=True)
    th.start()
    th.join(20.0)
    exit_fast(code)
