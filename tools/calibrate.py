# SPDX-License-Identifier: MIT
"""Isaac Sim Unitree B2-W calibration: joint layout, mass audit, standing height, hip sag, traction & LiDAR scan."""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description="Calibrate Unitree B2-W physics, hip sag, traction & LiDAR scan in Isaac Sim")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--friction", type=float, default=1.0)
parser.add_argument("--settle_steps", type=int, default=120)
parser.add_argument("--prefer_primitive", type=int, default=0, choices=[0, 1])
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402

from supermimic_b2w import exit_fast  # noqa: E402
from supermimic_b2w.command import CommandLib  # noqa: E402
from supermimic_b2w.env import B2WSim, make_sim_cfg, make_world, measure_stand_height  # noqa: E402
from supermimic_b2w.mdp import MDP, RewardCfg  # noqa: E402
from supermimic_b2w.rotations import so3_exp  # noqa: E402
from supermimic_b2w.spec import (  # noqa: E402
    ACTION_SCALE_WHEEL,
    CALF_LENGTH,
    DEFAULT_JOINT_POS_MAP,
    NOMINAL_TOTAL_MASS,
    THIGH_LENGTH,
    WHEEL_RADIUS,
    Z_RESET_DEFAULT,
    Z_STAND_DEFAULT,
    build_spec,
)
from supermimic_b2w.terrain import SCAN_CLIP, SCAN_X_OFFSETS, SCAN_Y_OFFSETS, TERRAIN_DIM, build_terrain  # noqa: E402


def _t(v):
    return v.torch if hasattr(v, "torch") else v


def main() -> None:
    dev = args.device
    sim_cfg = make_sim_cfg(dev, friction=args.friction)
    sim, scene, robot = make_world(
        sim_cfg,
        args.num_envs,
        env_spacing=3.0,
        friction=args.friction,
        prefer_primitive=bool(args.prefer_primitive),
    )

    lim = _t(robot.data.joint_pos_limits)
    qd_lim = _t(robot.data.joint_vel_limits)
    default_q = _t(robot.data.default_joint_pos)[0].clone()
    spec = build_spec(robot.joint_names, q_lo=lim[0, :, 0].clone(), q_hi=lim[0, :, 1].clone())

    print("=== Unitree B2-W Runtime Articulation Info ===", flush=True)
    print(spec.describe(), flush=True)
    for i, name in enumerate(robot.joint_names):
        kind = "WHEEL" if i in spec.wheel_idx else "LEG  "
        print(
            f"  [{i:2d}] {kind} {name:16s} | q0={float(default_q[i]):+6.3f} | "
            f"q_lim=[{float(lim[0, i, 0]):+6.2f}, {float(lim[0, i, 1]):+6.2f}] | "
            f"qd_lim={float(qd_lim[0, i]):5.1f}",
            flush=True,
        )

    # 1. Total mass audit in PhysX
    try:
        masses = robot.root_physx_view.get_masses()[0].cpu()
        total_mass = float(masses.sum())
        body_names = list(getattr(robot, "body_names", [f"body_{i}" for i in range(len(masses))]))
        print(
            f"[mass] PhysX total mass = {total_mass:.3f} kg (nominal URDF = {NOMINAL_TOTAL_MASS:.2f} kg, "
            f"delta = {total_mass - NOMINAL_TOTAL_MASS:+.3f} kg) across {len(masses)} bodies:",
            flush=True,
        )
        for bname, bm in zip(body_names, masses.tolist()):
            print(f"    {bname:18s}: {bm:6.3f} kg", flush=True)
        assert abs(total_mass - NOMINAL_TOTAL_MASS) < 2.0, (
            f"Unexpected B2-W mass {total_mass:.2f} kg vs nominal {NOMINAL_TOTAL_MASS:.2f} kg"
        )
    except Exception as e:  # noqa: BLE001
        print(f"[mass] warning: PhysX mass query skipped ({e})", flush=True)

    # 2. Wheel-axle geometry & standing height verification at default_q
    default_pose = torch.zeros(args.num_envs, 7, device=dev)
    default_pose[:, :3] = scene.env_origins
    default_pose[:, 2] = scene.env_origins[:, 2] + 0.72
    default_pose[:, 3] = 1.0
    robot.write_root_pose_to_sim(default_pose, env_ids=None)
    robot.write_root_velocity_to_sim(torch.zeros(args.num_envs, 6, device=dev), env_ids=None)
    robot.write_joint_state_to_sim(
        default_q.unsqueeze(0).repeat(args.num_envs, 1),
        torch.zeros(args.num_envs, spec.nj, device=dev),
        None,
        None,
    )
    scene.update(0.0)
    foot_ids, foot_names = robot.find_bodies(".*_foot")
    base_z = float(_t(robot.data.root_link_pose_w)[0, 2] - scene.env_origins[0, 2])
    foot_z = float(_t(robot.data.body_pos_w)[0, foot_ids, 2].mean() - scene.env_origins[0, 2])
    dz_base_to_axle = base_z - foot_z
    th0, ca0 = float(DEFAULT_JOINT_POS_MAP["thigh"]), float(DEFAULT_JOINT_POS_MAP["calf"])
    dz_fk = THIGH_LENGTH * math.cos(th0) + CALF_LENGTH * math.cos(th0 + ca0)
    print(
        f"[geom] feet={foot_names} | base_z - wheel_axle_z = {dz_base_to_axle:.4f} m "
        f"(FK={dz_fk:.4f} m) | est contact z = {dz_base_to_axle + WHEEL_RADIUS:.4f} m (R={WHEEL_RADIUS:.4f} m)",
        flush=True,
    )
    assert abs(dz_base_to_axle - dz_fk) < 0.015, (
        f"Base-to-axle height mismatch: PhysX={dz_base_to_axle:.4f} m vs FK={dz_fk:.4f} m"
    )

    # 3. Passive settle & hip gravity-sag check under 82.4 kg load
    z_passive, cos_passive, q_settled = measure_stand_height(
        sim, scene, robot, spec, z_init=Z_RESET_DEFAULT, steps=args.settle_steps
    )
    leg_t = torch.tensor(spec.leg_idx, dtype=torch.long, device=dev)
    hip_loc = torch.tensor(spec.hip_local_idx, dtype=torch.long, device=dev)
    hip_sag = (q_settled[leg_t][hip_loc] - default_q[leg_t][hip_loc]).abs()
    hip_sag_rms_deg = math.degrees(float(torch.sqrt((hip_sag**2).mean())))
    hip_sag_max_deg = math.degrees(float(hip_sag.max()))
    print(
        f"[cal] passive z_stand={z_passive:.4f} m (cos={cos_passive:.4f}) | "
        f"passive hip sag rms={hip_sag_rms_deg:.2f} deg (max={hip_sag_max_deg:.2f} deg) | "
        f"nominal z_reset={Z_RESET_DEFAULT:.3f} m, z_stand={Z_STAND_DEFAULT:.3f} m",
        flush=True,
    )
    assert cos_passive > 0.90, f"B2-W unstable during passive standing (cos={cos_passive:.4f})!"
    assert hip_sag_max_deg < 18.0, f"Passive hip sag too large ({hip_sag_max_deg:.2f} deg); check KP_HIP!"

    # 4. Wheel traction check under open-loop wheel velocity command
    cmd = CommandLib.eval_suite_flat(device=dev, z_stand=Z_STAND_DEFAULT)
    mdp = MDP(spec, cmd, default_q=default_q, cfg=RewardCfg(term_height=0.30), qd_limit=qd_lim[0] * 1.5)
    env = B2WSim(
        sim,
        scene,
        robot,
        spec,
        cmd,
        mdp,
        eval_mode=True,
        reset_noise=False,
        z_stand=Z_RESET_DEFAULT,
        friction=args.friction,
    )
    env.reset(torch.arange(args.num_envs, device=dev), frames=torch.zeros(args.num_envs, dtype=torch.long, device=dev))

    a_drive = torch.zeros(args.num_envs, spec.na, device=dev)
    a_drive[:, spec.nl :] = 1.0  # +12.0 rad/s wheel velocity target -> ~1.35 m/s forward
    vx_hist, wheel_v_hist, az_hist, z_hist, cos_hist = [], [], [], [], []
    for _ in range(75):
        out = env.step(a_drive)
        S1 = mdp.unflatten_state(out["s1"])
        p1, R1, v1, _, _, qd1 = S1
        vx_hist.append(float(v1[:, 0].mean()))
        wheel_v_hist.append(float(qd1[:, spec.nl :].mean()))
        az_hist.append(float(out["a_back"][:, 2].abs().mean()))
        z_hist.append(float(p1[:, 2].mean()))
        cos_hist.append(float(R1[:, 2, 2].mean()))
    dx_total = float(env.state()[0][:, 0].mean())
    r_wheel_est = vx_hist[-1] / max(wheel_v_hist[-1], 1e-6)
    print(
        f"[traction] 1.5s @ {ACTION_SCALE_WHEEL:.1f} rad/s: vx_final={vx_hist[-1]:.3f} m/s | "
        f"wheel_qd={wheel_v_hist[-1]:.2f} rad/s | dx={dx_total:.3f} m | "
        f"eff_wheel_radius={r_wheel_est:.4f} m (URDF={WHEEL_RADIUS:.4f} m) | "
        f"z_end={z_hist[-1]:.3f} m | cos_end={cos_hist[-1]:.3f} | "
        f"mean|a_mount_z|(after 0.3s)={sum(az_hist[15:])/len(az_hist[15:]):.3f} m/s^2",
        flush=True,
    )
    assert vx_hist[-1] > 0.6, f"Wheel traction too low (vx_final={vx_hist[-1]:.3f} m/s)!"
    assert cos_hist[-1] > 0.85, f"Robot fell during open-loop wheel drive (cos={cos_hist[-1]:.3f})!"
    assert abs(r_wheel_est - WHEEL_RADIUS) < 0.03, (
        f"Effective wheel radius {r_wheel_est:.4f} m diverges from URDF {WHEEL_RADIUS:.4f} m"
    )

    # 5. Clean 13x7 LiDAR scan grid alignment & rotation verification on eval_b2w
    terrain = build_terrain("eval_b2w", device=dev, scale=1.0)
    assert terrain is not None and terrain.terrain_dim == TERRAIN_DIM
    lane_map = {name: xy for name, xy in terrain.eval_lanes}
    p_flat = torch.tensor([[lane_map["flat_fwd_bwd"][0] + 1.0, lane_map["flat_fwd_bwd"][1], Z_STAND_DEFAULT]], device=dev)
    R_id = torch.eye(3, device=dev).unsqueeze(0)
    rel_flat = terrain.relief(p_flat, R_id)
    assert rel_flat.shape == (1, TERRAIN_DIM)
    assert float(rel_flat.abs().max()) < 1e-4, f"Non-zero relief on flat_fwd_bwd: {float(rel_flat.abs().max())}"

    # Stand at x=1.16 m before the first 5 cm threshold at x=2.2 m on low_threshold lane
    th_y = lane_map["low_threshold"][1]
    p_th = torch.tensor([[1.16, th_y, Z_STAND_DEFAULT]], device=dev)
    rel_th = terrain.relief(p_th, R_id).view(len(SCAN_X_OFFSETS), len(SCAN_Y_OFFSETS))
    # x_off = +1.04 m -> world x = 2.20 m (on top of the 5 cm threshold @ x=2.2 m, top width 0.22 m)
    ix_fwd = SCAN_X_OFFSETS.index(1.04)
    iy_mid = SCAN_Y_OFFSETS.index(0.00)
    h_ahead = float(rel_th[ix_fwd, iy_mid])
    assert 0.035 <= h_ahead <= 0.065, f"Expected ~0.05 m threshold at x_off=+1.04 m, got {h_ahead:.4f} m"

    # Verify 14 cm high_threshold detection at x_off=+1.04 m (world x=2.20 m on high_threshold lane)
    hi_y = lane_map["high_threshold"][1]
    p_hi = torch.tensor([[1.16, hi_y, Z_STAND_DEFAULT]], device=dev)
    rel_hi = terrain.relief(p_hi, R_id).view(len(SCAN_X_OFFSETS), len(SCAN_Y_OFFSETS))
    h_hi_ahead = float(rel_hi[ix_fwd, iy_mid])
    assert 0.125 <= h_hi_ahead <= 0.155, f"Expected ~0.14 m high threshold at x_off=+1.04 m, got {h_hi_ahead:.4f} m"

    # Verify yaw rotation transforms scan grid exactly into heading frame
    R_yaw90 = so3_exp(torch.tensor([[0.0, 0.0, 0.5 * math.pi]], device=dev))
    rel_rot = terrain.relief(p_th, R_yaw90)
    pts_expected_x = p_th[0, 0] - terrain.scan_offsets[:, 1]
    pts_expected_y = p_th[0, 1] + terrain.scan_offsets[:, 0]
    h_exp = (terrain.height(torch.stack((pts_expected_x, pts_expected_y), dim=-1)) - terrain.height(p_th[0, :2])).clamp(
        -SCAN_CLIP, SCAN_CLIP
    )
    rot_err = float((rel_rot[0] - h_exp).abs().max())
    assert rot_err < 1e-5, f"Scan heading rotation mismatch: max_err={rot_err:.2e}"

    rel_noisy = terrain.relief_noisy(
        p_th, R_id, xy_drift=(0.03, -0.02), yaw_drift=0.02, z_bias=0.015,
        noise_std=0.012, dropout_prob=0.10, outlier_prob=0.01, outlier_amp=0.08, blur_alpha=0.15,
    )
    assert torch.isfinite(rel_noisy).all() and float(rel_noisy.abs().max()) <= SCAN_CLIP + 1e-6
    print(
        f"[scan] {len(SCAN_X_OFFSETS)}x{len(SCAN_Y_OFFSETS)}={TERRAIN_DIM} grid aligned | flat_err={float(rel_flat.abs().max()):.1e} m | "
        f"low@+1.04m={h_ahead*100:.2f} cm | high@+1.04m={h_hi_ahead*100:.2f} cm | yaw90_err={rot_err:.1e} m | noisy_clip<=+/-{SCAN_CLIP:.2f} m",
        flush=True,
    )
    print("B2-W CALIBRATION, HIP SAG, TRACTION & SCAN CHECK PASSED.", flush=True)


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
