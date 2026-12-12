# SPDX-License-Identifier: MIT
"""Evaluate a trained SuperMimic B2-W LiDAR-Scan checkpoint (or open-loop baseline) with metrics, curves & MP4."""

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

from tools.motion_metrics import motion_metrics, wheel_alignment  # noqa: E402
from tools.pivot_control import PIVOTS, PivotControl, WheelAlignment, pivot_checks  # noqa: E402
from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description="Evaluate Unitree B2-W SuperMimic policy & record headless MP4")
parser.add_argument("--ckpt", type=str, default=None, help="Path to SuperMimic checkpoint (.pt)")
parser.add_argument("--baseline_openloop", action="store_true", help="Evaluate open-loop rigid-leg wheel baseline")
parser.add_argument("--out_dir", type=str, default=os.path.join(REPO, "eval_b2w_out"))
parser.add_argument("--video", type=int, default=1, help="1=record headless MP4 + keyframes (requires --enable_cameras)")
parser.add_argument("--resolution", type=int, nargs=2, default=(854, 480), metavar=("W", "H"))
parser.add_argument("--fps", type=int, default=25)
parser.add_argument("--friction", type=float, default=1.0)
parser.add_argument("--z_stand", type=float, default=None)
parser.add_argument("--wheel_radius", type=float, default=0.1129, help="B2-W wheel radius for open-loop baseline")
parser.add_argument("--track_width", type=float, default=0.475, help="B2-W wheel track width for open-loop baseline")
parser.add_argument(
    "--terrain",
    type=str,
    default="eval_b2w",
    choices=["flat", "eval_b2w", "playground_diversity"],
)
parser.add_argument("--terrain_scale", type=float, default=1.0)
parser.add_argument("--scan_mode", type=str, default="realistic", choices=["clean", "realistic"])
parser.add_argument("--prefer_primitive", type=int, default=0, choices=[0, 1])
parser.add_argument("--label", type=str, default=None, help="Custom HUD label (e.g. 'B2-W Scan V1')")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--wheel_align", action="store_true", help="Blend mirrored actions on flat straight travel")
parser.add_argument("--pivot_control", action="store_true", help="Use pose feedback and symmetry on in-place pivots")
parser.add_argument("--pivot_checks", action="store_true", help="Run reverse, 90-degree and stop/reverse checks")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

if args.ckpt is None and not args.baseline_openloop:
    parser.error("Provide --ckpt <path> or --baseline_openloop")

if (args.pivot_control or args.pivot_checks) and (args.terrain != "eval_b2w" or args.baseline_openloop):
    parser.error("Pivot options require a policy checkpoint and --terrain eval_b2w")

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import supermimic_b2w.networks as networks  # noqa: E402
from supermimic_b2w import exit_fast  # noqa: E402
from supermimic_b2w.command import CMD_DIM, CommandLib  # noqa: E402
from supermimic_b2w.env import B2WSim, make_sim_cfg, make_world  # noqa: E402
from supermimic_b2w.mdp import MDP, RewardCfg  # noqa: E402
from supermimic_b2w.networks import Policy  # noqa: E402
from supermimic_b2w.spec import (  # noqa: E402
    ACTION_SCALE_HIP,
    ACTION_SCALE_WHEEL,
    CONTROL_DT,
    EFFORT_LIMIT_WHEEL,
    KD_CALF,
    KD_HIP,
    KD_THIGH,
    KD_WHEEL,
    KP_CALF,
    KP_HIP,
    KP_THIGH,
    PIVOT_STEP_FREQ,
    WHEEL_VEL_LIMIT,
    Z_RESET_DEFAULT,
    Z_STAND_DEFAULT,
    build_spec,
)
from supermimic_b2w.terrain import SCAN_Y_OFFSETS, TERRAIN_DIM, build_terrain  # noqa: E402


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


def _band_rms(x: np.ndarray, dt: float = CONTROL_DT) -> dict[str, float]:
    """Split signal RMS into <2 Hz, 2-8 Hz, and 8-25 Hz bands using Parseval's theorem."""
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


class FollowRecorder:
    """Headless Replicator RGB camera that tracks B2-W smoothly."""

    def __init__(self, resolution: tuple[int, int], sim):
        from pxr import Gf, UsdGeom
        import omni.replicator.core as rep
        import omni.usd

        self.Gf = Gf
        self.sim = sim
        stage = omni.usd.get_context().get_stage()
        prim = stage.DefinePrim("/World/eval_cam", "Camera")
        cam = UsdGeom.Camera(prim)
        cam.GetFocalLengthAttr().Set(22.0)
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 250.0))
        self.xform = UsdGeom.Xformable(prim)
        self.xform.ClearXformOpOrder()
        self.op = self.xform.AddTransformOp()
        self.set_pose((2.6, -2.5, 1.35), (0.0, 0.0, 0.55))
        self.rp = rep.create.render_product("/World/eval_cam", (int(resolution[0]), int(resolution[1])))
        self.ann = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.ann.attach([self.rp])

    def set_pose(self, eye, lookat, up=(0.0, 0.0, 1.0)) -> None:
        Gf = self.Gf
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*lookat), Gf.Vec3d(*up))
        self.op.Set(view.GetInverse())

    def grab(self) -> np.ndarray | None:
        self.sim.render()
        a = np.asarray(self.ann.get_data())
        if a.size == 0:
            return None
        if a.dtype != np.uint8:
            a = np.clip(a * (255.0 if float(a.max()) <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        return a[..., :3].copy()

    def close(self) -> None:
        try:
            self.ann.detach()
            self.rp.destroy()
        except Exception:  # noqa: BLE001
            pass


def overlay_hud(frame: np.ndarray, text_lines: list[str]) -> np.ndarray:
    try:
        import cv2

        img = frame.copy()
        cv2.rectangle(img, (8, 8), (840, 20 + 24 * len(text_lines)), (15, 18, 25), -1)
        for i, line in enumerate(text_lines):
            cv2.putText(img, line, (18, 32 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 245, 250), 1, cv2.LINE_AA)
        return img
    except ImportError:
        from PIL import Image, ImageDraw

        im = Image.fromarray(frame)
        draw = ImageDraw.Draw(im)
        draw.rectangle([8, 8, 840, 20 + 20 * len(text_lines)], fill=(15, 18, 25))
        for i, line in enumerate(text_lines):
            draw.text((16, 14 + 20 * i), line, fill=(240, 245, 250))
        return np.asarray(im)


def _save_jpeg(path: str, rgb: np.ndarray) -> None:
    try:
        from PIL import Image

        Image.fromarray(rgb).save(path, quality=88)
    except ImportError:
        import cv2

        cv2.imwrite(path, rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])


def _apply_scan_mode(env: B2WSim, mode: str) -> None:
    if mode == "clean":
        env.set_scan_profile(
            xy_drift=(0.0, 0.0),
            yaw_drift=0.0,
            z_bias=0.0,
            noise_std=0.0,
            dropout_prob=0.0,
            outlier_prob=0.0,
            outlier_amp=0.0,
            blur_alpha=0.0,
            update_period=1,
            delay_steps=0,
            patch_dropout_prob=0.0,
        )
    else:
        # Representative real Unitree B2-W 32-line LiDAR + dual-D435i elevation map profile
        env.set_scan_profile(
            xy_drift=(0.03, -0.02),
            yaw_drift=0.025,
            z_bias=0.020,
            noise_std=0.012,
            dropout_prob=0.10,
            outlier_prob=0.010,
            outlier_amp=0.07,
            blur_alpha=0.15,
            update_period=3,       # 16.7 Hz ZOH map refresh
            delay_steps=2,         # 40 ms perception latency
            patch_dropout_prob=0.25,
        )


def _keyframe_step_for(cname: str, length: int) -> int:
    if cname == "turn_and_threshold":
        return min(340, length - 1)
    if cname in ("flat_cruise", "accel_brake", "brisk_step", "slalom_turn", "sine_speed", "pivot_and_go"):
        return min(150, length - 1)
    return min(260, length - 1)


def main() -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = args.device

    terrain = build_terrain(args.terrain, device=dev, scale=args.terrain_scale)
    if terrain is not None:
        print(f"[eval] {terrain.describe()}", flush=True)

    ck = None
    hip_scale = ACTION_SCALE_HIP
    kp_hip, kd_hip = KP_HIP, KD_HIP
    kp_thigh, kd_thigh = KP_THIGH, KD_THIGH
    kp_calf, kd_calf = KP_CALF, KD_CALF
    use_armature = True
    if args.ckpt is not None:
        ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
        meta = ck.get("args", {})
        z_stand = float(args.z_stand if args.z_stand is not None else ck.get("z_stand", Z_STAND_DEFAULT))
        z_reset = max(float(ck.get("z_reset", meta.get("z_reset", Z_RESET_DEFAULT))), 0.595)
        kp_hip = float(ck.get("kp_hip", meta.get("kp_hip", KP_HIP)))
        kd_hip = float(ck.get("kd_hip", meta.get("kd_hip", KD_HIP)))
        kp_thigh = float(ck.get("kp_thigh", meta.get("kp_thigh", KP_THIGH)))
        kd_thigh = float(ck.get("kd_thigh", meta.get("kd_thigh", KD_THIGH)))
        kp_calf = float(ck.get("kp_calf", meta.get("kp_calf", KP_CALF)))
        kd_calf = float(ck.get("kd_calf", meta.get("kd_calf", KD_CALF)))
        use_armature = bool(ck.get("use_armature", True))
        hip_scale = float(meta.get("hip_action_scale", ACTION_SCALE_HIP))
    else:
        z_stand = float(args.z_stand if args.z_stand is not None else Z_STAND_DEFAULT)
        z_reset = Z_RESET_DEFAULT

    sim_cfg = make_sim_cfg(dev, friction=args.friction)
    sim, scene, robot = make_world(
        sim_cfg,
        num_envs=1,
        env_spacing=3.5,
        friction=args.friction,
        terrain=terrain,
        kp_hip=kp_hip,
        kd_hip=kd_hip,
        kp_thigh=kp_thigh,
        kd_thigh=kd_thigh,
        kp_calf=kp_calf,
        kd_calf=kd_calf,
        use_armature=use_armature,
        prefer_primitive=bool(args.prefer_primitive),
        wheel_contacts=args.terrain == "eval_b2w",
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

    if args.pivot_checks:
        names, clips = zip(*pivot_checks(z_stand, CONTROL_DT))
        cmd = CommandLib._from_np_suite(list(clips), list(names), device=dev, dt=CONTROL_DT)
    elif args.terrain == "eval_b2w":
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
        friction=args.friction,
        scan_dr=False,
        terrain=terrain,
    )
    _apply_scan_mode(env, args.scan_mode)

    pi = None
    K, Hh, scan_dim = 10, 8, 0
    pi_obs_dim = mdp.obs_dim
    if ck is not None:
        meta = ck.get("args", {})
        pi_sd = ck["pi"]
        K = int(meta.get("goal_frames", 10))
        Hh = int(meta.get("hist", 8))
        pi_obs_dim = int(pi_sd["obs_norm.mean"].shape[0])
        scan_dim = int(ck.get("scan_dim", TERRAIN_DIM if int(meta.get("policy_scan", 1)) else 0))
        enc_h, z_d = _infer_mlp_dims(pi_sd, "enc.")
        dec_h, _ = _infer_mlp_dims(pi_sd, "dec.")
        sc_h, sc_z = _infer_mlp_dims(pi_sd, "scan_enc.")
        scan_z_dim = int(ck.get("scan_z_dim", sc_z if sc_z is not None else meta.get("scan_z_dim", 64)))
        scan_hidden = list(ck.get("scan_hidden", sc_h if sc_h else meta.get("scan_hidden", [256, 128])))
        networks.AMP_DTYPE = torch.bfloat16 if meta.get("amp", "none") == "bf16" else None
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
        print(
            f"[eval] loaded ckpt {args.ckpt} (it={ck.get('iteration')}, K={K}, hist={Hh}, "
            f"scan_dim={scan_dim}, scan_mode={args.scan_mode}, hip_scale={hip_scale:.2f}, kp_hip={kp_hip:.1f})",
            flush=True,
        )
    else:
        print("[eval] running B2-W rigid-leg open-loop differential-drive baseline", flush=True)

    wheel_names = [spec.joint_names[i] for i in spec.wheel_idx]
    if args.wheel_align and (pi is None or scan_dim == 0):
        parser.error("--wheel_align requires a scan policy")
    wheel_side = torch.tensor([1.0 if ("FL_" in n or "RL_" in n) else -1.0 for n in wheel_names], device=dev)
    r_mount_b = torch.tensor(spec.back_offset, dtype=torch.float32, device=dev)
    mount_z_off = float(spec.back_offset[2])

    rec = FollowRecorder(tuple(args.resolution), sim) if args.video else None
    frames_dir = os.path.join(args.out_dir, "frames")
    if rec is not None:
        os.makedirs(frames_dir, exist_ok=True)
    video_frames: list[np.ndarray] = []
    stride = max(1, int(round((1.0 / CONTROL_DT) / max(args.fps, 1))))

    summary: dict = {}
    all_traces: dict = {}
    env_id0 = torch.tensor([0], dtype=torch.long, device=dev)
    lane_map = {name: xy for name, xy in (terrain.eval_lanes if terrain is not None else [])}

    triplets = torch.tensor(spec.leg_triplets, device=dev)
    if args.pivot_checks:
        lane_map.update({name: lane_map["pivot_360"] for name in cmd.names})
    if any(name in PIVOTS for name in cmd.names):
        sensor = scene["wheel_contacts"]
        wheel_ids = [sensor.body_names.index(f"{leg}_foot") for leg in ("FL", "FR", "RL", "RR")]
    follow_alpha = 1.0 - math.exp(-CONTROL_DT / 0.18)
    for c_idx, cname in enumerate(cmd.names):
        cam_x, cam_y = lane_map.get(cname, (0.0, 0.0))
        cam_z = z_stand
        start_f = int(cmd.clip_start[c_idx])
        length = int(cmd.clip_len[c_idx]) - 1
        reset_xy = torch.tensor([lane_map[cname]], dtype=torch.float32, device=dev) if cname in lane_map else None
        env.reset(env_id0, frames=torch.tensor([start_f], dtype=torch.long, device=dev), reset_xy=reset_xy)
        obs_hist = None
        pivot = None
        alignment = None
        if args.pivot_control and cname in PIVOTS:
            pivot = PivotControl([spec.joint_names[i] for i in spec.leg_idx], wheel_names,
                                 len(SCAN_Y_OFFSETS), CONTROL_DT, PIVOT_STEP_FREQ)
        elif args.wheel_align:
            alignment = WheelAlignment([spec.joint_names[i] for i in spec.leg_idx], wheel_names, len(SCAN_Y_OFFSETS))
        poses, wheelbases, wheel_xyz, clearances, margins, contacts = [], [], [], [], [], []
        body_x = []
        kf_step = _keyframe_step_for(cname, length)

        vx_list, vx_cmd_list, wz_list, wz_cmd_list = [], [], [], []
        z_base_list, z_mount_list, z_mount_ref_list, h_g_list, h_sm_list = [], [], [], [], []
        ab_list, ab_err_list, jerk_list, tilt_list = [], [], [], []
        leg_dev_list, leg_sym_list, hip_dev_list, hip_max_list, wlift_list, wlift_max_list, da2_list = [], [], [], [], [], [], []
        piv_lift_list = []
        min_wb_m = 10.0
        max_wb_m = 0.0
        final_x_m = 0.0
        wheel_sat_steps = 0
        failed = False

        if rec is not None:
            rec.set_pose((cam_x + 2.4, cam_y - 2.5, cam_z + 0.85), (cam_x, cam_y, cam_z + 0.08))
            for _ in range(3):
                rec.grab()

        for step_i in range(length):
            S = env.state()
            f = env.f
            cur_cmd = cmd.cmd_at(f)
            if pi is not None:
                goal = cmd.goal(f, K)
                if pivot is not None:
                    yaw = math.atan2(float(S[1][0, 1, 0]), float(S[1][0, 0, 0]))
                    corrected, phase = pivot.update(yaw, float(cur_cmd[0, 2]), goal.cpu().numpy().reshape(K, 4),
                                                    S[0][0, :2].tolist())
                    goal = torch.as_tensor(corrected, device=dev).reshape(1, -1)
                    gait = goal.new_tensor([phase])
                else:
                    gait = env.gait_phase()
                o = mdp.obs(S, env.a_prev, gait_phase=gait)
                if o.shape[-1] > pi_obs_dim:
                    o = o[..., :pi_obs_dim]
                if obs_hist is None:
                    obs_hist = o.unsqueeze(1).repeat(1, Hh, 1)
                else:
                    obs_hist = torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), dim=1)
                scan = None
                if scan_dim > 0:
                    scan = env.get_policy_scan(S=S, advance=True) if terrain is not None else torch.zeros(1, scan_dim, device=dev)
                with torch.no_grad():
                    if pivot is None:
                        a = pi(obs_hist, goal, scan=scan)
                        if alignment is not None:
                            weight = alignment.weight(scan.cpu().numpy(), goal.cpu().numpy())
                            if weight > 0:
                                h, g, z = alignment.inputs(obs_hist, goal, scan)
                                a = a + weight * (alignment.action(pi(h, g, scan=z)) - a)
                    else:
                        h_pi, g_pi, scan_pi = pivot.inputs(obs_hist, goal, scan)
                        a = pivot.action(pi(h_pi, g_pi, scan=scan_pi))
            else:
                a = torch.zeros(1, spec.na, device=dev)
                vx_c = float(cur_cmd[0, 0])
                wz_c = float(cur_cmd[0, 2])
                w_tgt = (vx_c - wheel_side * (0.5 * args.track_width * wz_c)) / args.wheel_radius
                a[0, spec.nl :] = w_tgt / ACTION_SCALE_WHEEL

            out = env.step(a)
            S1 = mdp.unflatten_state(out["s1"])
            p1, R1, v1, w1, q1, qd1 = S1
            f_next = torch.minimum(f + 1, cmd.clip_end[cmd.clip_id[f]])
            next_cmd = cmd.cmd_at(f_next)
            fx, fy = R1[0, 0, 0], R1[0, 1, 0]
            fn = math.sqrt(float(fx * fx + fy * fy) + 1e-8)
            v_fwd = float((v1[0, 0] * fx + v1[0, 1] * fy) / fn)
            w_b = R1[0].T @ w1[0]
            wz_val = float(w_b[2])
            tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(R1[0, 2, 2])))))
            h_g = float(terrain.height(p1[:, :2])[0]) if terrain is not None else 0.0
            h_sm = float(terrain.smooth_height(p1[:, :2])[0]) if terrain is not None else 0.0

            # World-frame arm-mount height z_mount(t) vs low-pass smooth reference
            p_mount_w = p1[0] + R1[0] @ r_mount_b
            z_mount = float(p_mount_w[2])
            z_mount_ref = h_sm + float(next_cmd[0, 3]) + mount_z_off

            a_back = out["a_back"][0].cpu().numpy()
            acc_ref = cmd.acc_ref_at(f_next)[0].cpu().numpy()
            a_err = a_back - acc_ref
            jerk_v = float(out["terms"]["jerk_norm"][0])
            leg_dev_deg = math.degrees(float(out["terms"]["leg_dev_rms"][0]))
            leg_sym_deg = math.degrees(float(out["terms"]["leg_sym_rms"][0])) if "leg_sym_rms" in out["terms"] else 0.0
            hip_dev_deg = math.degrees(float(out["terms"]["hip_dev_rms"][0]))
            hip_max_deg = math.degrees(float(out["terms"]["hip_dev_max"][0]))
            wlift_cm = 100.0 * float(out["terms"]["wheel_lift_m"][0])
            wlift_max_cm = 100.0 * float(out["terms"].get("wheel_lift_max_m", out["terms"]["wheel_lift_m"])[0])
            da2_v = float(out["terms"]["da2_norm"][0]) if "da2_norm" in out["terms"] else 0.0
            if step_i == 0:
                poses.append((float(S[0][0, 0]), float(S[0][0, 1]), math.atan2(float(S[1][0, 1, 0]), float(S[1][0, 0, 0]))))
            poses.append((float(p1[0, 0]), float(p1[0, 1]), math.atan2(float(fy), float(fx))))
            x = mdp.wheel_body_positions(q1)[0, :, 0].cpu().numpy()
            body_x.append(x)
            wheelbases.append(x[:2] - x[2:])
            min_wb_m = min(min_wb_m, *wheelbases[-1])
            max_wb_m = max(max_wb_m, *wheelbases[-1])
            margin = torch.minimum(q1[0] - mdp.q_lo_t, mdp.q_hi_t - q1[0])
            margins.append(margin[triplets].reshape(2, 2, 3).amin(dim=(0, 2)).cpu().numpy())
            xyz, radius = mdp.wheel_geometry(p1, R1, q1)
            wheel_xyz.append(xyz[0].cpu().numpy())
            if cname in PIVOTS:
                ground = terrain.height(xyz[..., :2])
                clearances.append(((xyz[..., 2] - radius - ground).clamp_min(0)[0] * 100).cpu().numpy())
                forces = sensor.data.net_forces_w[0, wheel_ids]
                contacts.append((forces.norm(dim=-1) > 1.0).cpu().numpy())
            final_x_m = float(p1[0, 0])
            if abs(float(next_cmd[0, 0])) <= 0.15 and abs(float(next_cmd[0, 2])) >= 0.25:
                piv_lift_list.append(wlift_max_cm)
            v_w_tgt = torch.clamp(ACTION_SCALE_WHEEL * a[0, spec.nl :], -WHEEL_VEL_LIMIT, WHEEL_VEL_LIMIT)
            tau_w_util = float((KD_WHEEL * (v_w_tgt - qd1[0, spec.nl :])).abs().max() / EFFORT_LIMIT_WHEEL)
            if tau_w_util >= 0.98:
                wheel_sat_steps += 1

            vx_list.append(v_fwd)
            vx_cmd_list.append(float(next_cmd[0, 0]))
            wz_list.append(wz_val)
            wz_cmd_list.append(float(next_cmd[0, 2]))
            z_base_list.append(float(p1[0, 2]))
            z_mount_list.append(z_mount)
            z_mount_ref_list.append(z_mount_ref)
            h_g_list.append(h_g)
            h_sm_list.append(h_sm)
            ab_list.append(a_back)
            ab_err_list.append(a_err)
            jerk_list.append(jerk_v)
            tilt_list.append(tilt_deg)
            leg_dev_list.append(leg_dev_deg)
            leg_sym_list.append(leg_sym_deg)
            hip_dev_list.append(hip_dev_deg)
            hip_max_list.append(hip_max_deg)
            wlift_list.append(wlift_cm)
            wlift_max_list.append(wlift_max_cm)
            da2_list.append(da2_v)
            if bool(out["term"][0]):
                failed = True

            # Follow at control rate, keeping the camera level over short obstacles.
            if rec is not None and cname not in PIVOTS:
                cam_x += follow_alpha * (final_x_m - cam_x)
                cam_y += follow_alpha * (float(p1[0, 1]) - cam_y)
                if args.terrain == "playground_diversity":
                    cam_z += follow_alpha * (h_sm + z_stand - cam_z)

            want_video = rec is not None and (step_i % stride == 0)
            want_kf = rec is not None and (step_i == kf_step)
            if want_video or want_kf:
                rec.set_pose((cam_x + 2.4, cam_y - 2.5, cam_z + 0.85), (cam_x, cam_y, cam_z + 0.08))
                fr = rec.grab()
                if fr is not None:
                    default_tag = (
                        f"SuperMimic B2-W ({'Scan-' + args.scan_mode if scan_dim > 0 else 'Blind'})"
                        if pi is not None
                        else "B2-W OpenLoop Baseline"
                    )
                    tag = args.label if args.label else default_tag
                    hud_lines = [
                        f"{tag} | {cname} ({step_i * CONTROL_DT:.1f}s)",
                        f"vx: {v_fwd:+.2f} / {float(cur_cmd[0, 0]):+.2f} m/s | wz: {wz_val:+.2f} / {float(cur_cmd[0, 2]):+.2f} | hip_rms: {hip_dev_deg:.1f} deg",
                        f"a_mount: [{a_back[0]:+.2f}, {a_back[1]:+.2f}, {a_back[2]:+.2f}] m/s^2 | tilt: {tilt_deg:.1f} deg | z_mnt: {z_mount:.3f}m (h_g {h_g*100:+.1f}cm)",
                    ]
                    fr = overlay_hud(fr, hud_lines)
                    if want_video:
                        video_frames.append(fr)
                    if want_kf:
                        _save_jpeg(os.path.join(frames_dir, f"{cname}.jpg"), fr)

        ab_arr = np.asarray(ab_list, dtype=np.float64)
        ab_err_arr = np.asarray(ab_err_list, dtype=np.float64)
        vx_arr, vxc_arr = np.asarray(vx_list, dtype=np.float64), np.asarray(vx_cmd_list, dtype=np.float64)
        wz_arr, wzc_arr = np.asarray(wz_list, dtype=np.float64), np.asarray(wz_cmd_list, dtype=np.float64)
        z_base_arr = np.asarray(z_base_list, dtype=np.float64)
        z_mnt_arr = np.asarray(z_mount_list, dtype=np.float64)
        z_mnt_ref_arr = np.asarray(z_mount_ref_list, dtype=np.float64)
        hg_arr = np.asarray(h_g_list, dtype=np.float64)
        hsm_arr = np.asarray(h_sm_list, dtype=np.float64)
        tilt_arr = np.asarray(tilt_list, dtype=np.float64)
        jerk_arr = np.asarray(jerk_list, dtype=np.float64)
        leg_dev_arr = np.asarray(leg_dev_list, dtype=np.float64)
        hip_dev_arr = np.asarray(hip_dev_list, dtype=np.float64)
        hip_max_arr = np.asarray(hip_max_list, dtype=np.float64)
        wlift_arr = np.asarray(wlift_list, dtype=np.float64)
        psd = _band_rms(ab_arr[:, 2], CONTROL_DT)

        # Steady-cruise velocity fluctuation & worst dip metrics
        cruise_mask = np.abs(vxc_arr) > 0.30
        if np.any(cruise_mask):
            dvx_c = vx_arr[cruise_mask] - vxc_arr[cruise_mask]
            vx_std = float(np.std(dvx_c))
            # Speed drop in commanded travel direction
            signed_drop = np.sign(vxc_arr[cruise_mask]) * (vxc_arr[cruise_mask] - vx_arr[cruise_mask])
            vx_drop_max = float(np.max(np.maximum(signed_drop, 0.0)))
        else:
            vx_std = float(np.std(vx_arr - vxc_arr))
            vx_drop_max = 0.0

        a_rms = float(np.sqrt(np.mean(np.sum(ab_arr**2, axis=-1))))
        az_rms = float(np.sqrt(np.mean(ab_arr[:, 2] ** 2)))
        steady_az_rms = float(np.sqrt(np.mean(ab_arr[25:, 2] ** 2))) if len(ab_arr) > 25 else az_rms
        a_err_rms = float(np.sqrt(np.mean(np.sum(ab_err_arr**2, axis=-1))))
        a_p95 = float(np.percentile(np.linalg.norm(ab_arr, axis=-1), 95))
        h_rmse = float(np.sqrt(np.mean((z_base_arr - (hsm_arr + z_stand)) ** 2)))
        z_mnt_rmse = float(np.sqrt(np.mean((z_mnt_arr - z_mnt_ref_arr) ** 2)))

        leg_sym_rms_deg = float(np.sqrt(np.mean(np.square(leg_sym_list)))) if leg_sym_list else 0.0
        pivot_yaw_deg = float(np.degrees(np.sum(wz_arr) * CONTROL_DT))
        pivot_lift_max_cm = float(np.max(piv_lift_list)) if piv_lift_list else 0.0
        pivot_lift_p90_cm = float(np.percentile(piv_lift_list, 90)) if piv_lift_list else 0.0
        high_thresh_lift_max_cm = float(np.max(wlift_max_list)) if wlift_max_list else 0.0

        metrics = {
            "wheel_alignment": wheel_alignment(body_x),
            "motion": motion_metrics(cname, CONTROL_DT, poses, wzc_arr, ab_arr[:, 2],
                                     wheelbases, wheel_xyz, clearances, margins, contacts),
            "vx_rmse": float(np.sqrt(np.mean((vx_arr - vxc_arr) ** 2))),
            "vx_std": vx_std,
            "vx_drop_max": vx_drop_max,
            "wz_rmse": float(np.sqrt(np.mean((wz_arr - wzc_arr) ** 2))),
            "height_rmse": h_rmse,
            "z_mount_smooth_rmse": z_mnt_rmse,
            "tilt_rms_deg": float(np.sqrt(np.mean(tilt_arr**2))),
            "a_mount_rms": a_rms,
            "a_mount_z_rms": az_rms,
            "steady_a_mount_z_rms": steady_az_rms,
            "a_mount_err_rms": a_err_rms,
            "a_mount_p95": a_p95,
            "a_back_rms": a_rms,
            "a_back_z_rms": az_rms,
            "a_back_err_rms": a_err_rms,
            "a_back_p95": a_p95,
            "az_psd": psd,
            "jerk_rms": float(np.sqrt(np.mean(jerk_arr**2))),
            "leg_dev_rms_deg": float(np.sqrt(np.mean(leg_dev_arr**2))),
            "leg_sym_rms_deg": leg_sym_rms_deg,
            "asym_leg_diff_deg": leg_sym_rms_deg,
            "hip_dev_rms_deg": float(np.sqrt(np.mean(hip_dev_arr**2))),
            "hip_dev_max_deg": float(np.max(hip_max_arr)),
            "min_wheelbase_m": float(min_wb_m),
            "max_wheelbase_m": float(max_wb_m),
            "wheel_sat_frac": float(wheel_sat_steps / max(length, 1)),
            "wheel_lift_cm": float(np.mean(wlift_arr)),
            "pivot_yaw_deg": pivot_yaw_deg,
            "pivot_lift_max_cm": pivot_lift_max_cm,
            "pivot_lift_p90_cm": pivot_lift_p90_cm,
            "high_thresh_lift_max_cm": high_thresh_lift_max_cm,
            "final_x_m": float(final_x_m),
            "da2_rms": float(np.sqrt(np.mean(np.square(da2_list)))) if da2_list else 0.0,
            "survived": not failed,
        }
        summary[cname] = metrics
        all_traces[cname] = {
            "t": np.arange(length) * CONTROL_DT,
            "vx": vx_arr,
            "vx_cmd": vxc_arr,
            "wz": wz_arr,
            "wz_cmd": wzc_arr,
            "z_mount": z_mnt_arr,
            "z_mount_ref": z_mnt_ref_arr,
            "z_ground_ref": hg_arr + z_stand + mount_z_off,
            "h_g": hg_arr,
            "h_sm": hsm_arr,
            "a_back": ab_arr,
            "tilt": tilt_arr,
            "hip_dev": hip_dev_arr,
            "psd": psd,
        }
        print(
            f"[eval] {cname:20s} | vx={metrics['vx_rmse']:.3f} (std {vx_std:.3f}, drop {vx_drop_max:.2f}) wz={metrics['wz_rmse']:.3f} | "
            f"z_mnt_rmse={z_mnt_rmse*100:.2f}cm | az={az_rms:.3f} p95={a_p95:.2f} | "
            f"PSD={psd['lt2Hz']:.3f}/{psd['2_8Hz']:.3f}/{psd['8_25Hz']:.3f} | "
            f"tilt={metrics['tilt_rms_deg']:.2f}deg | hip={metrics['hip_dev_rms_deg']:.2f}(max {metrics['hip_dev_max_deg']:.1f}) | "
            f"surv={metrics['survived']}",
            flush=True,
        )

    if rec is not None:
        rec.close()
        if video_frames:
            vpath = os.path.join(args.out_dir, "eval_video.mp4")
            imageio.mimsave(vpath, video_frames, fps=args.fps, macro_block_size=None)
            print(f"[eval] saved video ({len(video_frames)} frames): {vpath} + keyframes in {frames_dir}", flush=True)

    # Overall mean summary
    scalar_keys = [
        k for k, v in next(iter(summary.values())).items() if k != "survived" and isinstance(v, (int, float))
    ]
    overall = {k: float(np.mean([summary[c][k] for c in summary])) for k in scalar_keys}
    overall["hip_dev_max_deg"] = float(np.max([summary[c]["hip_dev_max_deg"] for c in summary]))
    overall["min_wheelbase_m"] = float(np.min([summary[c]["min_wheelbase_m"] for c in summary]))
    overall["max_wheelbase_m"] = float(np.max([summary[c]["max_wheelbase_m"] for c in summary]))
    overall["vx_drop_max"] = float(np.max([summary[c]["vx_drop_max"] for c in summary]))
    overall["az_psd"] = {
        bk: float(np.mean([summary[c]["az_psd"][bk] for c in summary]))
        for bk in ("lt2Hz", "2_8Hz", "8_25Hz", "total_rms")
    }
    overall["survival_rate"] = float(np.mean([1.0 if summary[c]["survived"] else 0.0 for c in summary]))
    summary["_overall"] = overall
    summary["_meta"] = {
        "ckpt": args.ckpt,
        "terrain": args.terrain,
        "terrain_scale": args.terrain_scale,
        "scan_mode": args.scan_mode,
        "wheel_align": args.wheel_align,
        "pivot_control": args.pivot_control,
        "pivot_checks": args.pivot_checks,
        "scan_dim": scan_dim,
        "label": args.label,
    }
    mpath = os.path.join(args.out_dir, "eval_metrics.json")
    with open(mpath, "w", encoding="utf-8") as fm:
        json.dump(summary, fm, indent=2)
    print(f"[eval] OVERALL: {json.dumps(overall, indent=2)}", flush=True)

    # 4-column evaluation curves plot:
    #   Col 0: Arm-mount z_mount(t) (smooth red) vs low-pass target (blue) vs rigid ground-contour (black dashed)
    #   Col 1: vx tracking & fluctuation (+ wz overlay)
    #   Col 2: a_mount_z(t) + 3-band PSD breakdown
    #   Col 3: Body tilt & hip abduction angle
    n_c = len(cmd.names)
    fig, axes = plt.subplots(n_c, 4, figsize=(19, 2.75 * n_c), sharex=True, squeeze=False)
    for i, cname in enumerate(cmd.names):
        tr = all_traces[cname]
        m = summary[cname]
        t = tr["t"]

        # Col 0: Arm-mount height trajectory
        ax0 = axes[i, 0]
        ax0.plot(t, tr["z_ground_ref"] * 100.0, color="#1f2937", ls="--", lw=1.0, alpha=0.75, label="rigid ground + z0 [cm]")
        ax0.plot(t, tr["z_mount_ref"] * 100.0, color="#0284c7", ls=":", lw=1.3, alpha=0.9, label="smooth target [cm]")
        ax0.plot(t, tr["z_mount"] * 100.0, color="#dc2626", lw=1.7, label="z_mount(t) [cm]")
        ax0.set_ylabel(f"{cname}\nHeight [cm]", fontsize=8.5)
        ax0.text(
            0.02, 0.06, f"smooth_rmse={m['z_mount_smooth_rmse']*100:.2f} cm",
            transform=ax0.transAxes, fontsize=7.5, bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8),
        )
        if i == 0:
            ax0.set_title("Arm-Mount Height z_mount(t) vs Smooth Target", fontsize=9.5, fontweight="bold")
            ax0.legend(fontsize=7, loc="upper right")
        ax0.grid(True, alpha=0.3)

        # Col 1: Velocity & Yaw Tracking
        ax1 = axes[i, 1]
        ax1.plot(t, tr["vx_cmd"], "k--", lw=1.1, label="vx_cmd")
        ax1.plot(t, tr["vx"], "#2563eb", lw=1.4, label="vx")
        ax1.plot(t, tr["wz_cmd"], "#f97316", ls="--", lw=0.9, alpha=0.7, label="wz_cmd")
        ax1.plot(t, tr["wz"], "#ea580c", lw=1.0, alpha=0.8, label="wz")
        ax1.text(
            0.02, 0.06, f"vx_rmse={m['vx_rmse']:.3f} std={m['vx_std']:.3f} drop={m['vx_drop_max']:.2f}",
            transform=ax1.transAxes, fontsize=7.5, bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8),
        )
        if i == 0:
            ax1.set_title("Velocity & Yaw Tracking [m/s, rad/s]", fontsize=9.5, fontweight="bold")
            ax1.legend(fontsize=7, ncol=2, loc="upper right")
        ax1.grid(True, alpha=0.3)

        # Col 2: Arm-Mount Vertical Acceleration + 3-Band PSD
        ax2 = axes[i, 2]
        ax2.plot(t, tr["a_back"][:, 0], color="#64748b", lw=0.8, alpha=0.65, label="ax")
        ax2.plot(t, tr["a_back"][:, 1], color="#0891b2", lw=0.8, alpha=0.65, label="ay")
        ax2.plot(t, tr["a_back"][:, 2], color="#16a34a", lw=1.35, label="a_mount_z")
        psd = tr["psd"]
        ax2.text(
            0.02, 0.06,
            f"az={m['a_mount_z_rms']:.3f} | PSD(<2/2-8/8-25)={psd['lt2Hz']:.2f}/{psd['2_8Hz']:.2f}/{psd['8_25Hz']:.2f}",
            transform=ax2.transAxes, fontsize=7.3, bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.82),
        )
        if i == 0:
            ax2.set_title("Arm-Mount Accel [m/s^2] & 3-Band PSD", fontsize=9.5, fontweight="bold")
            ax2.legend(fontsize=7, ncol=3, loc="upper right")
        ax2.grid(True, alpha=0.3)

        # Col 3: Body Tilt & Hip Abduction Angle
        ax3 = axes[i, 3]
        ax3.plot(t, tr["tilt"], color="#7c3aed", lw=1.3, label="tilt [deg]")
        ax3.plot(t, tr["hip_dev"], color="#d97706", lw=1.2, alpha=0.9, label="hip_rms [deg]")
        ax3.text(
            0.02, 0.06, f"tilt={m['tilt_rms_deg']:.2f}deg | hip={m['hip_dev_rms_deg']:.2f}(max {m['hip_dev_max_deg']:.1f})deg",
            transform=ax3.transAxes, fontsize=7.5, bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8),
        )
        if i == 0:
            ax3.set_title("Body Tilt & Hip Angle [deg]", fontsize=9.5, fontweight="bold")
            ax3.legend(fontsize=7, loc="upper right")
        ax3.grid(True, alpha=0.3)

    for j in range(4):
        axes[-1, j].set_xlabel("Time [s]")
    tag_title = args.label or f"SuperMimic B2-W ({args.terrain}, scan={args.scan_mode})"
    fig.suptitle(
        f"{tag_title} | surv={overall['survival_rate']*100:.0f}% | az={overall['a_mount_z_rms']:.3f} m/s^2 "
        f"(PSD {overall['az_psd']['lt2Hz']:.2f}/{overall['az_psd']['2_8Hz']:.2f}/{overall['az_psd']['8_25Hz']:.2f}) | "
        f"z_mnt={overall['z_mount_smooth_rmse']*100:.2f}cm | vx={overall['vx_rmse']:.3f} | tilt={overall['tilt_rms_deg']:.2f}deg",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    ppath = os.path.join(args.out_dir, "eval_curves.png")
    fig.savefig(ppath, dpi=140)
    plt.close(fig)
    print(f"[eval] saved curves plot: {ppath}", flush=True)

    # Dedicated 3-band PSD summary bar chart
    labels = list(cmd.names) + ["OVERALL"]
    x = np.arange(len(labels))
    w = 0.25
    b_lo = [summary[c]["az_psd"]["lt2Hz"] for c in cmd.names] + [overall["az_psd"]["lt2Hz"]]
    b_mid = [summary[c]["az_psd"]["2_8Hz"] for c in cmd.names] + [overall["az_psd"]["2_8Hz"]]
    b_hi = [summary[c]["az_psd"]["8_25Hz"] for c in cmd.names] + [overall["az_psd"]["8_25Hz"]]
    fig2, ax = plt.subplots(figsize=(max(10.0, 1.4 * len(labels)), 4.2))
    ax.bar(x - w, b_lo, width=w, color="#2563eb", label="<2 Hz (terrain contour)")
    ax.bar(x, b_mid, width=w, color="#16a34a", label="2-8 Hz (suspension band)")
    ax.bar(x + w, b_hi, width=w, color="#dc2626", label="8-25 Hz (contact chatter)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("a_mount_z Band RMS [m/s^2]")
    ax.set_title(f"{tag_title} — Arm-Mount Vertical Accel 3-Band PSD", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)
    fig2.tight_layout()
    psd_path = os.path.join(args.out_dir, "eval_psd.png")
    fig2.savefig(psd_path, dpi=140)
    plt.close(fig2)
    print(f"[eval] saved 3-band PSD plot: {psd_path}", flush=True)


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
