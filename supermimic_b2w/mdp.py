# SPDX-License-Identifier: MIT
"""Analytic differentiable MDP for Unitree B2-W smooth arm-mount acceleration & LiDAR active suspension.

Key B2-W physical features:
  - 82.4 kg heavy wheeled-legged reward scaling (`w_joint_torque=-2e-6`, `w_wheel_power=-1e-4`,
    `term_height=0.30 m`, stronger velocity tracking & pitch/vertical arm-mount suppression)
  - Analytic rigid-body acceleration + jerk evaluated at future Kinova Gen3 mount `(0.1635, 0, 0.1198)`
  - 10-dim Sim2Real context `xi`:
      [friction(1), restitution(1), com_offset(3), mass_delta(1), delay_frac(1),
       kp_scale(1), kd_scale(1), joint_fric_scale(1)]
  - Differentiable 4-wheel forward kinematics using official B2-W URDF link lengths
  - Asymmetric scan support (`policy_scan_noise`) so WorldModel/Critic see clean privileged `relief`
    while Policy trains against realistic degraded 3D LiDAR + dual-D435i elevation scans
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .rotations import mat_to_6d, mat_to_quat, quat_to_mat, yaw_mat
from .spec import (
    ACTION_SCALE_WHEEL,
    CALF_LENGTH,
    CONTROL_DT,
    EFFORT_LIMIT_WHEEL,
    HIP_OFFSETS_B,
    KD_WHEEL,
    PIVOT_STEP_HEIGHT,
    THIGH_LENGTH,
    THIGH_Y_OFFSET,
    WHEEL_HALF_WIDTH,
    WHEEL_RADIUS,
    WHEEL_VEL_LIMIT,
    WHEEL_Y_EXTRA,
    RobotSpec,
    compute_pivot_gate,
)
from .terrain import SCAN_CLIP, ScanNoiseCfg

# 10-dim B2-W simulation context layout:
#   0:   friction         in [0.35, 1.15]
#   1:   restitution      in [0.00, 0.15]
#   2:5: com_offset (3)   in [+/-0.06, +/-0.05, +/-0.04] m
#   5:   mass_delta       in [-8.0, +12.0] kg
#   6:   delay_frac       in [0.0, 1.0] (substeps / DECIMATION)
#   7:   kp_scale         in [0.85, 1.15]
#   8:   kd_scale         in [0.80, 1.20]
#   9:   joint_fric_scale in [0.50, 2.00]
XI_DIM = 10
XI_IDX_FRICTION = 0
XI_IDX_RESTITUTION = 1
XI_IDX_COM = slice(2, 5)
XI_IDX_MASS = 5
XI_IDX_DELAY = 6
XI_IDX_KP = 7
XI_IDX_KD = 8
XI_IDX_JFRIC = 9

# Max positive reward rate (nominal default; dynamically updated from RewardCfg)
MAX_STEP_REWARD = 9.6 * CONTROL_DT


@dataclass
class RewardCfg:
    # --- Velocity & posture tracking (rock-steady velocity over gravel & 5-10 cm thresholds) ---
    w_track_lin: float = 2.8
    sigma_lin: float = 0.20
    w_track_lin_sq: float = -1.50
    lin_err_clip: float = 2.0

    w_track_ang: float = 2.0
    sigma_ang: float = 0.25
    w_track_ang_sq: float = -1.20
    ang_err_clip: float = 3.0

    w_height: float = 1.2
    sigma_height: float = 0.0025      # (0.05 m)^2 tight smooth height tracking
    w_height_sq: float = -14.0
    height_err_clip: float = 0.25

    w_orient: float = 1.2
    sigma_orient: float = 0.015       # tight roll/pitch stabilization for top-mounted arm
    w_orient_sq: float = -2.8

    # --- Primary objective: Arm-mount (0.1635, 0, 0.1198) minimum acceleration & jerk ---
    w_smooth_acc_exp: float = 2.2
    sigma_smooth_acc: float = 1.0
    w_back_acc_z: float = -1.40       # vertical arm-mount accel a_z^2
    w_back_acc_xy: float = -0.22      # uncommanded horizontal surge/sway (a_xy - a_ref_xy)^2
    w_back_ang_acc_xy: float = -0.03  # roll/pitch angular accel alpha_xy^2 suppression
    w_back_jerk: float = -3.0e-4      # jerk ||da/dt||^2 (2x weight on vertical z-jerk)
    acc_clip: float = 10.0
    ang_acc_clip: float = 20.0
    jerk_clip: float = 40.0

    # --- Motion, anti-splay posture & B2-W 82 kg actuator regularization ---
    w_lin_vel_z: float = -0.60
    w_ang_vel_xy: float = -0.05
    w_leg_pos: float = -0.30          # agile thigh/calf posture return (relaxed up to 80% on bumps/split/high/pivot)
    w_leg_sym: float = -0.50          # L/R leg symmetry (relaxed to 0.0 on split-level, high thresholds & pivot)
    w_hip_pos: float = -8.00          # strong anti-splay hip abduction constraint (relaxed 55% during pivot)
    w_hip_vel: float = -0.08          # damp lateral hip chatter
    w_leg_vel: float = -0.005
    w_wheel_vel: float = -1.5e-5
    w_action_rate: float = -0.045     # agile 1st-order smoothness (preserves fluid active suspension)
    w_action_acc: float = -0.018      # agile 2nd-order action acceleration ||a_t - 2a_{t-1} + a_{t-2}||^2
    w_joint_torque: float = -2.0e-6   # scaled for 82 kg B2-W torques (~6x Go2-W -> ~36x tau^2)
    w_wheel_power: float = -1.0e-4    # positive wheel mechanical power regularization

    # --- Wheelbase protection, Route-2 diagonal pivot stepping & high-threshold step-over ---
    w_wheel_align: float = 0.0        # squared fore-aft offset between left/right wheel centers [m²]
    w_wheelbase: float = -120.0       # wheelbase guard with unrelaxed deep-compression costs
    wb_min: float = 0.54              # minimum longitudinal wheelbase [m] (nominal = 0.657 m)
    wb_max: float = 0.72              # tightened max wheelbase [m] (prevents backward leg pushing during turns)
    w_pivot_step: float = 4.5         # normalized exp tracking reward for body+world diagonal lift during pivot
    w_pivot_pair: float = 0.0        # worst normalized clearance error on each diagonal
    w_pivot_step_sq: float = -4.5     # normalized quadratic clearance tracking penalty during pivot
    pivot_step_height: float = PIVOT_STEP_HEIGHT  # 0.055 m real lift height during 360-deg pivot
    w_step_over: float = 2.5          # feedforward lift guidance approaching >8.5 cm high thresholds

    # --- Joint limits, standstill & terrain-gated rolling discipline ---
    w_dof_limits: float = -1.50       # soft joint position limit penalty (0.9x URDF limits)
    soft_limit_factor: float = 0.90
    w_standstill: float = -1.50       # zero-command braking (suppress creep & wheel spin)
    w_wheel_lift: float = -0.25       # terrain-gated unnecessary wheel lift penalty (flat segments only)
    w_rolling_leg_motion: float = -0.005  # terrain-gated flat-ground leg jitter penalty

    # --- Termination (B2-W nominal standing height = 0.60 m) ---
    w_termination: float = -15.0
    term_height: float = 0.30
    term_tilt_cos: float = 0.707      # cos(45 deg)
    term_speed: float = 12.0


def invariant_features(S, h_ground: torch.Tensor | None = None) -> torch.Tensor:
    """Yaw- and xy-position-invariant state features for WorldModel and Critic."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    z_feat = (p[..., 2] - h_ground).unsqueeze(-1) if h_ground is not None else p[..., 2:3]
    return torch.cat(
        (
            z_feat,
            mat_to_6d(H.transpose(-1, -2) @ R),
            (Rt @ v.unsqueeze(-1)).squeeze(-1),
            (Rt @ w.unsqueeze(-1)).squeeze(-1),
            q,
            qd,
        ),
        dim=-1,
    )


def compute_back_acceleration(
    S0,
    S1,
    r_back_b: torch.Tensor,
    dt: float = CONTROL_DT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytic differentiable rigid-body acceleration at the arm-mount / back reference point.

    Returns:
        a_back_h: (..., 3) point linear acceleration in heading (yaw-aligned) frame [m/s^2]
                  (x = forward, y = left, z = world up)
        alpha_b:  (..., 3) base angular acceleration in body frame [rad/s^2]
        a_base_w: (..., 3) base origin linear acceleration in world frame [m/s^2]
    """
    _, _, v0, w0, _, _ = S0
    _, R1, v1, w1, _, _ = S1
    a_base_w = (v1 - v0) / dt
    alpha_w = (w1 - w0) / dt
    w_mid = 0.5 * (w0 + w1)

    r_w = (R1 @ r_back_b.view(*([1] * (R1.dim() - 2)), 3, 1)).squeeze(-1)
    a_tangential = torch.linalg.cross(alpha_w, r_w, dim=-1)
    a_centripetal = torch.linalg.cross(w_mid, torch.linalg.cross(w_mid, r_w, dim=-1), dim=-1)
    a_back_w = a_base_w + a_tangential + a_centripetal

    H1 = yaw_mat(R1)
    a_back_h = (H1.transpose(-1, -2) @ a_back_w.unsqueeze(-1)).squeeze(-1)
    alpha_b = (R1.transpose(-1, -2) @ alpha_w.unsqueeze(-1)).squeeze(-1)
    return a_back_h, alpha_b, a_base_w


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    """Normalize simulation context `xi` cleanly for 4-, 8-, or 10-dim layouts.

    Layouts:
      - 4-dim:  [friction, com(3)]
      - 8-dim:  [friction, com(3), mass_delta, delay_frac, kp_scale, kd_scale]
      - 10-dim: [friction, restitution, com(3), mass_delta, delay_frac, kp_scale, kd_scale, joint_fric_scale]
    """
    d = int(xi.shape[-1])
    if d <= 4:
        return torch.cat(((xi[..., :1] - 0.75) / 0.40, xi[..., 1:d] / 0.05), dim=-1)
    if d <= 8:
        parts = [
            (xi[..., 0:1] - 0.75) / 0.40,
            xi[..., 1:4] / 0.05,
            (xi[..., 4:5] - 2.0) / 10.0,
        ]
        if d >= 6:
            parts.append((xi[..., 5:6] - 0.5) / 0.5)
        if d >= 7:
            parts.append((xi[..., 6:7] - 1.0) / 0.15)
        if d >= 8:
            parts.append((xi[..., 7:8] - 1.0) / 0.20)
        return torch.cat(parts, dim=-1)

    parts = [
        (xi[..., 0:1] - 0.75) / 0.40,      # friction in [0.35, 1.15]
        (xi[..., 1:2] - 0.075) / 0.075,    # restitution in [0.00, 0.15]
        xi[..., 2:5] / 0.05,               # com_offset in +/-0.05 m
        (xi[..., 5:6] - 2.0) / 10.0,       # mass_delta in [-8, +12] kg
        (xi[..., 6:7] - 0.5) / 0.5,        # delay_frac in [0, 1]
        (xi[..., 7:8] - 1.0) / 0.15,       # kp_scale in [0.85, 1.15]
        (xi[..., 8:9] - 1.0) / 0.20,       # kd_scale in [0.80, 1.20]
    ]
    if d >= 10:
        parts.append((xi[..., 9:10] - 1.25) / 0.75)  # joint_fric_scale in [0.5, 2.0]
    if d > 10:
        parts.append(xi[..., 10:])
    return torch.cat(parts, dim=-1)


class MDP:
    """Analytic MDP shared identically by real PhysX simulation and imagined BPTT rollouts."""

    def __init__(
        self,
        spec: RobotSpec,
        cmd,
        default_q: torch.Tensor,
        cfg: RewardCfg | None = None,
        xi_dim: int = XI_DIM,
        qd_limit: torch.Tensor | None = None,
        terrain_dim: int = 0,
        terrain=None,
    ):
        self.spec = spec
        self.cmd = cmd
        self.cfg = cfg or RewardCfg()
        self.dev = cmd.cmd.device
        self.xi_dim = int(xi_dim)
        self.terrain = terrain
        self.terrain_dim = int(terrain.terrain_dim) if terrain is not None else int(terrain_dim)
        self.dt = float(spec.control_dt)

        self.nq, self.nd, self.na, self.nj = spec.nq, spec.nd, spec.na, spec.nj
        self.q_idx_t = torch.tensor(spec.q_idx, dtype=torch.long, device=self.dev)
        self.qd_idx_t = torch.tensor(spec.qd_idx, dtype=torch.long, device=self.dev)
        self.leg_idx_t = torch.tensor(spec.leg_idx, dtype=torch.long, device=self.dev)
        self.wheel_idx_t = torch.tensor(spec.wheel_idx, dtype=torch.long, device=self.dev)
        self.leg_scales_t = torch.tensor(spec.leg_action_scales, dtype=torch.float32, device=self.dev)
        self.r_back_b = torch.tensor(spec.back_offset, dtype=torch.float32, device=self.dev)

        # Per-joint-type indices inside 12-dim q_leg (order-independent)
        self.hip_loc_t = torch.tensor(spec.hip_local_idx, dtype=torch.long, device=self.dev)
        self.flex_loc_t = torch.tensor(
            list(spec.thigh_local_idx) + list(spec.calf_local_idx), dtype=torch.long, device=self.dev
        )
        self.leg_kp_t = torch.tensor(spec.leg_kp, dtype=torch.float32, device=self.dev)
        self.leg_kd_t = torch.tensor(spec.leg_kd, dtype=torch.float32, device=self.dev)
        self.leg_effort_t = torch.tensor(spec.leg_effort_limit, dtype=torch.float32, device=self.dev)

        # Wheel forward-kinematics buffers (FL, FR, RL, RR) using official B2-W URDF dimensions
        self._has_fk = len(spec.leg_triplets) == 4
        if self._has_fk:
            self._fk_hip = torch.tensor([t[0] for t in spec.leg_triplets], dtype=torch.long, device=self.dev)
            self._fk_thigh = torch.tensor([t[1] for t in spec.leg_triplets], dtype=torch.long, device=self.dev)
            self._fk_calf = torch.tensor([t[2] for t in spec.leg_triplets], dtype=torch.long, device=self.dev)
            self._hip_off_b = torch.tensor(HIP_OFFSETS_B, dtype=torch.float32, device=self.dev)  # (4, 3)
            self._leg_side = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float32, device=self.dev)

        self.default_q = default_q.to(device=self.dev, dtype=torch.float32)
        self.default_q_leg = self.default_q[self.leg_idx_t]

        # Proprioceptive observation noise (realistic B2-W encoders + IMU)
        # obs layout: [q_leg - q0 (12), qd_leg (12), qd_wheel (4), w_b (3), g_b (3), a_prev (16), gait_phase (2)] = 52
        noise = torch.zeros(self.obs_dim, device=self.dev)
        noise[: self.nq] = 0.01
        noise[self.nq : self.nq + self.spec.nl] = 0.35
        noise[self.nq + self.spec.nl : self.nq + self.nd] = 0.80
        noise[self.nq + self.nd : self.nq + self.nd + 3] = 0.15
        noise[self.nq + self.nd + 3 : self.nq + self.nd + 6] = 0.03
        # a_prev(16) and gait_phase(2) have zero noise
        self.obs_noise = noise
        self.scan_noise = 0.012

        c = self.cfg
        self.max_step_reward = float(
            (c.w_track_lin + c.w_track_ang + c.w_height + c.w_orient + c.w_smooth_acc_exp) * self.dt
        )

        if spec.q_lo is not None and spec.q_hi is not None:
            self.q_lo_t = spec.q_lo.to(self.dev)[self.q_idx_t]
            self.q_hi_t = spec.q_hi.to(self.dev)[self.q_idx_t]
            mid = 0.5 * (self.q_lo_t + self.q_hi_t)
            half = 0.5 * (self.q_hi_t - self.q_lo_t) * float(c.soft_limit_factor)
            self.q_soft_lo_t = mid - half
            self.q_soft_hi_t = mid + half
        else:
            self.q_lo_t = self.q_hi_t = None
            self.q_soft_lo_t = self.q_soft_hi_t = None

        if qd_limit is not None:
            qd_limit = qd_limit.to(self.dev) if torch.is_tensor(qd_limit) else torch.tensor(qd_limit, device=self.dev)
            self.qd_max = qd_limit[self.qd_idx_t].abs().clamp(min=14.0, max=80.0)
        else:
            if spec.leg_vel_limit and len(spec.leg_vel_limit) == spec.nl:
                leg_lim = [float(v) * 1.5 for v in spec.leg_vel_limit]
            else:
                leg_lim = [35.0] * spec.nl
            whl_lim = [float(spec.wheel_vel_limit) * 1.5] * spec.nw
            self.qd_max = torch.tensor(leg_lim + whl_lim, dtype=torch.float32, device=self.dev)

    @property
    def state_dim(self) -> int:
        # p(3) + quat(4) + v(3) + w(3) + q_leg(12) + qd_all(16) = 41
        return 13 + self.nq + self.nd

    @property
    def wm_out_dim(self) -> int:
        # dp(3) + dth(3) + dv_b(3) + dw_b(3) + dq_leg(12) + dqd_all(16) = 40
        return 12 + self.nq + self.nd

    @property
    def inv_dim(self) -> int:
        # z_rel(1) + rot6d(6) + v_b(3) + w_b(3) + q_leg(12) + qd_all(16) = 41
        return 13 + self.nq + self.nd

    @property
    def obs_dim(self) -> int:
        # q_leg_rel(12) + qd_all(16) + w_b(3) + g_b(3) + a_prev(16) + gait_phase(2) = 52
        return self.nq + self.nd + 6 + self.na + 2

    @property
    def critic_extra(self) -> int:
        # err(4) + a_back_h(3) + gait_phase(2) + xi(xi_dim)
        return 9 + self.xi_dim

    def flatten_state(self, S) -> torch.Tensor:
        p, R, v, w, q, qd = S
        return torch.cat((p, mat_to_quat(R), v, w, q, qd), dim=-1)

    def unflatten_state(self, x: torch.Tensor):
        nq, nd = self.nq, self.nd
        p = x[..., 0:3]
        R = quat_to_mat(x[..., 3:7])
        v = x[..., 7:10]
        w = x[..., 10:13]
        q = x[..., 13 : 13 + nq]
        qd = x[..., 13 + nq : 13 + nq + nd]
        return (p, R, v, w, q, qd)

    def sanitize(self, S):
        """Clamp imagined states into a physically valid box to prevent rollout divergence."""
        p, R, v, w, q, qd = S
        if self.terrain is not None:
            h_g = self.terrain.height(p[..., :2])
            z = h_g + (p[..., 2] - h_g).clamp(0.08, 2.0)
        else:
            z = p[..., 2].clamp(0.08, 2.0)
        p = torch.stack((p[..., 0], p[..., 1], z), dim=-1)
        v = v.clamp(-12.0, 12.0)
        w = w.clamp(-25.0, 25.0)
        if self.q_lo_t is not None and self.q_hi_t is not None:
            q = torch.maximum(torch.minimum(q, self.q_hi_t), self.q_lo_t)
        else:
            q = q.clamp(-4.0, 4.0)
        qd = torch.maximum(torch.minimum(qd, self.qd_max), -self.qd_max)
        return (p, R, v, w, q, qd)

    def gait_phase_features(self, f: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """2-dim pivot-gated gait clock `[pivot_gate * sin(phi), pivot_gate * cos(phi)]`."""
        cmd = self.cmd.cmd_at(f)
        pg = compute_pivot_gate(cmd[..., 0], cmd[..., 2])
        return torch.stack((pg * torch.sin(phi), pg * torch.cos(phi)), dim=-1)

    def obs(
        self,
        S,
        a_prev: torch.Tensor,
        gait_phase: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, R, _, w, q, qd = S
        Rt = R.transpose(-1, -2)
        w_b = (Rt @ w.unsqueeze(-1)).squeeze(-1)
        g_b = -R[..., 2, :]  # projected gravity vector in body frame (upright -> [0, 0, -1])
        if gait_phase is None:
            gait_phase = torch.zeros(*a_prev.shape[:-1], 2, device=a_prev.device, dtype=a_prev.dtype)
        return torch.cat((q - self.default_q_leg, qd, w_b, g_b, a_prev, gait_phase), dim=-1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2.0 * torch.rand_like(o) - 1.0) * self.obs_noise

    def add_obs_bias(
        self,
        o: torch.Tensor,
        q_bias: torch.Tensor | None = None,
        g_bias: torch.Tensor | None = None,
        w_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply constant per-episode encoder zero-offset and IMU roll/pitch/gyro biases."""
        if q_bias is None and g_bias is None and w_bias is None:
            return o
        out = o.clone()
        if q_bias is not None:
            qb = q_bias.unsqueeze(-2) if (out.ndim == q_bias.ndim + 1) else q_bias
            out[..., : self.nq] = out[..., : self.nq] + qb
        w_idx = self.nq + self.nd
        if w_bias is not None:
            wb = w_bias.unsqueeze(-2) if (out.ndim == w_bias.ndim + 1) else w_bias
            out[..., w_idx : w_idx + 3] = out[..., w_idx : w_idx + 3] + wb
        g_idx = w_idx + 3
        if g_bias is not None:
            gb = g_bias.unsqueeze(-2) if (out.ndim == g_bias.ndim + 1) else g_bias
            g_new = out[..., g_idx : g_idx + 3] + gb
            out[..., g_idx : g_idx + 3] = g_new / g_new.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return out

    def add_scan_noise(self, scan: torch.Tensor) -> torch.Tensor:
        return (scan + torch.randn_like(scan) * self.scan_noise).clamp(-SCAN_CLIP, SCAN_CLIP)

    def policy_scan_noise(
        self,
        p: torch.Tensor | None = None,
        R: torch.Tensor | None = None,
        scan_cfg: ScanNoiseCfg | None = None,
        xy_drift: torch.Tensor | tuple[float, float] | None = None,
        yaw_drift: torch.Tensor | float | None = None,
        z_bias: torch.Tensor | float | None = None,
        relief_clean: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Produce realistic degraded policy scan observation for asymmetric WM/Policy training.

        When `self.terrain` and `(p, R)` are provided, samples directly through `terrain.relief_noisy`
        with spatial drift, yaw drift, vertical bias, voxel blur, Gaussian noise, outliers, and dropout.
        When only `relief_clean` is provided, applies zero-drift noise/outlier/dropout degradation.
        """
        cfg = scan_cfg or ScanNoiseCfg()
        if self.terrain is not None and p is not None and R is not None:
            return self.terrain.relief_noisy(
                p,
                R,
                xy_drift=xy_drift,
                yaw_drift=yaw_drift,
                z_bias=z_bias,
                noise_std=cfg.noise_std,
                dropout_prob=cfg.dropout_prob,
                outlier_prob=cfg.outlier_prob,
                outlier_amp=cfg.outlier_amp,
                blur_alpha=cfg.blur_alpha,
            )
        if relief_clean is None:
            raise ValueError("policy_scan_noise requires either (terrain, p, R) or relief_clean.")
        rel = relief_clean
        if z_bias is not None:
            zb = torch.as_tensor(z_bias, device=rel.device, dtype=rel.dtype)
            if zb.ndim > 0 and zb.ndim < rel.ndim and not (zb.ndim >= 2 and zb.shape[-1] == 1):
                zb = zb.unsqueeze(-1)
            rel = rel + zb
        if cfg.noise_std > 0.0:
            rel = rel + torch.randn_like(rel) * float(cfg.noise_std)
        if cfg.outlier_prob > 0.0 and cfg.outlier_amp > 0.0:
            omask = torch.rand_like(rel) < float(cfg.outlier_prob)
            spikes = (2.0 * torch.rand_like(rel) - 1.0) * float(cfg.outlier_amp)
            rel = torch.where(omask, rel + spikes, rel)
        if cfg.dropout_prob > 0.0:
            dmask = torch.rand_like(rel) < float(cfg.dropout_prob)
            rel = torch.where(dmask, torch.zeros_like(rel), rel)
        return rel.clamp(-SCAN_CLIP, SCAN_CLIP)

    def back_accel(self, S0, S1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return compute_back_acceleration(S0, S1, self.r_back_b, dt=self.dt)

    def wheel_body_positions(self, q: torch.Tensor) -> torch.Tensor:
        """Exact differentiable 4-wheel centers in body frame (..., 4, 3) ordered (FL, FR, RL, RR)."""
        hip = q[..., self._fk_hip]      # (..., 4)
        thigh = q[..., self._fk_thigh]  # (..., 4)
        calf = q[..., self._fk_calf]    # (..., 4)

        x_h = -THIGH_LENGTH * torch.sin(thigh) - CALF_LENGTH * torch.sin(thigh + calf)
        z_h = -THIGH_LENGTH * torch.cos(thigh) - CALF_LENGTH * torch.cos(thigh + calf)
        y_h = self._leg_side * (THIGH_Y_OFFSET + WHEEL_Y_EXTRA)

        ch, sh = torch.cos(hip), torch.sin(hip)
        return torch.stack(
            (
                x_h + self._hip_off_b[:, 0],
                y_h * ch - z_h * sh + self._hip_off_b[:, 1],
                y_h * sh + z_h * ch + self._hip_off_b[:, 2],
            ),
            dim=-1,
        )

    def wheelbase_lr(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Left `(FL_x - RL_x)` and right `(FR_x - RR_x)` longitudinal wheelbases in body frame [m]."""
        p_b = self.wheel_body_positions(q)
        return p_b[..., 0, 0] - p_b[..., 2, 0], p_b[..., 1, 0] - p_b[..., 3, 0]

    def wheel_geometry(self, p: torch.Tensor, R: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact differentiable 4-wheel centers in world frame (..., 4, 3) and vertical half-extents (..., 4).

        Uses official Unitree B2-W URDF link lengths (thigh=0.350, calf=0.350, wheel R=0.1129, w/2=0.025).
        """
        hip = q[..., self._fk_hip]
        ch, sh = torch.cos(hip), torch.sin(hip)
        p_b = self.wheel_body_positions(q)
        p_w = p.unsqueeze(-2) + torch.einsum("...ij,...kj->...ki", R, p_b)
        axle_z = R[..., 2, 1].unsqueeze(-1) * ch + R[..., 2, 2].unsqueeze(-1) * sh
        radius_z = WHEEL_RADIUS * torch.sqrt((1.0 - axle_z * axle_z).clamp_min(1e-6)) + WHEEL_HALF_WIDTH * axle_z.abs()
        return p_w, radius_z

    def compute_high_obs_gate(
        self,
        p: torch.Tensor,
        R: torch.Tensor,
        q: torch.Tensor,
        vx_cmd: torch.Tensor,
        wheel_p_w: torch.Tensor | None = None,
        wheel_hg: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-wheel feedforward high-threshold gate in [0, 1] (`step_dh > 8.5 cm -> 1.0 at >=12 cm`).

        Samples `terrain.height` at +0.08, +0.20, +0.32 m ahead of each wheel along heading * sign(vx_cmd).
        Returns `(step_dh, high_obs_gate)` each of shape `(..., 4)`.
        """
        if self.terrain is None or not self._has_fk:
            z4 = torch.zeros(*p.shape[:-1], 4, device=p.device, dtype=p.dtype)
            return z4, z4
        if wheel_p_w is None:
            wheel_p_w, _ = self.wheel_geometry(p, R, q)
        if wheel_hg is None:
            wheel_hg = self.terrain.height(wheel_p_w[..., :2])
        fx, fy = R[..., 0, 0], R[..., 1, 0]
        fn = torch.sqrt(fx * fx + fy * fy + 1e-8)
        dir_sign = torch.where(vx_cmd < -0.05, -torch.ones_like(vx_cmd), torch.ones_like(vx_cmd))
        ux = (fx / fn * dir_sign).unsqueeze(-1)  # (..., 1)
        uy = (fy / fn * dir_sign).unsqueeze(-1)
        wx = wheel_p_w[..., 0]  # (..., 4)
        wy = wheel_p_w[..., 1]
        h_max = wheel_hg
        for d in (0.08, 0.20, 0.32):
            xy_ahead = torch.stack((wx + d * ux, wy + d * uy), dim=-1)
            h_max = torch.maximum(h_max, self.terrain.height(xy_ahead))
        step_dh = (h_max - wheel_hg).clamp_min(0.0)
        high_obs_gate = ((step_dh - 0.085) / 0.035).clamp(0.0, 1.0)
        return step_dh, high_obs_gate

    def reward(
        self,
        S0,
        S1,
        f1: torch.Tensor,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        a_back_prev: torch.Tensor | None = None,
        a_prev2: torch.Tensor | None = None,
        relief_true: torch.Tensor | None = None,
        phi: torch.Tensor | None = None,
        terms: bool = False,
    ):
        """Analytic differentiable reward combining steady tracking, smooth arm-mount suspension, and anti-splay."""
        c = self.cfg
        p, R, v, w, q, qd = S1
        cmd = self.cmd.cmd_at(f1)
        acc_ref = self.cmd.acc_ref_at(f1)

        vx_cmd, vy_cmd, wz_cmd, h_cmd = cmd[..., 0], cmd[..., 1], cmd[..., 2], cmd[..., 3]
        pivot_gate = compute_pivot_gate(vx_cmd, wz_cmd)
        Rt = R.transpose(-1, -2)
        v_b = (Rt @ v.unsqueeze(-1)).squeeze(-1)
        w_b = (Rt @ w.unsqueeze(-1)).squeeze(-1)

        # Heading-aligned horizontal velocity
        fx, fy = R[..., 0, 0], R[..., 1, 0]
        fn = torch.sqrt(fx * fx + fy * fy + 1e-8)
        v_fwd = (v[..., 0] * fx + v[..., 1] * fy) / fn
        v_lat = (v[..., 1] * fx - v[..., 0] * fy) / fn

        # Projected gravity: upright => g_b = (0, 0, -1), roll/pitch error => g_b[..., :2]
        g_b = -R[..., 2, :]
        g_xy_sq = g_b[..., 0] ** 2 + g_b[..., 1] ** 2

        # Active suspension height target: track low-pass smoothed terrain mean + h_cmd
        h_smooth = self.terrain.smooth_height(p[..., :2]) if self.terrain is not None else 0.0

        e_vx = torch.clamp(vx_cmd - v_fwd, -c.lin_err_clip, c.lin_err_clip)
        e_vy = torch.clamp(vy_cmd - v_lat, -c.lin_err_clip, c.lin_err_clip)
        e_wz = torch.clamp(wz_cmd - w_b[..., 2], -c.ang_err_clip, c.ang_err_clip)
        e_h = torch.clamp((h_smooth + h_cmd) - p[..., 2], -c.height_err_clip, c.height_err_clip)

        # --- Tracking rewards ---
        r_track_lin = c.w_track_lin * torch.exp(-(e_vx**2 + 0.5 * e_vy**2) / c.sigma_lin)
        r_track_lin_sq = c.w_track_lin_sq * (e_vx**2 + e_vy**2)
        r_track_ang = c.w_track_ang * (1.0 + 0.8 * pivot_gate) * torch.exp(-(e_wz**2) / c.sigma_ang)
        r_track_ang_sq = c.w_track_ang_sq * (1.0 + 0.8 * pivot_gate) * (e_wz**2)
        r_height = c.w_height * torch.exp(-(e_h**2) / c.sigma_height)
        r_height_sq = c.w_height_sq * (e_h**2)
        r_orient = c.w_orient * torch.exp(-g_xy_sq / c.sigma_orient)
        r_orient_sq = c.w_orient_sq * g_xy_sq

        # --- Arm-mount (r_back) linear & angular acceleration + jerk ---
        a_back_h, alpha_b, _ = self.back_accel(S0, S1)
        a_err_x = torch.clamp(a_back_h[..., 0] - acc_ref[..., 0], -c.acc_clip, c.acc_clip)
        a_err_y = torch.clamp(a_back_h[..., 1] - acc_ref[..., 1], -c.acc_clip, c.acc_clip)
        a_z = torch.clamp(a_back_h[..., 2], -c.acc_clip, c.acc_clip)
        alpha_x = torch.clamp(alpha_b[..., 0], -c.ang_acc_clip, c.ang_acc_clip)
        alpha_y = torch.clamp(alpha_b[..., 1], -c.ang_acc_clip, c.ang_acc_clip)
        alpha_xy_sq = alpha_x**2 + alpha_y**2

        acc_metric = a_err_x**2 + a_err_y**2 + 4.0 * a_z**2
        # Relax arm-mount accel penalties by 65% during in-place pivot so 82 kg robot can shift weight & step cleanly
        pivot_acc_mult = 1.0 - 0.65 * pivot_gate
        r_smooth_acc = c.w_smooth_acc_exp * pivot_acc_mult * torch.exp(-acc_metric / c.sigma_smooth_acc)
        r_acc_z = c.w_back_acc_z * pivot_acc_mult * (a_z**2)
        r_acc_xy = c.w_back_acc_xy * (a_err_x**2 + a_err_y**2)
        r_ang_acc_xy = c.w_back_ang_acc_xy * alpha_xy_sq

        if a_back_prev is not None:
            jerk_h = torch.clamp((a_back_h - a_back_prev) / self.dt, -c.jerk_clip, c.jerk_clip)
            jerk_sq = jerk_h[..., 0] ** 2 + jerk_h[..., 1] ** 2 + 2.0 * jerk_h[..., 2] ** 2
            r_jerk = c.w_back_jerk * jerk_sq
        else:
            jerk_h = torch.zeros_like(a_back_h)
            r_jerk = torch.zeros_like(v_fwd)

        # --- Regularization, anti-splay posture & wheel-local rolling rewards ---
        r_vz = c.w_lin_vel_z * (v_b[..., 2] ** 2)
        r_wxy = c.w_ang_vel_xy * (w_b[..., 0] ** 2 + w_b[..., 1] ** 2)

        nl = self.spec.nl
        a_leg, a_wheel = a[..., :nl], a[..., nl:]
        qd_leg, qd_wheel = qd[..., :nl], qd[..., nl:]

        leg_dev = q - self.default_q_leg
        hip_dev = leg_dev[..., self.hip_loc_t]
        flex_dev = leg_dev[..., self.flex_loc_t]
        qd_hip = qd_leg[..., self.hip_loc_t]

        # Relax hip penalty by 60% during in-place pivot for natural lateral weight shift
        r_hip_pos = c.w_hip_pos * (1.0 - 0.60 * pivot_gate) * (hip_dev**2).sum(-1)
        r_hip_vel = c.w_hip_vel * (qd_hip**2).sum(-1)

        if self._has_fk and (
            c.w_wheel_lift != 0.0
            or c.w_rolling_leg_motion != 0.0
            or c.w_wheelbase != 0.0 or c.w_wheel_align != 0.0
            or c.w_pivot_step != 0.0 or c.w_pivot_step_sq != 0.0 or c.w_pivot_pair != 0.0
            or c.w_step_over != 0.0
            or self.terrain is not None
        ):
            wheel_p_w, wheel_rz = self.wheel_geometry(p, R, q)  # (..., 4, 3), (..., 4)
            if self.terrain is not None:
                full_rel = relief_true if relief_true is not None else self.terrain.relief(p, R)
                body_relief = full_rel.amax(dim=-1) - full_rel.amin(dim=-1)
                wheel_hg = self.terrain.height(wheel_p_w[..., :2])  # (..., 4)
                step_dh, high_obs_gate = self.compute_high_obs_gate(
                    p, R, q, vx_cmd, wheel_p_w=wheel_p_w, wheel_hg=wheel_hg
                )
            else:
                body_relief = torch.zeros_like(v_fwd)
                wheel_hg = torch.zeros_like(wheel_rz)
                step_dh = torch.zeros_like(wheel_rz)
                high_obs_gate = torch.zeros_like(wheel_rz)

            max_high_obs = high_obs_gate.amax(dim=-1)

            # Match FL/RL and FR/RR so an obstacle only relaxes the affected side.
            p_b = self.wheel_body_positions(q)
            wb_l = p_b[..., 0, 0] - p_b[..., 2, 0]
            wb_r = p_b[..., 1, 0] - p_b[..., 3, 0]
            min_wb = torch.minimum(wb_l, wb_r).detach()
            max_wb = torch.maximum(wb_l, wb_r).detach()
            wb = torch.stack((wb_l, wb_r), dim=-1)
            side_gate = torch.maximum(high_obs_gate[..., :2], high_obs_gate[..., 2:])
            short = (c.wb_min - wb).clamp_min(0.0)
            long = (wb - c.wb_max).clamp_min(0.0)
            ordinary = (1.0 - 0.85 * side_gate) * (short.square() + 0.5 * long.square())
            # With wb_min=0.54 m, add progressively stronger costs below 0.48 and 0.42 m.
            deep = 4.0 * (short - 0.06).clamp_min(0.0).square() + 12.0 * (short - 0.12).clamp_min(0.0).square()
            r_wheelbase = c.w_wheelbase * (ordinary + deep).sum(dim=-1)

            # Relax thigh/calf posture return up to 80% on bumps, split-level gravel, high thresholds & pivot stepping
            flex_relax = torch.maximum(
                (body_relief / 0.06).clamp(0.0, 1.0),
                torch.maximum(pivot_gate, max_high_obs),
            )
            r_leg_pos = c.w_leg_pos * (1.0 - 0.80 * flex_relax) * (flex_dev**2).sum(-1)

            # L/R leg symmetry: relaxed ALL THE WAY to 0.0 on split-level (lr_diff >= 5 cm), pivot, or high thresholds
            th_q = q[..., self._fk_thigh]  # FL, FR, RL, RR
            ca_q = q[..., self._fk_calf]
            sym_sq = (
                (th_q[..., 0] - th_q[..., 1]) ** 2
                + (th_q[..., 2] - th_q[..., 3]) ** 2
                + (ca_q[..., 0] - ca_q[..., 1]) ** 2
                + (ca_q[..., 2] - ca_q[..., 3]) ** 2
            )
            lr_diff = (wheel_hg[..., 0] - wheel_hg[..., 1]).abs() + (wheel_hg[..., 2] - wheel_hg[..., 3]).abs()
            sym_relax = torch.maximum(
                (lr_diff / 0.05).clamp(0.0, 1.0),
                torch.maximum(pivot_gate, max_high_obs),
            )
            sym_mult = 1.0 - 1.0 * sym_relax
            r_leg_sym = c.w_leg_sym * sym_mult * sym_sq
            leg_sym_rms = torch.sqrt(0.25 * sym_sq + 1e-12).detach()

            # Terrain-gated rolling discipline: active on flat ground for standstill, straight cruise, AND curved arcs
            flat_gate = (1.0 - (body_relief - 0.015) / 0.025).clamp(0.0, 1.0)
            # Straight travel and stops favor paired wheel centers. Allow independent legs over obstacles.
            stagger = p_b[..., 0::2, 0] - p_b[..., 1::2, 0]
            turn_relax = 1.0 - 0.7 * wz_cmd.abs().clamp(max=1.0)
            align_gate = (flat_gate * sym_mult * turn_relax).detach()
            r_wheel_align = c.w_wheel_align * align_gate * stagger.square().sum(dim=-1)
            roll_gate = 1.0 - pivot_gate
            gate = flat_gate * roll_gate

            clearance = wheel_p_w[..., 2] - wheel_rz - wheel_hg  # (..., 4)
            lift_excess = ((clearance - 0.012).clamp_min(0.0) / 0.05) ** 2
            r_wheel_lift = c.w_wheel_lift * gate * (lift_excess * (1.0 - high_obs_gate)).sum(-1)

            tilt_relax = ((torch.sqrt(g_xy_sq + 1e-12) - 0.08) / 0.22).clamp(0.0, 1.0)
            r_rolling_motion = c.w_rolling_leg_motion * gate * (qd_leg**2).mean(-1) * (1.0 - 0.8 * tilt_relax)
            wheel_lift_mean = clearance.clamp_min(0.0).mean(-1).detach()
            wheel_lift_max = clearance.clamp_min(0.0).amax(dim=-1).detach()

            # Normalized dual-phase diagonal pivot-stepping reward (FL+RR vs FR+RL) gated by pivot_gate:
            # Combines body-frame wheel-center retraction target (7.0 cm swing -> eliminates ground-contact dead-zone!)
            # with world-frame wheel clearance tracking (5.5 cm swing).
            if phi is not None and (c.w_pivot_step != 0.0 or c.w_pivot_step_sq != 0.0 or c.w_pivot_pair != 0.0):
                s_phi = torch.sin(phi)
                H = max(float(c.pivot_step_height), 1e-3)
                hA_w = H * torch.relu(s_phi)
                hB_w = H * torch.relu(-s_phi)
                h_des_w = torch.stack((hA_w, hB_w, hB_w, hA_w), dim=-1)  # FL, FR, RL, RR
                z_nom_b = -(h_cmd - WHEEL_RADIUS)
                hA_b = 0.070 * torch.relu(s_phi)
                hB_b = 0.070 * torch.relu(-s_phi)
                z_des_b = z_nom_b.unsqueeze(-1) + torch.stack((hA_b, hB_b, hB_b, hA_b), dim=-1)
                err_b = (p_b[..., 2] - z_des_b) / H
                err_w = (clearance.clamp(min=-0.02, max=0.18) - h_des_w) / H
                step_err2 = 0.65 * (err_b**2).mean(dim=-1) + 0.35 * (err_w**2).mean(dim=-1)
                r_pivot_step = pivot_gate * (
                    c.w_pivot_step * torch.exp(-2.0 * step_err2) + c.w_pivot_step_sq * step_err2
                )
                if c.w_pivot_pair != 0.0:
                    # Clearance is differentiable in imagined states. Each pair tracks swing or ground together.
                    e2 = err_w.square()
                    pair_error = 0.5 * (torch.maximum(e2[..., 0], e2[..., 3]) + torch.maximum(e2[..., 1], e2[..., 2]))
                    r_pivot_step = r_pivot_step + pivot_gate * c.w_pivot_pair * pair_error
            else:
                r_pivot_step = torch.zeros_like(v_fwd)

            # Feedforward high-threshold lift guidance (strictly 0 on 5-6 cm low thresholds, active on 12-15 cm)
            if c.w_step_over != 0.0 and self.terrain is not None:
                h_over = (step_dh + 0.045).clamp(max=0.22)
                over_err_norm = (clearance.clamp(min=-0.02, max=0.26) - h_over) / 0.08
                over_err_sq = over_err_norm**2
                r_step_over = (
                    high_obs_gate * c.w_step_over * (torch.exp(-2.0 * over_err_sq) - 0.5 * over_err_sq)
                ).mean(dim=-1)
            else:
                r_step_over = torch.zeros_like(v_fwd)
        else:
            r_wheelbase = torch.zeros_like(v_fwd)
            r_wheel_align = torch.zeros_like(v_fwd)
            min_wb = torch.full_like(v_fwd, 0.657)
            max_wb = torch.full_like(v_fwd, 0.657)
            r_leg_pos = c.w_leg_pos * (flex_dev**2).sum(-1)
            r_leg_sym = torch.zeros_like(v_fwd)
            leg_sym_rms = torch.zeros_like(v_fwd)
            r_wheel_lift = torch.zeros_like(v_fwd)
            r_rolling_motion = torch.zeros_like(v_fwd)
            wheel_lift_mean = torch.zeros_like(v_fwd)
            wheel_lift_max = torch.zeros_like(v_fwd)
            r_pivot_step = torch.zeros_like(v_fwd)
            r_step_over = torch.zeros_like(v_fwd)

        # Soft joint position limits (0.9x official B2-W URDF limits)
        if self.q_soft_lo_t is not None and self.q_soft_hi_t is not None and c.w_dof_limits != 0.0:
            lim_viol = (self.q_soft_lo_t - q).clamp_min(0.0) + (q - self.q_soft_hi_t).clamp_min(0.0)
            r_dof_limits = c.w_dof_limits * lim_viol.sum(-1)
        else:
            r_dof_limits = torch.zeros_like(v_fwd)

        # Standstill braking penalty at zero command
        if c.w_standstill != 0.0:
            standing = ((vx_cmd**2 + vy_cmd**2 + wz_cmd**2) < 1e-4).to(v_fwd.dtype)
            still_cost = (v_b**2).sum(-1) + (w_b**2).sum(-1) + 0.01 * (qd_wheel**2).sum(-1)
            r_standstill = c.w_standstill * standing * still_cost.clamp(max=10.0)
        else:
            r_standstill = torch.zeros_like(v_fwd)

        r_lvel = c.w_leg_vel * (qd_leg**2).sum(-1)
        r_wvel = c.w_wheel_vel * (qd_wheel**2).sum(-1)
        da1 = a - a_prev
        r_rate = c.w_action_rate * (da1**2).sum(-1)
        if a_prev2 is not None and c.w_action_acc != 0.0:
            da2 = a - 2.0 * a_prev + a_prev2
            r_act_acc = c.w_action_acc * (da2**2).sum(-1)
        else:
            da2 = torch.zeros_like(a)
            r_act_acc = torch.zeros_like(v_fwd)

        # Per-joint analytic torque surrogate aligned with official B2-W URDF actuators
        q_leg_tgt = self.default_q_leg + self.leg_scales_t * a_leg
        v_wheel_tgt = torch.clamp(ACTION_SCALE_WHEEL * a_wheel, -WHEEL_VEL_LIMIT, WHEEL_VEL_LIMIT)
        tau_leg_raw = self.leg_kp_t * (q_leg_tgt - q) - self.leg_kd_t * qd_leg
        tau_leg = torch.maximum(torch.minimum(tau_leg_raw, self.leg_effort_t), -self.leg_effort_t)
        tau_wheel = torch.clamp(KD_WHEEL * (v_wheel_tgt - qd_wheel), -EFFORT_LIMIT_WHEEL, EFFORT_LIMIT_WHEEL)
        r_torque = c.w_joint_torque * (tau_leg**2).sum(-1)
        r_wpower = c.w_wheel_power * torch.clamp(tau_wheel * qd_wheel, min=0.0).sum(-1)

        term = self.termination(S1).to(v_fwd.dtype)
        r_term = c.w_termination * term

        r = (
            r_track_lin + r_track_lin_sq + r_track_ang + r_track_ang_sq
            + r_height + r_height_sq + r_orient + r_orient_sq
            + r_smooth_acc + r_acc_z + r_acc_xy + r_ang_acc_xy + r_jerk
            + r_vz + r_wxy + r_leg_pos + r_leg_sym + r_hip_pos + r_hip_vel
            + r_wheelbase + r_wheel_align + r_pivot_step + r_step_over
            + r_wheel_lift + r_rolling_motion + r_dof_limits + r_standstill
            + r_lvel + r_wvel + r_rate + r_act_acc + r_torque + r_wpower + r_term
        ) * self.dt

        if not terms:
            return r, a_back_h

        return r, a_back_h, {
            "track_lin": r_track_lin * self.dt,
            "track_ang": r_track_ang * self.dt,
            "height": r_height * self.dt,
            "orient": r_orient * self.dt,
            "smooth_acc": r_smooth_acc * self.dt,
            "acc_z": r_acc_z * self.dt,
            "acc_xy": r_acc_xy * self.dt,
            "ang_acc_xy": r_ang_acc_xy * self.dt,
            "jerk": r_jerk * self.dt,
            "hip_pos": r_hip_pos * self.dt,
            "wheelbase_pen": r_wheelbase * self.dt,
            "wheel_align_pen": r_wheel_align * self.dt,
            "pivot_step": r_pivot_step * self.dt,
            "step_over": r_step_over * self.dt,
            "wheel_lift_pen": r_wheel_lift * self.dt,
            "act_acc_pen": r_act_acc * self.dt,
            "e_vx": e_vx.detach().abs(),
            "e_wz": e_wz.detach().abs(),
            "e_h": e_h.detach().abs(),
            "a_back_norm": a_back_h.detach().norm(dim=-1),
            "a_back_z_abs": a_back_h[..., 2].detach().abs(),
            "a_back_err_norm": torch.stack((a_err_x, a_err_y, a_z), -1).detach().norm(dim=-1),
            "alpha_xy_norm": torch.sqrt(alpha_xy_sq + 1e-12).detach(),
            "jerk_norm": jerk_h.detach().norm(dim=-1),
            "da1_norm": da1.detach().norm(dim=-1),
            "da2_norm": da2.detach().norm(dim=-1),
            "leg_dev_rms": torch.sqrt((leg_dev**2).mean(-1)).detach(),
            "leg_sym_rms": leg_sym_rms,
            "hip_dev_rms": torch.sqrt((hip_dev**2).mean(-1)).detach(),
            "hip_dev_max": hip_dev.abs().amax(dim=-1).detach(),
            "wheel_lift_m": wheel_lift_mean,
            "wheel_lift_max_m": wheel_lift_max,
            "min_wheelbase_m": min_wb,
            "max_wheelbase_m": max_wb,
            "terminated": term.detach(),
        }

    def termination(self, S) -> torch.Tensor:
        p, R, v, _, q, qd = S
        z_rel = p[..., 2] - self.terrain.height(p[..., :2]) if self.terrain is not None else p[..., 2]
        too_low = z_rel < self.cfg.term_height
        tilted = R[..., 2, 2] < self.cfg.term_tilt_cos
        fast = v.norm(dim=-1) > self.cfg.term_speed
        bad = ~torch.isfinite(q).all(-1) | ~torch.isfinite(qd).all(-1) | ~torch.isfinite(p).all(-1)
        return too_low | tilted | fast | bad

    def soft_termination(self, S, tz: float = 0.020, tt: float = 0.025) -> torch.Tensor:
        p, R = S[0], S[1]
        z_rel = p[..., 2] - self.terrain.height(p[..., :2]) if self.terrain is not None else p[..., 2]
        low = torch.sigmoid((self.cfg.term_height - z_rel) / tz)
        tilt = torch.sigmoid((self.cfg.term_tilt_cos - R[..., 2, 2]) / tt)
        return 1.0 - (1.0 - low) * (1.0 - tilt)

    def critic_features(
        self,
        S,
        f: torch.Tensor,
        xi_n: torch.Tensor,
        a_back_h: torch.Tensor,
        h_ground: torch.Tensor | None = None,
        h_smooth: torch.Tensor | None = None,
        gait_phase: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p, R, v, w, _, _ = S
        if h_ground is None and self.terrain is not None:
            h_ground = self.terrain.height(p[..., :2])
        if h_smooth is None and self.terrain is not None:
            h_smooth = self.terrain.smooth_height(p[..., :2])
        cmd = self.cmd.cmd_at(f)
        Rt = R.transpose(-1, -2)
        v_b = (Rt @ v.unsqueeze(-1)).squeeze(-1)
        w_b = (Rt @ w.unsqueeze(-1)).squeeze(-1)
        h_ref = (h_smooth + cmd[..., 3]) if h_smooth is not None else cmd[..., 3]
        err = torch.stack(
            (v_b[..., 0] - cmd[..., 0], v_b[..., 1] - cmd[..., 1], w_b[..., 2] - cmd[..., 2], p[..., 2] - h_ref),
            dim=-1,
        )
        if gait_phase is None:
            gait_phase = torch.zeros(*p.shape[:-1], 2, device=p.device, dtype=p.dtype)
        return torch.cat(
            (invariant_features(S, h_ground=h_ground), err, a_back_h.clamp(-10.0, 10.0), gait_phase, xi_n),
            dim=-1,
        )
