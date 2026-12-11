# SPDX-License-Identifier: MIT
"""Smooth velocity / yaw / height command library with analytic reference accelerations for Unitree B2-W.

Each frame stores:
    cmd[f] = [vx_cmd, vy_cmd, wz_cmd, h_cmd]   (4 dims -> passed to policy lookahead goal)
    acc[f] = [ax_ref, ay_ref, az_ref]          (3 dims -> physically consistent smooth target accel
                                                in heading frame, including centripetal vx * wz)

Pure-NumPy suite builders (`make_eval_suite_b2w_np`, `make_eval_suite_flat_np`,
`make_eval_suite_playground_np`) are exported without requiring PyTorch so MuJoCo Sim2Sim
shares 1:1 identical command trajectories with Isaac Lab evaluation.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - allow pure-NumPy eval suite inspection without torch
    torch = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import torch as _torch

from .spec import CONTROL_DT, DEFAULT_BACK_OFFSET, Z_STAND_DEFAULT

BIN_FRAMES = 50      # 1.0 s per adaptive sampling bin (@ 50 Hz)
CMD_DIM = 4          # (vx, vy, wz, h)
ACC_DIM = 3          # (ax_ref, ay_ref, az_ref) in heading frame


def _ramp_segment_np(
    T: int,
    z_stand: float,
    vals_and_times: list[tuple[float, float, float]],
    dt: float = CONTROL_DT,
) -> np.ndarray:
    """Piecewise smooth-cosine profile: list of (t_end_s, vx, wz) -> (T, 4) float32 array."""
    t = np.arange(T, dtype=np.float32) * float(dt)
    out = np.zeros((T, CMD_DIM), dtype=np.float32)
    out[:, 3] = float(z_stand)
    t_prev, vx_p, wz_p = 0.0, 0.0, 0.0
    for t_end, vx_n, wz_n in vals_and_times:
        mask = (t >= t_prev) & (t < t_end)
        if np.any(mask):
            u = np.clip((t[mask] - t_prev) / max(t_end - t_prev, 1e-6), 0.0, 1.0)
            s = 0.5 * (1.0 - np.cos(math.pi * u))
            out[mask, 0] = vx_p + s * (vx_n - vx_p)
            out[mask, 2] = wz_p + s * (wz_n - wz_p)
        t_prev, vx_p, wz_p = t_end, vx_n, wz_n
    out[t >= t_prev, 0] = vx_p
    out[t >= t_prev, 2] = wz_p
    return out


def make_eval_suite_b2w_np(
    z_stand: float = Z_STAND_DEFAULT,
    dt: float = CONTROL_DT,
) -> tuple[list[np.ndarray], list[str]]:
    """Deterministic 5-lane Stage 1 V3 B2-W evaluation suite matching `eval_b2w` terrain (T=650 = 13.0 s).

      0. flat_fwd_bwd:   flat ground, smooth +0.75 m/s forward -> stop -> -0.65 m/s reverse -> stop
      1. low_threshold:  steady +0.65 m/s across 3 low thresholds (5.0 / 5.5 / 6.0 cm @ x=2.2, 4.4, 6.6 m)
      2. high_threshold: steady +0.50 m/s across 2 steep 14.0 cm high thresholds (@ x=2.2, 5.0 m)
      3. asym_gravel:    steady +0.60 m/s across alternating 8 cm L/R split-level road + 2.8 cm gravel
      4. pivot_360:      flat ground vx=0, 0.4s wait -> 0.6s ramp -> 7.78s @ +0.75 rad/s -> 0.6s ramp down (~360 deg) -> settle
    """
    T = 650

    c0 = _ramp_segment_np(
        T,
        z_stand,
        [
            (0.4, 0.0, 0.0),
            (1.4, 0.75, 0.0),
            (4.8, 0.75, 0.0),
            (5.8, 0.0, 0.0),
            (6.6, 0.0, 0.0),
            (7.6, -0.65, 0.0),
            (11.0, -0.65, 0.0),
            (12.0, 0.0, 0.0),
            (13.0, 0.0, 0.0),
        ],
        dt=dt,
    )
    c1 = _ramp_segment_np(T, z_stand, [(0.3, 0.0, 0.0), (1.1, 0.65, 0.0), (13.0, 0.65, 0.0)], dt=dt)
    c2 = _ramp_segment_np(T, z_stand, [(0.3, 0.0, 0.0), (1.1, 0.50, 0.0), (13.0, 0.50, 0.0)], dt=dt)
    c3 = _ramp_segment_np(T, z_stand, [(0.3, 0.0, 0.0), (1.1, 0.60, 0.0), (13.0, 0.60, 0.0)], dt=dt)

    # Exact 360-deg integral: 0.4s wait, 0.6s cosine ramp up (0.5*0.6*0.75), 7.78s hold (7.78*0.75),
    # 0.6s cosine ramp down (0.5*0.6*0.75) -> total = (7.78 + 0.60) * 0.75 = 6.285 rad = 360.1 deg
    c4 = _ramp_segment_np(
        T,
        z_stand,
        [
            (0.40, 0.0, 0.0),
            (1.00, 0.0, 0.75),
            (8.78, 0.0, 0.75),
            (9.38, 0.0, 0.0),
            (13.00, 0.0, 0.0),
        ],
        dt=dt,
    )

    clips = [c0, c1, c2, c3, c4]
    names = [
        "flat_fwd_bwd",
        "low_threshold",
        "high_threshold",
        "asym_gravel",
        "pivot_360",
    ]
    return clips, names


def make_eval_suite_flat_np(
    z_stand: float = Z_STAND_DEFAULT,
    dt: float = CONTROL_DT,
) -> tuple[list[np.ndarray], list[str]]:
    """Deterministic 5-scenario flat-ground B2-W regression suite (T=500 = 10.0 s) at conservative speeds.

      0. accel_brake:  0 -> +1.0 m/s -> 0 -> -0.8 m/s -> 0 (smooth ramps)
      1. brisk_step:   0 -> +0.9 m/s (0.40s step) -> 0 (0.40s brake) -> +0.7 m/s
      2. slalom_turn:  cruise +0.65 m/s with sinusoidal steering wz = +/-0.85 rad/s
      3. sine_speed:   continuous sinusoidal speed +/-0.95 m/s + mild yaw +/-0.50 rad/s
      4. pivot_and_go: in-place yaw turn +1.0 -> -1.0 rad/s -> straight +0.85 m/s
    """
    T = 500
    t = np.arange(T, dtype=np.float32) * float(dt)
    env = np.ones(T, dtype=np.float32)
    env[:40] = 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, 40, dtype=np.float32)))

    c0 = _ramp_segment_np(
        T,
        z_stand,
        [
            (0.6, 0.0, 0.0),
            (2.0, 1.0, 0.0),
            (4.0, 1.0, 0.0),
            (5.4, 0.0, 0.0),
            (6.2, 0.0, 0.0),
            (7.6, -0.8, 0.0),
            (10.0, -0.8, 0.0),
        ],
        dt=dt,
    )
    c1 = _ramp_segment_np(
        T,
        z_stand,
        [
            (0.8, 0.0, 0.0),
            (1.2, 0.9, 0.0),
            (4.0, 0.9, 0.0),
            (4.4, 0.0, 0.0),
            (6.0, 0.0, 0.0),
            (6.4, 0.7, 0.0),
            (10.0, 0.7, 0.0),
        ],
        dt=dt,
    )
    c2 = np.zeros((T, CMD_DIM), dtype=np.float32)
    c2[:, 0] = 0.65 * env
    c2[:, 2] = 0.85 * np.sin(2.0 * math.pi * 0.25 * t) * env
    c2[:, 3] = float(z_stand)

    c3 = np.zeros((T, CMD_DIM), dtype=np.float32)
    c3[:, 0] = 0.95 * np.sin(2.0 * math.pi * 0.20 * t) * env
    c3[:, 2] = 0.50 * np.sin(2.0 * math.pi * 0.15 * t) * env
    c3[:, 3] = float(z_stand)

    c4 = _ramp_segment_np(
        T,
        z_stand,
        [
            (0.5, 0.0, 0.0),
            (1.3, 0.0, 1.0),
            (3.0, 0.0, 1.0),
            (4.0, 0.0, -1.0),
            (5.7, 0.0, -1.0),
            (6.5, 0.0, 0.0),
            (7.5, 0.85, 0.0),
            (10.0, 0.85, 0.0),
        ],
        dt=dt,
    )

    clips = [c0, c1, c2, c3, c4]
    names = ["accel_brake", "brisk_step", "slalom_turn", "sine_speed", "pivot_and_go"]
    return clips, names


def make_eval_suite_playground_np(
    z_stand: float = Z_STAND_DEFAULT,
    dt: float = CONTROL_DT,
) -> tuple[list[np.ndarray], list[str]]:
    """Deterministic 5-scenario validation suite matching `playground_diversity` lanes (T=650 = 13.0 s)."""
    T = 650
    c0 = _ramp_segment_np(T, z_stand, [(0.3, 0.0, 0.0), (1.2, 0.60, 0.0), (13.0, 0.60, 0.0)], dt=dt)
    c1 = _ramp_segment_np(T, z_stand, [(0.3, 0.0, 0.0), (1.2, 0.65, 0.0), (13.0, 0.65, 0.0)], dt=dt)
    c2 = _ramp_segment_np(T, z_stand, [(0.3, 0.0, 0.0), (1.2, 0.65, 0.0), (13.0, 0.65, 0.0)], dt=dt)
    c3 = _ramp_segment_np(T, z_stand, [(0.3, 0.0, 0.0), (1.2, 0.60, 0.0), (13.0, 0.60, 0.0)], dt=dt)
    c4 = _ramp_segment_np(T, z_stand, [(0.3, 0.0, 0.0), (1.2, 0.65, 0.0), (13.0, 0.65, 0.0)], dt=dt)
    clips = [c0, c1, c2, c3, c4]
    names = [
        "steps_updown",
        "gravel_ramp_9deg",
        "discrete_bumps",
        "double_oblique_curbs",
        "compound_waves_bumps",
    ]
    return clips, names


def compute_ref_acc(
    cmd_clip: _torch.Tensor,
    dt: float = CONTROL_DT,
    r_back: tuple[float, float, float] = DEFAULT_BACK_OFFSET,
) -> _torch.Tensor:
    """Compute heading-frame reference acceleration (ax_ref, ay_ref, 0) at the arm mount `r_back`."""
    if torch is None:
        raise ImportError("PyTorch is required for compute_ref_acc().")
    vx = cmd_clip[:, 0]
    vy = cmd_clip[:, 1]
    wz = cmd_clip[:, 2]
    dvx = torch.zeros_like(vx)
    dvy = torch.zeros_like(vy)
    dwz = torch.zeros_like(wz)
    if cmd_clip.shape[0] > 1:
        dvx[1:] = (vx[1:] - vx[:-1]) / dt
        dvy[1:] = (vy[1:] - vy[:-1]) / dt
        dwz[1:] = (wz[1:] - wz[:-1]) / dt
    # Clamp rare step impulses so reference acceleration stays physically realizable for 82 kg B2-W
    dvx = dvx.clamp(-3.0, 3.0)
    dvy = dvy.clamp(-2.0, 2.0)
    dwz = dwz.clamp(-4.0, 4.0)
    r_x = float(r_back[0])
    ax_ref = dvx - vy * wz - (wz ** 2) * r_x
    ay_ref = dvy + vx * wz + dwz * r_x
    az_ref = torch.zeros_like(vx)
    return torch.stack((ax_ref, ay_ref, az_ref), dim=-1)


class CommandLib:
    """Vectorized command clip library with 1 s bins and K-frame lookahead goals."""

    def __init__(
        self,
        cmd: _torch.Tensor,
        clip_lens: Sequence[int],
        device: str = "cpu",
        names: list[str] | None = None,
        dt: float = CONTROL_DT,
    ):
        if torch is None:
            raise ImportError("PyTorch is required to instantiate CommandLib.")
        assert cmd.dim() == 2 and cmd.shape[1] == CMD_DIM
        self.device = device
        self.dt = float(dt)
        self.cmd = cmd.to(device=device, dtype=torch.float32)

        lens = [int(x) for x in clip_lens]
        self.clip_len = torch.tensor(lens, dtype=torch.long, device=device)
        starts = torch.cumsum(torch.tensor([0] + lens[:-1], dtype=torch.long), 0)
        self.clip_start = starts.to(device)
        self.clip_end = self.clip_start + self.clip_len - 1
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).to(device)
        self.names = names or [f"clip{i:03d}" for i in range(len(lens))]

        # Compute physically consistent heading-frame reference acceleration per clip
        acc_parts = []
        off = 0
        for n in lens:
            acc_parts.append(compute_ref_acc(self.cmd[off : off + n], dt=self.dt))
            off += n
        self.acc_ref = torch.cat(acc_parts, dim=0)

        # 1 s bins for adaptive reset sampling
        bin_clip, bin_start = [], []
        for c, n in enumerate(lens):
            for b in range(int((n + BIN_FRAMES - 1) // BIN_FRAMES)):
                bin_clip.append(c)
                bin_start.append(int(self.clip_start[c]) + b * BIN_FRAMES)
        self.bin_clip = torch.tensor(bin_clip, dtype=torch.long, device=device)
        self.bin_start = torch.tensor(bin_start, dtype=torch.long, device=device)
        self.num_bins = len(bin_start)
        self.frame_bin = torch.zeros(self.num_frames, dtype=torch.long, device=device)
        for b in range(self.num_bins):
            c, s = bin_clip[b], bin_start[b]
            e = min(s + BIN_FRAMES, int(self.clip_end[c]) + 1)
            self.frame_bin[s:e] = b

        # Specialized bin pools for terrain-aware command matching (flat -> pivot, high_thresholds -> cruise)
        p_bins = [b for b, c in enumerate(bin_clip) if self.names[c].startswith("pivot")]
        c_bins = [b for b, c in enumerate(bin_clip) if self.names[c].startswith("cruise")]
        self.pivot_bins = torch.tensor(p_bins, dtype=torch.long, device=device)
        self.cruise_bins = torch.tensor(c_bins, dtype=torch.long, device=device)

    @staticmethod
    def random(
        device: str = "cpu",
        num_clips: int = 128,
        clip_frames: int = 1500,
        seg_frames: tuple[int, int] = (150, 350),
        ramp_frames: tuple[int, int] = (35, 95),
        lin_vel_x: tuple[float, float] = (-1.0, 1.2),
        lin_vel_y: tuple[float, float] = (0.0, 0.0),
        ang_vel_z: tuple[float, float] = (-1.2, 1.2),
        height: tuple[float, float] = (0.52, 0.58),
        standing_prob: float = 0.12,
        sine_clip_prob: float = 0.22,
        sharp_step_prob: float = 0.12,
        seed: int = 0,
        dt: float = CONTROL_DT,
    ) -> "CommandLib":
        """Generate diverse smooth ramps, sine waves, sustained pivots, and steady cruise clips for B2-W."""
        if torch is None:
            raise ImportError("PyTorch is required for CommandLib.random().")
        g = torch.Generator(device="cpu").manual_seed(seed)

        def randu(lo: float, hi: float) -> float:
            return float(lo + (hi - lo) * torch.rand(1, generator=g).item())

        rows, lens, names = [], [], []
        h_mid = 0.5 * (height[0] + height[1])
        n_pivot_clips = max(4, int(round(0.16 * num_clips)))
        n_cruise_clips = max(4, int(round(0.18 * num_clips)))

        for c in range(num_clips):
            block = torch.zeros(clip_frames, CMD_DIM, dtype=torch.float32)
            if c < n_pivot_clips:
                # Dedicated in-place pivot clips (sustained single-direction 360-deg & reversing pivots)
                prev = torch.tensor([0.0, 0.0, 0.0, h_mid], dtype=torch.float32)
                t = 0
                wz_lo = max(-1.0, float(ang_vel_z[0]))
                wz_hi = min(1.0, float(ang_vel_z[1]))
                while t < clip_frames:
                    n = int(torch.randint(250, 500, (1,), generator=g).item())
                    n = min(n, clip_frames - t)
                    if torch.rand(1, generator=g).item() < 0.18:
                        tgt = torch.tensor([0.0, 0.0, 0.0, randu(*height)], dtype=torch.float32)
                    else:
                        sign = 1.0 if torch.rand(1, generator=g).item() < 0.5 else -1.0
                        mag = randu(0.45, min(0.95, max(abs(wz_lo), abs(wz_hi))))
                        tgt = torch.tensor([0.0, 0.0, sign * mag, randu(*height)], dtype=torch.float32)
                    rn = min(int(torch.randint(25, 55, (1,), generator=g).item()), n)
                    if rn > 1:
                        alpha = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, rn)))
                        block[t : t + rn] = prev.unsqueeze(0) + alpha.unsqueeze(-1) * (tgt - prev).unsqueeze(0)
                    if rn < n:
                        block[t + rn : t + n] = tgt
                    prev = tgt
                    t += n
                names.append(f"pivot{c:03d}")
            elif c < n_pivot_clips + n_cruise_clips:
                # Dedicated steady/varying straight cruise clips (0.35-0.75 m/s) for high-threshold crossing
                prev = torch.tensor([0.0, 0.0, 0.0, h_mid], dtype=torch.float32)
                t = 0
                while t < clip_frames:
                    n = int(torch.randint(220, 450, (1,), generator=g).item())
                    n = min(n, clip_frames - t)
                    vx_mag = randu(0.35, min(0.78, float(lin_vel_x[1])))
                    if torch.rand(1, generator=g).item() < 0.15:
                        vx_mag = -randu(0.35, min(0.65, abs(float(lin_vel_x[0]))))
                    wz_small = randu(-0.12, 0.12) if torch.rand(1, generator=g).item() < 0.3 else 0.0
                    tgt = torch.tensor([vx_mag, 0.0, wz_small, randu(*height)], dtype=torch.float32)
                    rn = min(int(torch.randint(30, 70, (1,), generator=g).item()), n)
                    if rn > 1:
                        alpha = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, rn)))
                        block[t : t + rn] = prev.unsqueeze(0) + alpha.unsqueeze(-1) * (tgt - prev).unsqueeze(0)
                    if rn < n:
                        block[t + rn : t + n] = tgt
                    prev = tgt
                    t += n
                names.append(f"cruise{c:03d}")
            elif torch.rand(1, generator=g).item() < sine_clip_prob:
                t_sec = torch.arange(clip_frames, dtype=torch.float32) * dt
                amp_vx = randu(0.25, max(abs(lin_vel_x[0]), abs(lin_vel_x[1])))
                bias_vx = randu(-0.2, 0.3)
                freq_vx = randu(0.10, 0.28)
                phase_vx = randu(0.0, 2.0 * math.pi)
                vx = (bias_vx + amp_vx * torch.sin(2.0 * math.pi * freq_vx * t_sec + phase_vx)).clamp(*lin_vel_x)

                amp_wz = randu(0.0, max(abs(ang_vel_z[0]), abs(ang_vel_z[1])))
                freq_wz = randu(0.08, 0.25)
                phase_wz = randu(0.0, 2.0 * math.pi)
                wz = (amp_wz * torch.sin(2.0 * math.pi * freq_wz * t_sec + phase_wz)).clamp(*ang_vel_z)

                env_n = min(35, clip_frames)
                env = torch.ones(clip_frames)
                env[:env_n] = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, env_n)))
                block[:, 0] = vx * env
                block[:, 1] = 0.0
                block[:, 2] = wz * env
                block[:, 3] = randu(*height)
                names.append(f"sine{c:03d}")
            else:
                prev = torch.tensor([0.0, 0.0, 0.0, h_mid], dtype=torch.float32)
                t = 0
                while t < clip_frames:
                    n = int(torch.randint(seg_frames[0], seg_frames[1] + 1, (1,), generator=g).item())
                    n = min(n, clip_frames - t)
                    if torch.rand(1, generator=g).item() < standing_prob:
                        tgt = torch.tensor([0.0, 0.0, 0.0, randu(*height)], dtype=torch.float32)
                    else:
                        mode = torch.rand(1, generator=g).item()
                        if mode < 0.36:
                            # Steady/varying straight cruise (emphasizes threshold & gravel stability)
                            tgt = torch.tensor([randu(*lin_vel_x), 0.0, 0.0, randu(*height)], dtype=torch.float32)
                        elif mode < 0.58:
                            # Pure in-place pivot turn (~22% -> trains gentle diagonal stepping & transitions)
                            wz_lo = max(-1.0, float(ang_vel_z[0]))
                            wz_hi = min(1.0, float(ang_vel_z[1]))
                            tgt = torch.tensor([0.0, 0.0, randu(wz_lo, wz_hi), randu(*height)], dtype=torch.float32)
                        elif mode < 0.76:
                            # Turning arc
                            tgt = torch.tensor(
                                [randu(-0.2, 0.65), 0.0, randu(*ang_vel_z), randu(*height)],
                                dtype=torch.float32,
                            )
                        else:
                            # Combined cruise + steering
                            tgt = torch.tensor(
                                [randu(*lin_vel_x), randu(*lin_vel_y), randu(*ang_vel_z), randu(*height)],
                                dtype=torch.float32,
                            )

                    if torch.rand(1, generator=g).item() < sharp_step_prob:
                        # Brisk 0.35 s ramp for braking/acceleration pitch suppression
                        rn = min(18, n)
                    else:
                        rn = min(int(torch.randint(ramp_frames[0], ramp_frames[1] + 1, (1,), generator=g).item()), n)

                    if rn > 1:
                        alpha = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, rn)))
                        block[t : t + rn] = prev.unsqueeze(0) + alpha.unsqueeze(-1) * (tgt - prev).unsqueeze(0)
                    if rn < n:
                        block[t + rn : t + n] = tgt
                    prev = tgt
                    t += n
                names.append(f"ramp{c:03d}")

            rows.append(block)
            lens.append(clip_frames)

        return CommandLib(torch.cat(rows, dim=0), lens, device=device, names=names, dt=dt)

    @staticmethod
    def _from_np_suite(
        clips_np: list[np.ndarray],
        names: list[str],
        device: str,
        dt: float,
    ) -> "CommandLib":
        if torch is None:
            raise ImportError("PyTorch is required to build a CommandLib.")
        cat = torch.from_numpy(np.concatenate(clips_np, axis=0).astype(np.float32))
        lens = [int(c.shape[0]) for c in clips_np]
        return CommandLib(cat, lens, device=device, names=names, dt=dt)

    @staticmethod
    def eval_suite_b2w(
        device: str = "cpu",
        z_stand: float = Z_STAND_DEFAULT,
        dt: float = CONTROL_DT,
    ) -> "CommandLib":
        """Deterministic 7-lane B2-W evaluation suite matching `eval_b2w` terrain."""
        clips, names = make_eval_suite_b2w_np(z_stand=z_stand, dt=dt)
        return CommandLib._from_np_suite(clips, names, device=device, dt=dt)

    @staticmethod
    def eval_suite_flat(
        device: str = "cpu",
        z_stand: float = Z_STAND_DEFAULT,
        dt: float = CONTROL_DT,
    ) -> "CommandLib":
        """Deterministic 5-scenario flat-ground B2-W regression suite."""
        clips, names = make_eval_suite_flat_np(z_stand=z_stand, dt=dt)
        return CommandLib._from_np_suite(clips, names, device=device, dt=dt)

    @staticmethod
    def eval_suite_playground(
        device: str = "cpu",
        z_stand: float = Z_STAND_DEFAULT,
        dt: float = CONTROL_DT,
    ) -> "CommandLib":
        """Deterministic 5-lane diversity validation suite matching `playground_diversity` terrain."""
        clips, names = make_eval_suite_playground_np(z_stand=z_stand, dt=dt)
        return CommandLib._from_np_suite(clips, names, device=device, dt=dt)

    def cmd_at(self, f: _torch.Tensor) -> _torch.Tensor:
        return self.cmd[f]

    def acc_ref_at(self, f: _torch.Tensor) -> _torch.Tensor:
        return self.acc_ref[f]

    def future_frames(self, f: _torch.Tensor, K: int) -> _torch.Tensor:
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f: _torch.Tensor, K: int) -> _torch.Tensor:
        """Lookahead command tensor (B, K * 4)."""
        fut = self.future_frames(f, K)
        return self.cmd[fut].reshape(f.shape[0], -1)
