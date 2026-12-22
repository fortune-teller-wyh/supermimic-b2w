# SPDX-License-Identifier: MIT
"""Standalone MuJoCo + ONNX Runtime Sim2Sim verifier for SuperMimic Unitree B2-W.

Zero PyTorch and zero Isaac Sim dependencies: uses only `mujoco`, `onnxruntime`,
`numpy`, `scipy`, `matplotlib`, `PIL`, and `imageio`.

Exports:
  - `OnnxPolicyRunner`: hardware-ready, simulator-agnostic 50 Hz ONNX controller
    supporting both LiDAR elevation-scan policies (`scan_dim > 0`, default 91) and
    blind policies (`scan_dim == 0`), designed for direct reuse on the real Unitree
    B2-W onboard Jetson Orin NX / Unitree SDK2 loop.
  - `LidarElevationSim` & `LidarSimCfg`: realistic heading-frame 3D LiDAR + dual-D435i
    elevation-map simulator (localization drift, yaw misalignment, z-bias, spatial blur,
    Gaussian noise, outlier spikes, blind-spot dropout, low-rate ZOH refresh, delay buffer).
  - `B2WMuJoCoEnv`: 400 Hz physics-aligned MuJoCo simulator (8 substeps per 50 Hz control
    tick, official B2-W DCMotor torque-speed envelope, automatic primitive MJCF fallback,
    exact 1:1 `<hfield>` parity for `eval_b2w`, `flat`, and `playground_diversity`).
  - 14-condition cross-engine Sim2Sim stress & diversity benchmark (`--mode full_bench`),
    single-suite evaluation (`--mode single`), and live 3D viewer (`--mode viewer`).
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .motion_metrics import motion_metrics, wheel_alignment
    from .pivot_control import PIVOTS, PivotControl, WheelAlignment, pivot_checks
else:
    from motion_metrics import motion_metrics, wheel_alignment
    from pivot_control import PIVOTS, PivotControl, WheelAlignment, pivot_checks

try:
    import mujoco
except ImportError:  # pragma: no cover - allow pure-NumPy terrain/LiDAR parity tests without MuJoCo
    mujoco = None  # type: ignore[assignment]

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - allow pure-NumPy terrain/LiDAR parity tests without ONNX Runtime
    ort = None  # type: ignore[assignment]

REPO = Path(__file__).resolve().parents[1]
DEFAULT_XML = REPO / "assets" / "b2w_mjcf" / "b2w.xml"
PRIMITIVE_XML = REPO / "assets" / "b2w_mjcf" / "b2w_primitive.xml"

CONTROL_DT = 0.02   # 50 Hz policy control
SIM_DT = 0.0025     # 400 Hz MuJoCo physics (8 substeps / 20 ms -> exact 2.5/5/10/15/20 ms latency)
SUBSTEPS = int(round(CONTROL_DT / SIM_DT))  # 8

# Official Unitree B2-W URDF constants (1:1 with supermimic_b2w/spec.py & b2w.xml)
VEL_LIMIT_BY_TYPE: dict[str, float] = {"hip": 23.0, "thigh": 23.0, "calf": 14.0}
EFFORT_LIMIT_BY_TYPE: dict[str, float] = {"hip": 200.0, "thigh": 200.0, "calf": 320.0}
DEFAULT_JOINT_POS_BY_TYPE: dict[str, float] = {"hip": 0.0, "thigh": 0.88, "calf": -1.66, "foot": 0.0}
DEFAULT_BACK_OFFSET: tuple[float, float, float] = (0.1635, 0.0, 0.1198)  # Future Kinova Gen3 mount
Z_STAND_DEFAULT: float = 0.55
Z_RESET_DEFAULT: float = 0.595
TERM_HEIGHT_DEFAULT: float = 0.30
PIVOT_STEP_FREQ: float = 1.6
PIVOT_STEP_HEIGHT: float = 0.055


def compute_pivot_gate(vx_cmd: float, wz_cmd: float) -> float:
    """Smooth gate in [0, 1] matching `supermimic_b2w.spec.compute_pivot_gate`."""
    g_w = min(1.0, max(0.0, (abs(float(wz_cmd)) - 0.15) / (0.35 - 0.15)))
    g_v = min(1.0, max(0.0, (0.25 - abs(float(vx_cmd))) / (0.25 - 0.08)))
    return float(g_w * g_v)

# B2-W heading-frame elevation scan grid (13x7 = 91 points, 1:1 with supermimic_b2w/terrain.py)
SCAN_X_OFFSETS: tuple[float, ...] = (
    -0.72, -0.48, -0.30, -0.12, 0.04, 0.18, 0.30, 0.42, 0.54, 0.68, 0.84, 1.04, 1.30,
)
SCAN_Y_OFFSETS: tuple[float, ...] = (-0.64, -0.44, -0.24, 0.00, 0.24, 0.44, 0.64)
TERRAIN_DIM: int = len(SCAN_X_OFFSETS) * len(SCAN_Y_OFFSETS)  # 91
SCAN_CLIP: float = 0.50
SIGMA_SMOOTH_DEFAULT: float = 0.95

# 9-point footprint around B2-W base center (+/-0.42, +/-0.32 m) matching supermimic_b2w/terrain.py
_FOOTPRINT_OFFSETS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (-0.42, -0.32), (-0.42, 0.0), (-0.42, 0.32),
    (0.0, -0.32), (0.0, 0.32),
    (0.42, -0.32), (0.42, 0.0), (0.42, 0.32),
)


# ---------------------------------------------------------------------------
# 1. Hardware-ready standalone ONNX policy runner (simulator-agnostic)
# ---------------------------------------------------------------------------
class OnnxPolicyRunner:
    """Pure NumPy + ONNX Runtime policy wrapper matching SuperMimic B2-W training contract.

    Supports both LiDAR height-scan policies (`scan_dim > 0`, default 91) and blind policies
    (`scan_dim == 0`). Designed to drop directly into an onboard Jetson Orin NX / Unitree SDK2 loop.
    """

    def __init__(self, onnx_path: str | Path, meta_path: str | Path | None = None, *, wheel_align: bool = False):
        if ort is None:
            raise ImportError("onnxruntime is required for OnnxPolicyRunner (pip install onnxruntime).")
        self.onnx_path = Path(onnx_path)
        self.meta_path = Path(meta_path) if meta_path else self.onnx_path.with_suffix(".json")
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Deployment metadata JSON not found: {self.meta_path}")
        self.meta: dict[str, Any] = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.spec: dict[str, Any] = dict(self.meta.get("spec", {}))

        self.obs_dim = int(self.meta["obs_dim"])
        self.goal_dim = int(self.meta["goal_dim"])
        self.K = int(self.meta["goal_frames"])
        self.cmd_dim = int(self.meta.get("cmd_dim", 4))
        self.H = int(self.meta["hist"])
        self.act_dim = int(self.meta["act_dim"])
        self.z_stand = float(self.meta.get("z_stand", self.spec.get("z_stand_default", Z_STAND_DEFAULT)))
        self.z_reset = float(self.meta.get("z_reset", self.spec.get("z_reset_default", Z_RESET_DEFAULT)))
        self.action_clip = float(self.spec.get("action_clip", 3.0))

        # LiDAR height-scan configuration (supports both scan_dim > 0 and blind scan_dim == 0)
        self.scan_dim = int(self.meta.get("scan_dim", 0))
        self.scan_x_offsets = tuple(float(x) for x in self.meta.get("scan_x_offsets", SCAN_X_OFFSETS))
        self.scan_y_offsets = tuple(float(y) for y in self.meta.get("scan_y_offsets", SCAN_Y_OFFSETS))
        self.scan_clip = float(self.meta.get("scan_clip", SCAN_CLIP))
        self.scan_nx = len(self.scan_x_offsets)
        self.scan_ny = len(self.scan_y_offsets)
        if self.scan_dim > 0:
            if self.scan_nx * self.scan_ny != self.scan_dim:
                raise ValueError(
                    f"Metadata scan_dim={self.scan_dim} does not match "
                    f"len(scan_x_offsets)*len(scan_y_offsets)={self.scan_nx}*{self.scan_ny}"
                )
            gx, gy = np.meshgrid(
                np.asarray(self.scan_x_offsets, dtype=np.float32),
                np.asarray(self.scan_y_offsets, dtype=np.float32),
                indexing="ij",
            )
            self.scan_offsets = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1).astype(np.float32)
        else:
            self.scan_offsets = np.zeros((0, 2), dtype=np.float32)

        self.joint_names: list[str] = list(self.spec["joint_names"])
        self.leg_idx: list[int] = [int(i) for i in self.spec["leg_idx"]]
        self.wheel_idx: list[int] = [int(i) for i in self.spec["wheel_idx"]]
        self.leg_names: list[str] = [self.joint_names[i] for i in self.leg_idx]
        self.wheel_names: list[str] = [self.joint_names[i] for i in self.wheel_idx]

        raw_default_q = self.meta.get("default_q")
        if raw_default_q is None:
            raw_default_q = [
                DEFAULT_JOINT_POS_BY_TYPE["hip"]
                if "_hip_" in n
                else (
                    DEFAULT_JOINT_POS_BY_TYPE["thigh"]
                    if "_thigh_" in n
                    else (DEFAULT_JOINT_POS_BY_TYPE["calf"] if "_calf_" in n else DEFAULT_JOINT_POS_BY_TYPE["foot"])
                )
                for n in self.joint_names
            ]
        self.default_q = np.asarray(raw_default_q, dtype=np.float32)
        self.default_q_leg = self.default_q[self.leg_idx].copy()

        self.leg_action_scales = np.asarray(self.spec["leg_action_scales"], dtype=np.float32)
        self.leg_kp = np.asarray(self.spec["leg_kp"], dtype=np.float32)
        self.leg_kd = np.asarray(self.spec["leg_kd"], dtype=np.float32)
        self.leg_effort_limit = np.asarray(self.spec["leg_effort_limit"], dtype=np.float32)
        if "leg_vel_limit" in self.spec and len(self.spec["leg_vel_limit"]) == len(self.leg_names):
            self.leg_vel_limit = np.asarray(self.spec["leg_vel_limit"], dtype=np.float32)
        else:
            self.leg_vel_limit = np.asarray(
                [
                    VEL_LIMIT_BY_TYPE["calf"]
                    if "_calf_" in n
                    else (VEL_LIMIT_BY_TYPE["hip"] if "_hip_" in n else VEL_LIMIT_BY_TYPE["thigh"])
                    for n in self.leg_names
                ],
                dtype=np.float32,
            )

        self.hip_local_idx = np.asarray(self.spec["hip_local_idx"], dtype=np.int64)
        self.thigh_local_idx = np.asarray(self.spec["thigh_local_idx"], dtype=np.int64)
        self.calf_local_idx = np.asarray(self.spec["calf_local_idx"], dtype=np.int64)
        self.leg_triplets = [tuple(int(x) for x in t) for t in self.spec["leg_triplets"]]

        self.action_scale_wheel = float(self.spec.get("action_scale_wheel", 12.0))
        self.kd_wheel = float(self.spec.get("kd_wheel", 1.0))
        self.effort_limit_wheel = float(self.spec.get("effort_limit_wheel", 20.0))
        self.wheel_vel_limit = float(self.spec.get("wheel_vel_limit", 50.0))
        self.back_offset = np.asarray(self.spec.get("back_offset", DEFAULT_BACK_OFFSET), dtype=np.float64)
        self.sensor_extrinsics: dict[str, list[float]] = dict(self.spec.get("sensor_extrinsics", {}))

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self._input_names = [inp.name for inp in self.session.get_inputs()]
        self._expects_scan = "scan" in self._input_names
        if self.scan_dim > 0 and not self._expects_scan:
            raise ValueError(
                f"Metadata declares scan_dim={self.scan_dim}, but ONNX graph inputs are {self._input_names}"
            )
        if self.scan_dim == 0 and self._expects_scan:
            raise ValueError(
                f"ONNX graph expects 'scan' input, but metadata scan_dim=0 in {self.meta_path}"
            )

        self.obs_layout: list[str] = list(self.meta.get("obs_layout", []))
        self.use_gait_phase: bool = (self.obs_dim == 52) or ("gait_phase(2)" in self.obs_layout)
        self.pivot_step_freq: float = float(
            self.meta.get("pivot_step_freq", self.spec.get("pivot_step_freq", PIVOT_STEP_FREQ))
        )
        self.obs_hist = np.zeros((1, self.H, self.obs_dim), dtype=np.float32)
        self.a_prev = np.zeros(self.act_dim, dtype=np.float32)
        self.phi: float = 0.0
        if wheel_align and not self._expects_scan:
            raise ValueError("Wheel alignment requires a scan policy")
        self.alignment = WheelAlignment(self.leg_names, self.wheel_names, self.scan_ny) if wheel_align else None
        self.pivot: PivotControl | None = None
        self._initialized = False

    def reset(self) -> None:
        """Reset rolling observation history, previous action buffer, and gait phase clock."""
        self.obs_hist.fill(0.0)
        self.a_prev.fill(0.0)
        self.phi = 0.0
        self.pivot = None
        if self.alignment is not None:
            self.alignment.reset()
        self._initialized = False

    def start_pivot(self) -> None:
        """Enable pose feedback for this turn sequence. reset() restores the baseline."""
        self.pivot = PivotControl(self.leg_names, self.wheel_names, self.scan_ny, CONTROL_DT, self.pivot_step_freq)

    def build_obs(
        self,
        q_leg: np.ndarray,
        qd_leg: np.ndarray,
        qd_wheel: np.ndarray,
        w_b: np.ndarray,
        g_b: np.ndarray,
        gait_phase: np.ndarray | None = None,
    ) -> np.ndarray:
        """Assemble 50- or 52-dim B2-W proprioceptive observation vector matching training `obs_layout`."""
        parts = [
            (np.asarray(q_leg, dtype=np.float32) - self.default_q_leg),
            np.asarray(qd_leg, dtype=np.float32),
            np.asarray(qd_wheel, dtype=np.float32),
            np.asarray(w_b, dtype=np.float32),
            np.asarray(g_b, dtype=np.float32),
            self.a_prev.astype(np.float32),
        ]
        if self.use_gait_phase:
            gp = np.zeros(2, dtype=np.float32) if gait_phase is None else np.asarray(gait_phase, dtype=np.float32).reshape(2)
            parts.append(gp)
        return np.concatenate(parts, axis=0)

    def infer(
        self,
        q_leg: np.ndarray,
        qd_leg: np.ndarray,
        qd_wheel: np.ndarray,
        w_b: np.ndarray,
        g_b: np.ndarray,
        goal: np.ndarray,
        scan: np.ndarray | None = None,
        phase_commands: np.ndarray | None = None,
        heading: float | None = None,
        xy: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run one 50 Hz policy step.

        Args:
            q_leg: (12,) leg joint positions [rad] in `spec.leg_idx` order
            qd_leg: (12,) leg joint velocities [rad/s]
            qd_wheel: (4,) wheel angular velocities [rad/s]
            w_b: (3,) body-frame angular velocity [rad/s]
            g_b: (3,) body-frame projected unit gravity vector (upright = [0, 0, -1])
            goal: (K*4,) flattened lookahead command `[vx, vy, wz, h_cmd] * K`
            scan: optional (scan_dim,) heading-frame local elevation scan relative to base ground [m]
                  (defaults to zeros if omitted on flat ground)
            phase_commands: current and next command (2, 4) for Isaac-compatible gait timing
            heading: measured yaw in radians after start_pivot()
            xy: measured planar position in meters in the same frame as heading
        Returns:
            (a_clipped, q_leg_tgt, v_wheel_tgt)
        """
        goal_in = np.asarray(goal, dtype=np.float32).reshape(1, self.goal_dim)
        gait_phase = None
        if self.pivot is not None:
            if heading is None or xy is None or phase_commands is None:
                raise ValueError("Pivot control requires heading, xy and phase_commands")
            corrected, gait_phase = self.pivot.update(heading, float(phase_commands[0, 2]), goal_in.reshape(-1, 4), xy)
            goal_in = corrected.reshape(1, -1)
        elif self.use_gait_phase:
            current, following = phase_commands if phase_commands is not None else (goal_in[0], goal_in[0])
            pg = compute_pivot_gate(current[0], current[2])
            gait_phase = np.array([pg * math.sin(self.phi), pg * math.cos(self.phi)], dtype=np.float32)
            if compute_pivot_gate(following[0], following[2]) > 0.01:
                self.phi = (self.phi + 2.0 * math.pi * self.pivot_step_freq * CONTROL_DT) % (2.0 * math.pi)
            else:
                self.phi = 0.0

        obs = self.build_obs(q_leg, qd_leg, qd_wheel, w_b, g_b, gait_phase=gait_phase)
        if not self._initialized:
            self.obs_hist[0, :, :] = obs[None, :]
            self._initialized = True
        else:
            self.obs_hist[0, :-1, :] = self.obs_hist[0, 1:, :]
            self.obs_hist[0, -1, :] = obs

        feed: dict[str, np.ndarray] = {"obs_hist": self.obs_hist, "goal": goal_in}
        if self._expects_scan:
            if scan is None:
                scan_in = np.zeros((1, self.scan_dim), dtype=np.float32)
            else:
                scan_arr = np.asarray(scan, dtype=np.float32).reshape(-1)
                if scan_arr.size != self.scan_dim:
                    raise ValueError(f"Expected scan of size {self.scan_dim}, got {scan_arr.size}")
                scan_in = np.clip(scan_arr, -self.scan_clip, self.scan_clip).reshape(1, self.scan_dim)
            feed["scan"] = scan_in

        if self.pivot is not None:
            hist, target, grid = self.pivot.inputs(self.obs_hist, goal_in, feed.get("scan"))
            feed["obs_hist"], feed["goal"] = hist, target
            if grid is not None:
                feed["scan"] = grid
        a = self.session.run(["action"], feed)[0][0]
        if self.pivot is not None:
            a = self.pivot.action(a)
        elif self.alignment is not None and scan is not None:
            weight = self.alignment.weight(feed["scan"], goal_in)
            if weight > 0:
                h, g, z = self.alignment.inputs(self.obs_hist, goal_in, feed["scan"])
                mirrored = self.session.run(["action"], {"obs_hist": h, "goal": g, "scan": z})[0][0]
                a = a + weight * (self.alignment.action(mirrored) - a)
        a = np.clip(a, -self.action_clip, self.action_clip).astype(np.float32)
        if not np.isfinite(a).all():
            raise RuntimeError("Non-finite policy action in ONNX inference")
        self.a_prev = a.copy()

        q_leg_tgt = self.default_q_leg + self.leg_action_scales * a[: len(self.leg_idx)]
        v_wheel_tgt = np.clip(
            self.action_scale_wheel * a[len(self.leg_idx) :],
            -self.wheel_vel_limit,
            self.wheel_vel_limit,
        )
        return a, q_leg_tgt, v_wheel_tgt

    def compute_torques(
        self,
        q_leg: np.ndarray,
        qd_leg: np.ndarray,
        qd_wheel: np.ndarray,
        action: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute B2-W DCMotor torque-speed-limited leg & wheel torques for a given action."""
        nl = len(self.leg_idx)
        q_tgt = self.default_q_leg + self.leg_action_scales * action[:nl]
        v_tgt = np.clip(self.action_scale_wheel * action[nl:], -self.wheel_vel_limit, self.wheel_vel_limit)

        tau_raw = self.leg_kp * (q_tgt - q_leg) - self.leg_kd * qd_leg
        eff = self.leg_effort_limit
        vlim = self.leg_vel_limit
        tau_hi = np.clip(eff * (1.0 - qd_leg / vlim), 0.0, eff)
        tau_lo = np.clip(-eff * (1.0 + qd_leg / vlim), -eff, 0.0)
        tau_leg = np.clip(tau_raw, tau_lo, tau_hi)
        tau_whl = np.clip(
            self.kd_wheel * (v_tgt - qd_wheel),
            -self.effort_limit_wheel,
            self.effort_limit_wheel,
        )
        return tau_leg, tau_whl


# ---------------------------------------------------------------------------
# 2. Pure-NumPy terrain, LiDAR elevation simulator & command suites
#    (1:1 bit-identical to supermimic_b2w/terrain.py & supermimic_b2w/command.py)
# ---------------------------------------------------------------------------
def _smoothstep_cos(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return (0.5 * (1.0 - np.cos(math.pi * u))).astype(np.float32)


def _raised_cosine_bumps(
    coord: np.ndarray,
    centers: np.ndarray,
    height: float,
    half_width: float,
) -> np.ndarray:
    out = np.zeros_like(coord, dtype=np.float32)
    for c in centers:
        d = np.abs(coord - float(c))
        m = d < half_width
        out[m] = np.maximum(out[m], 0.5 * height * (1.0 + np.cos(math.pi * d[m] / half_width)))
    return out


def _trapezoid_thresholds(
    coord: np.ndarray,
    centers: list[float] | np.ndarray,
    heights: list[float] | np.ndarray | float,
    top_width: float = 0.25,
    bevel: float = 0.06,
) -> np.ndarray:
    out = np.zeros_like(coord, dtype=np.float32)
    ht = 0.5 * float(top_width)
    bv = max(float(bevel), 1e-4)
    if np.ndim(heights) == 0:
        h_list = [float(heights)] * len(centers)
    else:
        h_list = [float(h) for h in heights]
    for c, h in zip(centers, h_list):
        d = np.abs(coord - float(c))
        prof = np.clip(1.0 - np.maximum(d - ht, 0.0) / bv, 0.0, 1.0) * h
        out = np.maximum(out, prof.astype(np.float32))
    return out


def _box_plateau(
    xx: np.ndarray,
    yy: np.ndarray,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    height: float,
    bevel: float = 0.06,
) -> np.ndarray:
    bv = max(float(bevel), 1e-4)
    wx = np.clip(np.minimum((xx - x0) / bv, (x1 - xx) / bv), 0.0, 1.0)
    wy = np.clip(np.minimum((yy - y0) / bv, (y1 - yy) / bv), 0.0, 1.0)
    return (float(height) * np.minimum(wx, wy)).astype(np.float32)


@dataclass
class NumpyTerrain:
    z: np.ndarray          # (ny, nx) float32
    z_smooth: np.ndarray   # (ny, nx) float32 Gaussian low-pass (sigma=1.10 m)
    x_min: float
    y_min: float
    res: float
    eval_lanes: list[tuple[str, tuple[float, float]]]
    name: str
    sigma_smooth: float = SIGMA_SMOOTH_DEFAULT

    @property
    def ny(self) -> int:
        return int(self.z.shape[0])

    @property
    def nx(self) -> int:
        return int(self.z.shape[1])

    @property
    def x_max(self) -> float:
        return self.x_min + (self.nx - 1) * self.res

    @property
    def y_max(self) -> float:
        return self.y_min + (self.ny - 1) * self.res

    def height_batch(self, xy: np.ndarray) -> np.ndarray:
        """Vectorized exact barycentric height on triangle split (i00,i10,i11) & (i00,i11,i01)."""
        xy_arr = np.asarray(xy, dtype=np.float64)
        fx = np.clip((xy_arr[..., 0] - self.x_min) / self.res, 0.0, float(self.nx - 1) - 1e-4)
        fy = np.clip((xy_arr[..., 1] - self.y_min) / self.res, 0.0, float(self.ny - 1) - 1e-4)
        ix = np.floor(fx).astype(np.int64)
        iy = np.floor(fy).astype(np.int64)
        ux = fx - ix
        uy = fy - iy
        z00 = self.z[iy, ix]
        z10 = self.z[iy, ix + 1]
        z01 = self.z[iy + 1, ix]
        z11 = self.z[iy + 1, ix + 1]
        z_lo = z00 + ux * (z10 - z00) + uy * (z11 - z10)
        z_hi = z00 + ux * (z11 - z01) + uy * (z01 - z00)
        return np.where(ux >= uy, z_lo, z_hi).astype(np.float32)

    def height(self, x: float, y: float) -> float:
        fx = float(np.clip((x - self.x_min) / self.res, 0.0, float(self.nx - 1) - 1e-4))
        fy = float(np.clip((y - self.y_min) / self.res, 0.0, float(self.ny - 1) - 1e-4))
        ix = int(math.floor(fx))
        iy = int(math.floor(fy))
        ux = fx - ix
        uy = fy - iy
        z00 = float(self.z[iy, ix])
        z10 = float(self.z[iy, ix + 1])
        z01 = float(self.z[iy + 1, ix])
        z11 = float(self.z[iy + 1, ix + 1])
        if ux >= uy:
            return z00 + ux * (z10 - z00) + uy * (z11 - z10)
        return z00 + ux * (z11 - z01) + uy * (z01 - z00)

    def smooth_height(self, x: float, y: float) -> float:
        """Bilinear interpolation of low-pass filtered heightfield (matches HeightfieldTerrain.smooth_height)."""
        fx = float(np.clip((x - self.x_min) / self.res, 0.0, float(self.nx - 1) - 1e-4))
        fy = float(np.clip((y - self.y_min) / self.res, 0.0, float(self.ny - 1) - 1e-4))
        ix = int(math.floor(fx))
        iy = int(math.floor(fy))
        ux = fx - ix
        uy = fy - iy
        z00 = float(self.z_smooth[iy, ix])
        z10 = float(self.z_smooth[iy, ix + 1])
        z01 = float(self.z_smooth[iy + 1, ix])
        z11 = float(self.z_smooth[iy + 1, ix + 1])
        return (1.0 - ux) * (1.0 - uy) * z00 + ux * (1.0 - uy) * z10 + (1.0 - ux) * uy * z01 + ux * uy * z11

    def max_footprint_height(self, x: float, y: float) -> float:
        pts = np.asarray(_FOOTPRINT_OFFSETS, dtype=np.float64) + np.array([x, y], dtype=np.float64)
        return float(self.height_batch(pts).max())

    def make_texture_rgb(self) -> np.ndarray:
        """High-contrast topographic RGB image (ny, nx, 3) uint8 calibrated for MuJoCo OpenGL."""
        xs = self.x_min + np.arange(self.nx, dtype=np.float32) * self.res
        ys = self.y_min + np.arange(self.ny, dtype=np.float32) * self.res
        xx, yy = np.meshgrid(xs, ys, indexing="xy")

        z_scale = max(float(np.abs(self.z).max()), 0.06)
        t = np.clip(self.z / z_scale, -1.0, 1.0)
        c_low = np.array([58.0, 108.0, 168.0], dtype=np.float32)   # cool steel-blue troughs
        c_mid = np.array([112.0, 120.0, 132.0], dtype=np.float32)  # matte slate flat ground
        c_hi = np.array([224.0, 134.0, 62.0], dtype=np.float32)    # warm terracotta crests/thresholds
        rgb = np.where(
            t[..., None] >= 0.0,
            c_mid + t[..., None] * (c_hi - c_mid),
            c_mid + (-t[..., None]) * (c_low - c_mid),
        )
        contour_step = 0.02
        z_mod = np.abs(((self.z + 0.5 * contour_step) % contour_step) - 0.5 * contour_step)
        on_contour = (np.abs(self.z) > 0.005) & (z_mod < 0.0022)
        rgb[on_contour] *= 0.78

        minor_half = max(0.55 * self.res, 0.020)
        major_half = max(0.75 * self.res, 0.030)
        on_minor = (np.abs((xx * 2.0) - np.round(xx * 2.0)) * 0.5 < minor_half) | (
            np.abs((yy * 2.0) - np.round(yy * 2.0)) * 0.5 < minor_half
        )
        on_major = (np.abs(xx - np.round(xx)) < major_half) | (np.abs(yy - np.round(yy)) < major_half)
        rgb[on_minor] *= 0.80
        rgb[on_major] *= 0.58
        # MuJoCo 2D textures map image row 0 to top (v=1, y=+y_max), so flip vertically!
        return np.flipud(np.clip(rgb, 0, 255).astype(np.uint8))


def build_eval_b2w_numpy(
    scale: float = 1.0,
    res: float = 0.03,
    sigma_smooth: float = SIGMA_SMOOTH_DEFAULT,
) -> NumpyTerrain:
    """Deterministic 5-lane Stage 1 V3 B2-W evaluation terrain matching `supermimic_b2w/terrain.py:make_eval_b2w_grid`."""
    x_min, x_max = -4.0, 14.0
    y_min, y_max = -16.0, 16.0
    nx = int(round((x_max - x_min) / res)) + 1
    ny = int(round((y_max - y_min) / res)) + 1
    xs = x_min + np.arange(nx, dtype=np.float32) * res
    ys = y_min + np.arange(ny, dtype=np.float32) * res
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    z = np.zeros((ny, nx), dtype=np.float32)

    def lane_mask(y_center: float, half_w: float = 2.4, fade: float = 0.5) -> np.ndarray:
        return _smoothstep_cos((half_w + fade - np.abs(yy - y_center)) / fade)

    # Lane 0 (y = -12.0): flat_fwd_bwd (z = 0)

    # Lane 1 (y = -6.0): low_threshold (5.0, 5.5, 6.0 cm @ x=2.2, 4.4, 6.6 m, top=0.22 m, bevel=0.05 m)
    z1 = _trapezoid_thresholds(
        xx, centers=[2.2, 4.4, 6.6], heights=[0.050, 0.055, 0.060], top_width=0.22, bevel=0.05
    )
    z += lane_mask(-6.0) * z1

    # Lane 2 (y = 0.0): high_threshold (2 steep 14.0 cm thresholds @ x=2.2, 5.0 m, top=0.30 m, bevel=0.025 m)
    z2 = _trapezoid_thresholds(
        xx, centers=[2.2, 5.0], heights=[0.140, 0.140], top_width=0.30, bevel=0.025
    )
    z += lane_mask(0.0) * z2

    # Lane 3 (y = +6.0): asym_gravel (8 cm alternating L/R split-level shelves + 2.8 cm gravel, seed=202603)
    lat_s = (2.0 * _smoothstep_cos((yy - (6.0 - 0.15)) / 0.30) - 1.0).astype(np.float32)
    seg_a = _smoothstep_cos((xx - 1.05) / 0.30) * _smoothstep_cos((4.35 - xx) / 0.30)
    seg_b = _smoothstep_cos((xx - 4.45) / 0.30) * _smoothstep_cos((8.15 - xx) / 0.30)
    z3_split = (0.040 * lat_s * (seg_a - seg_b)).astype(np.float32)
    rng3 = np.random.default_rng(202603)
    raw3 = rng3.standard_normal((ny, nx)).astype(np.float32)
    sm3 = scipy.ndimage.gaussian_filter(raw3, sigma=0.20 / res, mode="reflect")
    sm3 = np.clip((sm3 / (2.2 * max(float(sm3.std()), 1e-6))) * 0.028, -0.040, 0.040).astype(np.float32)
    ramp3 = _smoothstep_cos((xx - 0.8) / 0.4)
    z += lane_mask(6.0) * (z3_split + sm3 * ramp3)

    # Lane 4 (y = +12.0): pivot_360 (z = 0)

    z *= float(scale)
    if sigma_smooth > 0.0 and float(np.ptp(z)) > 0.0:
        z_smooth = scipy.ndimage.gaussian_filter(z, sigma=sigma_smooth / res, mode="nearest").astype(np.float32)
    else:
        z_smooth = z.copy()

    eval_lanes = [
        ("flat_fwd_bwd", (0.0, -12.0)),
        ("low_threshold", (0.0, -6.0)),
        ("high_threshold", (0.0, 0.0)),
        ("asym_gravel", (0.0, 6.0)),
        ("pivot_360", (0.0, 12.0)),
    ]
    return NumpyTerrain(
        z=z,
        z_smooth=z_smooth,
        x_min=x_min,
        y_min=y_min,
        res=float(res),
        eval_lanes=eval_lanes,
        name=f"eval_b2w(s={scale:.2f})",
        sigma_smooth=float(sigma_smooth),
    )


def build_playground_diversity_numpy(
    scale: float = 1.0,
    res: float = 0.03,
    sigma_smooth: float = SIGMA_SMOOTH_DEFAULT,
) -> NumpyTerrain:
    """5-lane MuJoCo-Playground-inspired diversity terrain matching `supermimic_b2w/terrain.py`."""
    x_min, x_max = -4.0, 16.0
    y_min, y_max = -16.0, 16.0
    nx = int(round((x_max - x_min) / res)) + 1
    ny = int(round((y_max - y_min) / res)) + 1
    xs = x_min + np.arange(nx, dtype=np.float32) * res
    ys = y_min + np.arange(ny, dtype=np.float32) * res
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    z = np.zeros((ny, nx), dtype=np.float32)

    def lane_mask(y_center: float, half_w: float = 2.4, fade: float = 0.5) -> np.ndarray:
        return _smoothstep_cos((half_w + fade - np.abs(yy - y_center)) / fade)

    # Lane 0 (y = -12.0): steps_updown
    s0a = _box_plateau(xx, yy, 1.8, 3.6, -14.8, -9.2, 0.060, bevel=0.06)
    s0b = _box_plateau(xx, yy, 3.6, 5.4, -14.8, -9.2, 0.090, bevel=0.06)
    s0c = _box_plateau(xx, yy, 6.2, 8.2, -14.8, -9.2, 0.075, bevel=0.06)
    z += lane_mask(-12.0) * np.maximum(np.maximum(s0a, s0b), s0c)

    # Lane 1 (y = -6.0): gravel_ramp_9deg (seed=202611)
    slope = math.tan(math.radians(9.0))
    ramp_up = np.clip((xx - 1.6) * slope, 0.0, 2.8 * slope)
    ramp_dn = np.clip((8.8 - xx) * slope, 0.0, 2.8 * slope)
    z1_base = np.minimum(ramp_up, ramp_dn).astype(np.float32)
    z1_base = scipy.ndimage.gaussian_filter(z1_base, sigma=0.12 / res, mode="nearest").astype(np.float32)
    rng1 = np.random.default_rng(202611)
    g1 = scipy.ndimage.gaussian_filter(
        rng1.standard_normal((ny, nx)).astype(np.float32), sigma=0.24 / res, mode="reflect"
    )
    g1 = np.clip((g1 / (2.2 * max(float(g1.std()), 1e-6))) * 0.025, -0.035, 0.035).astype(np.float32)
    z += lane_mask(-6.0) * (z1_base + g1 * _smoothstep_cos((xx - 1.0) / 0.6))

    # Lane 2 (y = 0.0): discrete_bumps
    z2 = np.zeros((ny, nx), dtype=np.float32)
    bump_specs = [
        (1.8, -0.28, 0.065, 0.34),
        (2.7, +0.28, 0.075, 0.34),
        (3.6, -0.25, 0.080, 0.35),
        (4.5, +0.25, 0.070, 0.34),
        (5.4, 0.00, 0.085, 0.40),
        (6.4, -0.30, 0.075, 0.34),
        (7.3, +0.30, 0.085, 0.34),
        (8.2, -0.22, 0.070, 0.34),
    ]
    for bx, by, bh, br in bump_specs:
        d = np.hypot(xx - bx, yy - by)
        m = d < br
        z2[m] = np.maximum(z2[m], (0.5 * bh * (1.0 + np.cos(math.pi * d[m] / br))).astype(np.float32))
    z += lane_mask(0.0) * z2

    # Lane 3 (y = +6.0): double_oblique_curbs
    c35, s35 = math.cos(math.radians(35.0)), math.sin(math.radians(35.0))
    p3a = (xx - 2.2) * c35 + (yy - 6.0) * s35
    p3b = (xx - 5.8) * c35 - (yy - 6.0) * s35
    z3a = _trapezoid_thresholds(p3a, centers=[0.0, 0.90], heights=[0.065, 0.070], top_width=0.22, bevel=0.055)
    z3b = _trapezoid_thresholds(p3b, centers=[0.0, 0.95], heights=[0.080, 0.075], top_width=0.22, bevel=0.055)
    z += lane_mask(6.0) * (np.maximum(z3a, z3b) * _smoothstep_cos((xx - 0.8) / 0.3))

    # Lane 4 (y = +12.0): compound_waves_bumps
    ramp4 = _smoothstep_cos((xx - 0.8) / 0.6)
    z4_w = (0.050 * np.sin(2.0 * math.pi * (xx - 0.8) / 2.6) * ramp4).astype(np.float32)
    z4_b = _raised_cosine_bumps(xx, np.array([2.2, 4.7, 7.2], dtype=np.float32), height=0.055, half_width=0.30)
    z += lane_mask(12.0) * (z4_w + z4_b)

    z *= float(scale)
    if sigma_smooth > 0.0 and float(np.ptp(z)) > 0.0:
        z_smooth = scipy.ndimage.gaussian_filter(z, sigma=sigma_smooth / res, mode="nearest").astype(np.float32)
    else:
        z_smooth = z.copy()

    eval_lanes = [
        ("steps_updown", (0.0, -12.0)),
        ("gravel_ramp_9deg", (0.0, -6.0)),
        ("discrete_bumps", (0.0, 0.0)),
        ("double_oblique_curbs", (0.0, 6.0)),
        ("compound_waves_bumps", (0.0, 12.0)),
    ]
    return NumpyTerrain(
        z=z,
        z_smooth=z_smooth,
        x_min=x_min,
        y_min=y_min,
        res=float(res),
        eval_lanes=eval_lanes,
        name=f"playground_diversity(s={scale:.2f})",
        sigma_smooth=float(sigma_smooth),
    )


def build_terrain_numpy(
    name: str,
    scale: float = 1.0,
    sigma_smooth: float = SIGMA_SMOOTH_DEFAULT,
) -> NumpyTerrain | None:
    key = name.strip().lower()
    if key == "flat":
        return None
    if key == "eval_b2w":
        return build_eval_b2w_numpy(scale=scale, sigma_smooth=sigma_smooth)
    if key == "playground_diversity":
        return build_playground_diversity_numpy(scale=scale, sigma_smooth=sigma_smooth)
    raise ValueError(f"Unknown MuJoCo terrain suite '{name}'. Expected: flat, eval_b2w, playground_diversity")


def _ramp_segment(
    T: int,
    z_stand: float,
    vals_and_times: list[tuple[float, float, float]],
    dt: float = CONTROL_DT,
) -> np.ndarray:
    t = np.arange(T, dtype=np.float32) * float(dt)
    out = np.zeros((T, 4), dtype=np.float32)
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


def build_eval_commands(
    suite: str,
    z_stand: float = Z_STAND_DEFAULT,
    dt: float = CONTROL_DT,
) -> list[tuple[str, np.ndarray]]:
    """Build deterministic command clips 1:1 identical to `supermimic_b2w/command.py`."""
    key = suite.strip().lower()
    if key == "eval_b2w":
        T = 650
        c0 = _ramp_segment(
            T,
            z_stand,
            [
                (0.4, 0.0, 0.0), (1.4, 0.75, 0.0), (4.8, 0.75, 0.0),
                (5.8, 0.0, 0.0), (6.6, 0.0, 0.0), (7.6, -0.65, 0.0),
                (11.0, -0.65, 0.0), (12.0, 0.0, 0.0), (13.0, 0.0, 0.0),
            ],
            dt=dt,
        )
        c1 = _ramp_segment(T, z_stand, [(0.3, 0.0, 0.0), (1.1, 0.65, 0.0), (13.0, 0.65, 0.0)], dt=dt)
        c2 = _ramp_segment(T, z_stand, [(0.3, 0.0, 0.0), (1.1, 0.50, 0.0), (13.0, 0.50, 0.0)], dt=dt)
        c3 = _ramp_segment(T, z_stand, [(0.3, 0.0, 0.0), (1.1, 0.60, 0.0), (13.0, 0.60, 0.0)], dt=dt)
        c4 = _ramp_segment(
            T,
            z_stand,
            [
                (0.40, 0.0, 0.0), (1.00, 0.0, 0.75), (8.78, 0.0, 0.75),
                (9.38, 0.0, 0.0), (13.00, 0.0, 0.0),
            ],
            dt=dt,
        )
        return [
            ("flat_fwd_bwd", c0),
            ("low_threshold", c1),
            ("high_threshold", c2),
            ("asym_gravel", c3),
            ("pivot_360", c4),
        ]

    if key == "playground_diversity":
        T = 650
        c0 = _ramp_segment(T, z_stand, [(0.3, 0.0, 0.0), (1.2, 0.60, 0.0), (13.0, 0.60, 0.0)], dt=dt)
        c1 = _ramp_segment(T, z_stand, [(0.3, 0.0, 0.0), (1.2, 0.65, 0.0), (13.0, 0.65, 0.0)], dt=dt)
        c2 = _ramp_segment(T, z_stand, [(0.3, 0.0, 0.0), (1.2, 0.65, 0.0), (13.0, 0.65, 0.0)], dt=dt)
        c3 = _ramp_segment(T, z_stand, [(0.3, 0.0, 0.0), (1.2, 0.60, 0.0), (13.0, 0.60, 0.0)], dt=dt)
        c4 = _ramp_segment(T, z_stand, [(0.3, 0.0, 0.0), (1.2, 0.65, 0.0), (13.0, 0.65, 0.0)], dt=dt)
        return [
            ("steps_updown", c0),
            ("gravel_ramp_9deg", c1),
            ("discrete_bumps", c2),
            ("double_oblique_curbs", c3),
            ("compound_waves_bumps", c4),
        ]

    # Flat regression suite (T=500 = 10.0 s)
    T = 500
    t = np.arange(T, dtype=np.float32) * float(dt)
    env = np.ones(T, dtype=np.float32)
    env[:40] = 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, 40, dtype=np.float32)))

    c0 = _ramp_segment(
        T,
        z_stand,
        [
            (0.6, 0.0, 0.0), (2.0, 1.0, 0.0), (4.0, 1.0, 0.0),
            (5.4, 0.0, 0.0), (6.2, 0.0, 0.0), (7.6, -0.8, 0.0), (10.0, -0.8, 0.0),
        ],
        dt=dt,
    )
    c1 = _ramp_segment(
        T,
        z_stand,
        [
            (0.8, 0.0, 0.0), (1.2, 0.9, 0.0), (4.0, 0.9, 0.0),
            (4.4, 0.0, 0.0), (6.0, 0.0, 0.0), (6.4, 0.7, 0.0), (10.0, 0.7, 0.0),
        ],
        dt=dt,
    )
    c2 = np.zeros((T, 4), dtype=np.float32)
    c2[:, 0] = 0.65 * env
    c2[:, 2] = 0.85 * np.sin(2.0 * math.pi * 0.25 * t) * env
    c2[:, 3] = float(z_stand)

    c3 = np.zeros((T, 4), dtype=np.float32)
    c3[:, 0] = 0.95 * np.sin(2.0 * math.pi * 0.20 * t) * env
    c3[:, 2] = 0.50 * np.sin(2.0 * math.pi * 0.15 * t) * env
    c3[:, 3] = float(z_stand)

    c4 = _ramp_segment(
        T,
        z_stand,
        [
            (0.5, 0.0, 0.0), (1.3, 0.0, 1.0), (3.0, 0.0, 1.0),
            (4.0, 0.0, -1.0), (5.7, 0.0, -1.0), (6.5, 0.0, 0.0),
            (7.5, 0.85, 0.0), (10.0, 0.85, 0.0),
        ],
        dt=dt,
    )
    return [
        ("accel_brake", c0),
        ("brisk_step", c1),
        ("slalom_turn", c2),
        ("sine_speed", c3),
        ("pivot_and_go", c4),
    ]


def compute_ref_acc(
    cmd_clip: np.ndarray,
    dt: float = CONTROL_DT,
    r_back: tuple[float, float, float] = DEFAULT_BACK_OFFSET,
) -> np.ndarray:
    vx, vy, wz = cmd_clip[:, 0], cmd_clip[:, 1], cmd_clip[:, 2]
    dvx = np.zeros_like(vx)
    dvy = np.zeros_like(vy)
    dwz = np.zeros_like(wz)
    if len(vx) > 1:
        dvx[1:] = np.clip((vx[1:] - vx[:-1]) / dt, -3.0, 3.0)
        dvy[1:] = np.clip((vy[1:] - vy[:-1]) / dt, -2.0, 2.0)
        dwz[1:] = np.clip((wz[1:] - wz[:-1]) / dt, -4.0, 4.0)
    r_x = float(r_back[0])
    return np.stack([dvx - vy * wz - (wz ** 2) * r_x, dvy + vx * wz + dwz * r_x, np.zeros_like(vx)], axis=-1)


def _yaw_mat(R: np.ndarray) -> np.ndarray:
    hx, hy = float(R[0, 0]), float(R[1, 0])
    n = max(math.hypot(hx, hy), 1e-8)
    c, s = hx / n, hy / n
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Realistic NumPy LiDAR elevation-map simulator
# ---------------------------------------------------------------------------
@dataclass
class LidarSimCfg:
    """Realistic B2-W 32-line LiDAR + dual-D435i elevation-map degradation config."""

    xy_drift: float = 0.0            # planar localization drift magnitude [m]
    yaw_drift: float = 0.0           # heading misalignment magnitude [rad]
    z_bias: float = 0.0              # vertical elevation zero-bias magnitude [m]
    noise_std: float = 0.0           # per-cell Gaussian height noise [m]
    dropout_prob: float = 0.0        # per-cell blind-spot dropout probability
    outlier_prob: float = 0.0        # sparse outlier spike probability
    outlier_amp: float = 0.07        # max outlier spike magnitude [m]
    blur_alpha: float = 0.0          # 3x3 spatial blur blend simulating voxel grid quantization
    update_period_steps: int = 1     # ZOH elevation-map update period in 50 Hz steps (3 -> 16.7 Hz)
    delay_steps: int = 0             # perception latency in 50 Hz steps (2 -> 40 ms, 4 -> 80 ms)

    @classmethod
    def clean(cls) -> "LidarSimCfg":
        return cls()

    @classmethod
    def realistic(cls) -> "LidarSimCfg":
        """3 cm xy drift, 2 cm z bias, 40 ms lag @ 16.7 Hz, 1.2 cm noise, 10% dropout."""
        return cls(
            xy_drift=0.03,
            yaw_drift=0.025,
            z_bias=0.020,
            noise_std=0.012,
            dropout_prob=0.10,
            outlier_prob=0.010,
            outlier_amp=0.07,
            blur_alpha=0.15,
            update_period_steps=3,
            delay_steps=2,
        )

    @classmethod
    def severe_dropout(cls) -> "LidarSimCfg":
        """25% blind-spot dropout + 80 ms lag (@ 12.5 Hz) + 5 cm xy drift."""
        return cls(
            xy_drift=0.05,
            yaw_drift=0.040,
            z_bias=0.030,
            noise_std=0.018,
            dropout_prob=0.25,
            outlier_prob=0.020,
            outlier_amp=0.09,
            blur_alpha=0.20,
            update_period_steps=4,
            delay_steps=4,
        )


class LidarElevationSim:
    """Heading-frame elevation-map simulator in pure NumPy matching `HeightfieldTerrain.relief_noisy`."""

    def __init__(
        self,
        scan_x_offsets: tuple[float, ...] = SCAN_X_OFFSETS,
        scan_y_offsets: tuple[float, ...] = SCAN_Y_OFFSETS,
        scan_clip: float = SCAN_CLIP,
        cfg: LidarSimCfg | None = None,
        seed: int = 0,
    ):
        self.scan_x_offsets = tuple(float(x) for x in scan_x_offsets)
        self.scan_y_offsets = tuple(float(y) for y in scan_y_offsets)
        self.scan_nx = len(self.scan_x_offsets)
        self.scan_ny = len(self.scan_y_offsets)
        self.scan_dim = self.scan_nx * self.scan_ny
        self.scan_clip = float(scan_clip)
        self.cfg = cfg or LidarSimCfg.clean()
        self.rng = np.random.default_rng(seed)

        gx, gy = np.meshgrid(
            np.asarray(self.scan_x_offsets, dtype=np.float64),
            np.asarray(self.scan_y_offsets, dtype=np.float64),
            indexing="ij",
        )
        self.scan_offsets = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)

        self._ep_xy_drift = np.zeros(2, dtype=np.float64)
        self._ep_yaw_drift = 0.0
        self._ep_z_bias = 0.0
        self._step_count = 0
        self._last_raw = np.zeros(self.scan_dim, dtype=np.float32)
        self._queue: deque[np.ndarray] = deque()
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        """Sample per-episode localization drift / z-bias and clear temporal ZOH & delay buffers."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        if c.xy_drift > 0.0:
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            self._ep_xy_drift = np.array([c.xy_drift * math.cos(ang), c.xy_drift * math.sin(ang)], dtype=np.float64)
        else:
            self._ep_xy_drift = np.zeros(2, dtype=np.float64)
        self._ep_yaw_drift = float(self.rng.choice([-1.0, 1.0]) * c.yaw_drift) if c.yaw_drift > 0.0 else 0.0
        self._ep_z_bias = float(self.rng.choice([-1.0, 1.0]) * c.z_bias) if c.z_bias > 0.0 else 0.0
        self._step_count = 0
        self._last_raw = np.zeros(self.scan_dim, dtype=np.float32)
        self._queue.clear()

    def _compute_raw(self, p: np.ndarray, R: np.ndarray, terrain: NumpyTerrain | None) -> np.ndarray:
        c = self.cfg
        if terrain is None:
            rel = np.zeros(self.scan_dim, dtype=np.float32)
        else:
            H2 = _yaw_mat(R)[:2, :2]
            if self._ep_yaw_drift != 0.0:
                cy, sy = math.cos(self._ep_yaw_drift), math.sin(self._ep_yaw_drift)
                H2 = H2 @ np.array([[cy, -sy], [sy, cy]], dtype=np.float64)
            rot_off = self.scan_offsets @ H2.T  # (M, 2)
            base_xy = np.asarray(p[:2], dtype=np.float64)
            pts = (base_xy + self._ep_xy_drift)[None, :] + rot_off
            h_samples = terrain.height_batch(pts)
            h_center = float(terrain.height(float(base_xy[0]), float(base_xy[1])))
            rel = (h_samples - h_center).astype(np.float32)

        if self._ep_z_bias != 0.0:
            rel = rel + np.float32(self._ep_z_bias)

        if c.blur_alpha > 0.0:
            a_b = float(max(0.0, min(1.0, c.blur_alpha)))
            grid = rel.reshape(self.scan_nx, self.scan_ny)
            padded = np.pad(grid, ((1, 1), (1, 1)), mode="edge")
            blurred = (
                padded[0:-2, 0:-2] + padded[0:-2, 1:-1] + padded[0:-2, 2:]
                + padded[1:-1, 0:-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:]
                + padded[2:, 0:-2] + padded[2:, 1:-1] + padded[2:, 2:]
            ) / 9.0
            rel = ((1.0 - a_b) * rel + a_b * blurred.reshape(-1)).astype(np.float32)

        if c.noise_std > 0.0:
            rel = rel + self.rng.normal(0.0, c.noise_std, size=rel.shape).astype(np.float32)

        if c.outlier_prob > 0.0 and c.outlier_amp > 0.0:
            omask = self.rng.random(rel.shape) < c.outlier_prob
            if np.any(omask):
                spikes = self.rng.uniform(-c.outlier_amp, c.outlier_amp, size=rel.shape).astype(np.float32)
                rel = np.where(omask, rel + spikes, rel)

        if c.dropout_prob > 0.0:
            dmask = self.rng.random(rel.shape) < c.dropout_prob
            if np.any(dmask):
                rel = np.where(dmask, np.float32(0.0), rel)

        return np.clip(rel, -self.scan_clip, self.scan_clip).astype(np.float32)

    def sample(self, p: np.ndarray, R: np.ndarray, terrain: NumpyTerrain | None) -> np.ndarray:
        """Advance one 50 Hz control step and return the (delayed, ZOH-held) LiDAR elevation scan."""
        period = max(1, int(self.cfg.update_period_steps))
        delay = max(0, int(self.cfg.delay_steps))

        if self._step_count == 0 or (self._step_count % period == 0):
            self._last_raw = self._compute_raw(p, R, terrain)

        if self._step_count == 0:
            self._queue.clear()
            for _ in range(delay + 1):
                self._queue.append(self._last_raw.copy())
        else:
            self._queue.append(self._last_raw.copy())
            while len(self._queue) > delay + 1:
                self._queue.popleft()

        self._step_count += 1
        return self._queue[0].copy()


# ---------------------------------------------------------------------------
# 4. Physics-aligned B2-W MuJoCo scene builder & B2WMuJoCoEnv simulator
# ---------------------------------------------------------------------------
def _resolve_mj_joint_name(available: set[str], spec_name: str) -> str:
    if spec_name in available:
        return spec_name
    alt1 = spec_name.replace("_foot_joint", "_wheel_joint")
    if alt1 in available:
        return alt1
    alt2 = spec_name.replace("_wheel_joint", "_foot_joint")
    if alt2 in available:
        return alt2
    raise KeyError(f"Joint '{spec_name}' not found in MuJoCo model (available: {sorted(available)})")


def _xml_has_all_meshes(root: ET.Element, xml_path: Path) -> bool:
    comp = root.find("compiler")
    meshdir = comp.get("meshdir", "assets") if comp is not None else "assets"
    assets_dir = xml_path.parent / meshdir
    asset = root.find("asset")
    if asset is None:
        return True
    meshes = asset.findall("mesh")
    if not meshes:
        return True
    if not assets_dir.is_dir():
        return False
    for m in meshes:
        f = m.get("file")
        if f and not (assets_dir / f).exists():
            return False
    return True


def build_b2w_mjmodel(
    xml_path: Path,
    runner: OnnxPolicyRunner,
    terrain: NumpyTerrain | None = None,
    mu: float = 0.90,
    contact_solref: str = "0.012 1.0",
    contact_solimp: str = "0.95 0.99 0.001",
    payload_kg: float = 0.0,
    com_x_m: float = 0.0,
    com_z_m: float = 0.0,
    joint_frictionloss: float | None = None,
    joint_armature: float | None = None,
    wheel_frictionloss: float | Sequence[float] | None = None,
    wheel_damping: float | Sequence[float] | None = None,
    tex_tmp_dir: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build a 400 Hz physics-aligned MuJoCo MjModel for Unitree B2-W.

    Automatically falls back to `b2w_primitive.xml` (or strips missing visual meshes cleanly)
    when heavy official `.obj`/`.STL` visual meshes have not been fetched yet.
    """
    if mujoco is None:
        raise ImportError("mujoco is required to build B2-W MuJoCo scenes (pip install mujoco).")

    xml_path = Path(xml_path)
    tree = ET.parse(xml_path)
    root = tree.getroot()
    has_meshes = _xml_has_all_meshes(root, xml_path)
    used_xml = xml_path

    if not has_meshes:
        sibling_prim = xml_path.parent / "b2w_primitive.xml"
        if sibling_prim.exists() and sibling_prim.resolve() != xml_path.resolve():
            used_xml = sibling_prim
            tree = ET.parse(used_xml)
            root = tree.getroot()
        else:
            # Strip missing visual mesh references and reveal clean collision geoms
            asset_el = root.find("asset")
            if asset_el is not None:
                for m in list(asset_el.findall("mesh")):
                    asset_el.remove(m)
            wb_el = root.find("worldbody")
            if wb_el is not None:
                for parent in list(wb_el.iter()):
                    for child in list(parent):
                        if child.tag == "geom" and child.get("class") == "visual":
                            parent.remove(child)
                for g in wb_el.iter("geom"):
                    if g.get("class") in ("collision", "foot"):
                        g.set("group", "0")
                        g.set("rgba", "0.14 0.14 0.16 1" if g.get("class") == "foot" else "0.80 0.82 0.86 1")

    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    if has_meshes:
        meshdir = comp.get("meshdir", "assets")
        comp.set("meshdir", str((used_xml.parent / meshdir).resolve()))

    # 400 Hz elliptic-cone implicitfast physics
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", f"{SIM_DT}")
    opt.set("integrator", "implicitfast")
    opt.set("cone", "elliptic")
    opt.set("impratio", "100")
    opt.set("iterations", "40")
    opt.set("ls_iterations", "40")

    # High-contrast daylight studio lighting
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    for old in list(visual):
        visual.remove(old)
    ET.SubElement(visual, "headlight", ambient="0.28 0.30 0.34", diffuse="0.35 0.37 0.40", specular="0.08 0.08 0.08")
    ET.SubElement(visual, "rgba", haze="0.28 0.34 0.44 1")
    ET.SubElement(visual, "quality", shadowsize="4096")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1="0.34 0.42 0.54",
        rgb2="0.18 0.22 0.28",
        width="256",
        height="256",
    )

    world = root.find("worldbody")
    ET.SubElement(
        world,
        "light",
        name="sun_key",
        directional="true",
        pos="0 0 14",
        dir="0.35 -0.75 -0.58",
        ambient="0.14 0.16 0.20",
        diffuse="0.88 0.85 0.80",
        specular="0.15 0.15 0.15",
        castshadow="true",
    )
    ET.SubElement(
        world,
        "light",
        name="fill_sky",
        directional="true",
        pos="0 0 12",
        dir="-0.4 0.5 -0.75",
        ambient="0.08 0.10 0.14",
        diffuse="0.28 0.32 0.40",
        specular="0.0 0.0 0.0",
        castshadow="false",
    )

    # Apply target tire friction & contact compliance (solref / solimp) to wheels
    for g in world.iter("geom"):
        if g.get("class") != "visual":
            g.set("margin", "0")
        if g.get("class") == "foot" or (g.get("name") or "").endswith("_wheel_collision"):
            g.set("friction", f"{mu:.4f} 0.005 0.0001")
            g.set("priority", "1")
            g.set("condim", "3")
            g.set("solimp", contact_solimp)
            g.set("solref", contact_solref)

    # Optional joint stiction / rotor inertia perturbation (for raw_stiction stress test)
    if joint_frictionloss is not None or joint_armature is not None:
        default_root = root.find("default")
        if default_root is not None:
            for jdef in default_root.iter("joint"):
                if joint_frictionloss is not None:
                    jdef.set("frictionloss", f"{joint_frictionloss:.4f}")
                if joint_armature is not None:
                    jdef.set("armature", f"{joint_armature:.4f}")
        for j in world.iter("joint"):
            if j.get("type") == "free":
                continue
            if joint_frictionloss is not None:
                j.set("frictionloss", f"{joint_frictionloss:.4f}")
            if joint_armature is not None:
                j.set("armature", f"{joint_armature:.4f}")

    # Optional base payload mass + longitudinal/vertical CoM shift + proportional inertia scaling
    base_body = world.find("body[@name='base_link']")
    if base_body is None:
        raise RuntimeError(f"Expected <body name='base_link'> in {used_xml}")
    if abs(payload_kg) > 1e-6 or abs(com_x_m) > 1e-6 or abs(com_z_m) > 1e-6:
        inert = base_body.find("inertial")
        m0 = float(inert.get("mass"))
        m1 = max(5.0, m0 + float(payload_kg))
        scale_i = m1 / m0
        pos = [float(x) for x in inert.get("pos").split()]
        pos[0] += float(com_x_m)
        pos[2] += float(com_z_m)
        di = [float(x) * scale_i for x in inert.get("diaginertia").split()]
        inert.set("mass", f"{m1:.6f}")
        inert.set("pos", f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}")
        inert.set("diaginertia", f"{di[0]:.6f} {di[1]:.6f} {di[2]:.6f}")

    # Discover XML joint names and rebuild 16 torque actuators in exact runner.spec order
    xml_joint_names = {j.get("name") for j in world.iter("joint") if j.get("name")}
    act_elem = root.find("actuator")
    if act_elem is None:
        act_elem = ET.SubElement(root, "actuator")
    for child in list(act_elem):
        act_elem.remove(child)

    leg_mj_names = [_resolve_mj_joint_name(xml_joint_names, n) for n in runner.leg_names]
    whl_mj_names = [_resolve_mj_joint_name(xml_joint_names, n) for n in runner.wheel_names]

    for i, mj_name in enumerate(leg_mj_names):
        lim = float(runner.leg_effort_limit[i])
        ET.SubElement(
            act_elem,
            "motor",
            name=f"tau_{mj_name}",
            joint=mj_name,
            gear="1",
            ctrllimited="true",
            ctrlrange=f"{-lim:.3f} {lim:.3f}",
        )
    for mj_name in whl_mj_names:
        lim = float(runner.effort_limit_wheel)
        ET.SubElement(
            act_elem,
            "motor",
            name=f"tau_{mj_name}",
            joint=mj_name,
            gear="1",
            ctrllimited="true",
            ctrlrange=f"{-lim:.3f} {lim:.3f}",
        )

    # Also drop <keyframe> if present since actuator count/order is rebuilt dynamically
    kf_el = root.find("keyframe")
    if kf_el is not None:
        root.remove(kf_el)

    # Ground plane or 1:1 heightfield terrain
    hfield_info = None
    if terrain is None:
        ET.SubElement(
            asset,
            "texture",
            name="flat_grid",
            type="2d",
            builtin="checker",
            rgb1="0.40 0.44 0.50",
            rgb2="0.33 0.37 0.43",
            width="512",
            height="512",
            mark="edge",
            markrgb="0.22 0.25 0.30",
        )
        ET.SubElement(
            asset,
            "material",
            name="flat_mat",
            texture="flat_grid",
            texrepeat="100 100",
            texuniform="true",
            reflectance="0.04",
            shininess="0.1",
        )
        ET.SubElement(
            world,
            "geom",
            name="ground",
            type="plane",
            pos="0 0 0",
            size="100 100 0.1",
            material="flat_mat",
            friction=f"{mu:.4f} 0.005 0.0001",
            condim="3",
            solimp=contact_solimp,
            solref=contact_solref,
        )
    else:
        z_min = float(terrain.z.min())
        z_max = float(terrain.z.max())
        z_span = max(z_max - z_min, 1e-3)
        rx = 0.5 * (terrain.x_max - terrain.x_min)
        ry = 0.5 * (terrain.y_max - terrain.y_min)
        xc = 0.5 * (terrain.x_min + terrain.x_max)
        yc = 0.5 * (terrain.y_min + terrain.y_max)

        ET.SubElement(
            asset,
            "hfield",
            name="eval_hf",
            nrow=str(terrain.ny),
            ncol=str(terrain.nx),
            size=f"{rx:.6f} {ry:.6f} {z_span:.6f} 0.60",
        )
        mat_kwargs: dict[str, str] = {"name": "terrain_mat", "reflectance": "0.04", "shininess": "0.1"}
        if tex_tmp_dir is not None:
            tex_path = tex_tmp_dir / f"terrain_tex_{abs(hash(terrain.name)) % 100000}.png"
            if not tex_path.exists():
                Image.fromarray(terrain.make_texture_rgb()).save(tex_path)
            ET.SubElement(asset, "texture", name="terrain_tex", type="2d", file=str(tex_path.resolve()))
            mat_kwargs["texture"] = "terrain_tex"
        else:
            mat_kwargs["rgba"] = "0.45 0.48 0.52 1"
        ET.SubElement(asset, "material", **mat_kwargs)

        ET.SubElement(
            world,
            "geom",
            name="ground",
            type="hfield",
            hfield="eval_hf",
            pos=f"{xc:.6f} {yc:.6f} {z_min:.6f}",
            material="terrain_mat",
            friction=f"{mu:.4f} 0.005 0.0001",
            condim="3",
            solimp=contact_solimp,
            solref=contact_solref,
        )
        hfield_info = {"z_min": z_min, "z_span": z_span}

    xml_str = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml_str)

    if terrain is not None and hfield_info is not None:
        z_norm = np.clip((terrain.z - hfield_info["z_min"]) / hfield_info["z_span"], 0.0, 1.0).astype(np.float32)
        adr = int(model.hfield_adr[0])
        model.hfield_data[adr : adr + z_norm.size] = z_norm.ravel(order="C")

    leg_jids = np.array([model.joint(n).id for n in leg_mj_names], dtype=np.int32)
    whl_jids = np.array([model.joint(n).id for n in whl_mj_names], dtype=np.int32)
    leg_qadr = model.jnt_qposadr[leg_jids]
    leg_vadr = model.jnt_dofadr[leg_jids]
    whl_vadr = model.jnt_dofadr[whl_jids]
    leg_act = np.array([model.actuator(f"tau_{n}").id for n in leg_mj_names], dtype=np.int32)
    whl_act = np.array([model.actuator(f"tau_{n}").id for n in whl_mj_names], dtype=np.int32)
    base_bid = int(model.body("base_link").id)

    if wheel_frictionloss is not None:
        wf = np.broadcast_to(np.asarray(wheel_frictionloss, dtype=np.float64), (len(whl_vadr),))
        model.dof_frictionloss[whl_vadr] = wf
    if wheel_damping is not None:
        wd = np.broadcast_to(np.asarray(wheel_damping, dtype=np.float64), (len(whl_vadr),))
        model.dof_damping[whl_vadr] = wd

    info = {
        "leg_limits": model.jnt_range[leg_jids],
        "leg_qadr": leg_qadr,
        "leg_vadr": leg_vadr,
        "whl_vadr": whl_vadr,
        "leg_act": leg_act,
        "whl_act": whl_act,
        "base_bid": base_bid,
        "has_meshes": has_meshes,
        "xml_used": str(used_xml.name),
        "total_mass_kg": float(model.body_mass.sum()),
    }
    return model, info


class B2WMuJoCoEnv:
    """400 Hz physics-aligned MuJoCo environment for Unitree B2-W with LiDAR elevation simulation."""

    def __init__(
        self,
        runner: OnnxPolicyRunner,
        xml_path: Path = DEFAULT_XML,
        terrain: NumpyTerrain | None = None,
        mu: float = 0.90,
        contact_solref: str = "0.012 1.0",
        contact_solimp: str = "0.95 0.99 0.001",
        payload_kg: float = 0.0,
        com_x_m: float = 0.0,
        com_z_m: float = 0.0,
        joint_frictionloss: float | None = None,
        joint_armature: float | None = None,
        wheel_frictionloss: float | Sequence[float] | None = None,
        wheel_damping: float | Sequence[float] | None = None,
        kd_wheel: float | None = None,
        lidar_cfg: LidarSimCfg | None = None,
        tex_tmp_dir: Path | None = None,
        seed: int = 0,
    ):
        self.runner = runner
        if kd_wheel is not None:
            self.runner.kd_wheel = float(kd_wheel)
        self.terrain = terrain
        self._own_tmp: tempfile.TemporaryDirectory[str] | None = None
        if tex_tmp_dir is None and terrain is not None:
            self._own_tmp = tempfile.TemporaryDirectory()
            tex_tmp_dir = Path(self._own_tmp.name)

        self.model, self.info = build_b2w_mjmodel(
            xml_path=xml_path,
            runner=runner,
            terrain=terrain,
            mu=mu,
            contact_solref=contact_solref,
            contact_solimp=contact_solimp,
            payload_kg=payload_kg,
            com_x_m=com_x_m,
            com_z_m=com_z_m,
            joint_frictionloss=joint_frictionloss,
            joint_armature=joint_armature,
            wheel_frictionloss=wheel_frictionloss,
            wheel_damping=wheel_damping,
            tex_tmp_dir=tex_tmp_dir,
        )
        self.data = mujoco.MjData(self.model)
        self.lidar = LidarElevationSim(
            scan_x_offsets=runner.scan_x_offsets if runner.scan_dim > 0 else SCAN_X_OFFSETS,
            scan_y_offsets=runner.scan_y_offsets if runner.scan_dim > 0 else SCAN_Y_OFFSETS,
            scan_clip=runner.scan_clip,
            cfg=lidar_cfg or LidarSimCfg.clean(),
            seed=seed,
        )

    def close(self) -> None:
        if self._own_tmp is not None:
            self._own_tmp.cleanup()
            self._own_tmp = None

    def verify_hfield_parity(self, n_pts: int = 60) -> float:
        """Raycast MuJoCo `<hfield>` against analytic `terrain.height(x, y)` to prove 1:1 parity."""
        if self.terrain is None:
            return 0.0
        mujoco.mj_forward(self.model, self.data)
        rng = np.random.default_rng(7)
        geom_id = np.empty(1, dtype=np.int32)
        max_err = 0.0
        x_lo, x_hi = self.terrain.x_min + 2.0, self.terrain.x_max - 2.0
        y_lo, y_hi = self.terrain.y_min + 2.0, self.terrain.y_max - 2.0
        for _ in range(n_pts):
            x = float(rng.uniform(x_lo, x_hi))
            y = float(rng.uniform(y_lo, y_hi))
            z_start = 6.0
            dist = mujoco.mj_ray(
                self.model,
                self.data,
                np.array([x, y, z_start], dtype=np.float64),
                np.array([0.0, 0.0, -1.0], dtype=np.float64),
                None,
                1,
                self.info["base_bid"],
                geom_id,
            )
            if dist < 0:
                raise RuntimeError(f"Hfield raycast missed at ({x:.2f}, {y:.2f})")
            z_mj = z_start - float(dist)
            z_ref = self.terrain.height(x, y)
            max_err = max(max_err, abs(z_mj - z_ref))
        assert max_err < 2.5e-3, f"MuJoCo hfield vs analytic height mismatch: {max_err:.5f} m"
        return max_err

    def reset(
        self,
        x0: float = 0.0,
        y0: float = 0.0,
        z_reset: float | None = None,
        lidar_seed: int | None = None,
    ) -> None:
        h0 = self.terrain.max_footprint_height(x0, y0) if self.terrain is not None else 0.0
        # Enforce wheel-clearance floor (>=0.595 m > z_touch=0.5847 m) so wheels never spawn underground in hfield
        zr = max(float(self.runner.z_reset if z_reset is None else z_reset), 0.595)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = float(x0)
        self.data.qpos[1] = float(y0)
        self.data.qpos[2] = h0 + zr
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[self.info["leg_qadr"]] = self.runner.default_q_leg
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.runner.reset()
        self.lidar.reset(seed=lidar_seed)

    def read_state(self) -> dict[str, np.ndarray]:
        bid = self.info["base_bid"]
        p = self.data.xpos[bid].copy()
        R = self.data.xmat[bid].reshape(3, 3).copy()
        v = self.data.qvel[0:3].copy()
        w_b = self.data.qvel[3:6].copy()
        w_w = R @ w_b
        q_leg = self.data.qpos[self.info["leg_qadr"]].astype(np.float32).copy()
        qd_leg = self.data.qvel[self.info["leg_vadr"]].astype(np.float32).copy()
        qd_whl = self.data.qvel[self.info["whl_vadr"]].astype(np.float32).copy()
        g_b = (-R[2, :]).astype(np.float32)
        return {
            "p": p, "R": R, "v": v, "w_b": w_b, "w_w": w_w,
            "q_leg": q_leg, "qd_leg": qd_leg, "qd_whl": qd_whl, "g_b": g_b,
        }

    def sample_scan(self, p: np.ndarray, R: np.ndarray) -> np.ndarray | None:
        if self.runner.scan_dim <= 0:
            return None
        return self.lidar.sample(p, R, self.terrain)

    def step_control(
        self,
        a_cur: np.ndarray,
        a_prev_applied: np.ndarray,
        delay_sub: int = 0,
        push_dv: tuple[float, float] | None = None,
    ) -> dict[str, float]:
        """Step 8 substeps @ 400 Hz with exact sub-step control latency and B2-W DCMotor envelope."""
        if push_dv is not None:
            self.data.qvel[0] += float(push_dv[0])
            self.data.qvel[1] += float(push_dv[1])

        leg_qadr = self.info["leg_qadr"]
        leg_vadr = self.info["leg_vadr"]
        whl_vadr = self.info["whl_vadr"]
        leg_act = self.info["leg_act"]
        whl_act = self.info["whl_act"]
        eff = self.runner.leg_effort_limit
        tau_util = {"hip": 0.0, "thigh": 0.0, "calf": 0.0, "wheel": 0.0}

        for sub in range(SUBSTEPS):
            a_eff = a_prev_applied if sub < delay_sub else a_cur
            q_l = self.data.qpos[leg_qadr]
            qd_l = self.data.qvel[leg_vadr]
            qd_w = self.data.qvel[whl_vadr]
            tau_l, tau_w = self.runner.compute_torques(q_l, qd_l, qd_w, a_eff)

            self.data.ctrl[leg_act] = tau_l
            self.data.ctrl[whl_act] = tau_w
            mujoco.mj_step(self.model, self.data)

            tau_util["hip"] = max(tau_util["hip"], float(np.abs(tau_l[self.runner.hip_local_idx] / eff[self.runner.hip_local_idx]).max()))
            tau_util["thigh"] = max(tau_util["thigh"], float(np.abs(tau_l[self.runner.thigh_local_idx] / eff[self.runner.thigh_local_idx]).max()))
            tau_util["calf"] = max(tau_util["calf"], float(np.abs(tau_l[self.runner.calf_local_idx] / eff[self.runner.calf_local_idx]).max()))
            tau_util["wheel"] = max(tau_util["wheel"], float(np.abs(tau_w / self.runner.effort_limit_wheel).max()))

        mujoco.mj_forward(self.model, self.data)
        return tau_util


# ---------------------------------------------------------------------------
# 5. Closed-loop evaluation, PSD analysis, plots & headless MP4 capture
# ---------------------------------------------------------------------------
def _az_psd_bands(az: np.ndarray, dt: float = CONTROL_DT) -> dict[str, float]:
    n = len(az)
    if n < 8:
        return {"lt2Hz": 0.0, "2_8Hz": 0.0, "8_25Hz": 0.0, "total_rms": 0.0}
    az0 = az - az.mean()
    freqs = np.fft.rfftfreq(n, d=dt)
    mag = np.fft.rfft(az0)
    power = (np.abs(mag) ** 2) / (n * n)
    if n % 2 == 0:
        power[1:-1] *= 2.0
    else:
        power[1:] *= 2.0

    def band_rms(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(math.sqrt(max(float(power[m].sum()), 0.0)))

    return {
        "lt2Hz": band_rms(0.0, 2.0),
        "2_8Hz": band_rms(2.0, 8.0),
        "8_25Hz": band_rms(8.0, 25.5),
        "total_rms": float(math.sqrt(float(np.mean(az**2)))),
    }


def _draw_hud(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([14, 14, 860, 14 + 28 * len(lines) + 18], fill=(10, 14, 22, 215))
    try:
        font = ImageFont.truetype("arial.ttf", 19)
    except Exception:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 19)
        except Exception:
            font = ImageFont.load_default()
    for i, text in enumerate(lines):
        draw.text((26, 22 + 28 * i), text, fill=(238, 242, 248, 255), font=font)
    return np.asarray(img)


def _plot_eval_curves(
    clips: list[tuple[str, np.ndarray]],
    curve_traces: dict[str, dict[str, list[float]]],
    per_clip: dict[str, dict[str, Any]],
    overall: dict[str, Any],
    label: str,
    curves_path: Path,
) -> None:
    """Plot arm-mount z_mount(t) vs smooth reference, vx smoothness, a_mount_z + 3-band PSD, tilt & hip."""
    curves_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(clips)
    fig, axes = plt.subplots(n_rows, 4, figsize=(21.0, 2.75 * n_rows + 1.0), sharex=True)
    if n_rows == 1:
        axes = np.asarray([axes])

    for row, (cname, _) in enumerate(clips):
        tr = curve_traces[cname]
        m = per_clip[cname]
        ax_z, ax_v, ax_a, ax_p = axes[row]
        t_arr = np.asarray(tr["t"])

        # Col 0: Arm-mount height z_mount(t) (smooth red) vs rigid-ground baseline (spiky black) & smooth ref
        ax_z.plot(t_arr, np.asarray(tr["z_rigid"]) * 100.0, "#1f2937", lw=0.95, alpha=0.55, label="rigid ground + z0")
        ax_z.plot(t_arr, np.asarray(tr["z_mount_ref"]) * 100.0, "#2563eb", ls="--", lw=1.25, label="smooth LP ref")
        ax_z.plot(t_arr, np.asarray(tr["z_mount"]) * 100.0, "#dc2626", lw=1.85, label="z_mount (actual)")
        ax_z.set_ylabel(f"{cname}\nz_mount (cm)", fontsize=8.5)
        ax_z.grid(alpha=0.28)
        ax_z.text(
            0.02, 0.06, f"h_err={m['z_mount_smooth_rmse']*100:.2f}cm",
            transform=ax_z.transAxes, fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75),
        )
        if row == 0:
            ax_z.set_title("Arm-Mount z_mount(t) vs Low-Pass Smooth Ref", fontsize=10)
            ax_z.legend(loc="upper right", fontsize=7.5)

        # Col 1: Forward velocity tracking & smoothness (+ yaw rate on right axis)
        ax_v.plot(t_arr, tr["vxc"], "k--", lw=1.15, label="vx_cmd")
        ax_v.plot(t_arr, tr["vx"], "#1d4ed8", lw=1.45, label="vx")
        ax_v.set_ylabel("vx (m/s)", fontsize=8.5)
        ax_v.grid(alpha=0.28)
        if max(abs(x) for x in tr["wzc"]) > 0.05:
            ax_vr = ax_v.twinx()
            ax_vr.plot(t_arr, tr["wzc"], color="#7c3aed", ls=":", lw=1.0, alpha=0.75, label="wz_cmd")
            ax_vr.plot(t_arr, tr["wz"], color="#9333ea", lw=1.0, alpha=0.70, label="wz")
            ax_vr.set_ylabel("wz (rad/s)", fontsize=7.5, color="#7c3aed")
        ax_v.text(
            0.02, 0.06, f"rmse={m['vx_rmse']:.3f} std={m['vx_std']:.3f}",
            transform=ax_v.transAxes, fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75),
        )
        if row == 0:
            ax_v.set_title("Velocity Tracking & Smoothness (vx / wz)", fontsize=10)
            ax_v.legend(loc="upper right", fontsize=7.5)

        # Col 2: Arm-mount vertical accel a_mount_z + 3-band PSD tag + terrain profile
        ax_a.plot(t_arr, tr["az"], "#15803d", lw=1.1, label="a_mount_z (m/s²)")
        ax_ar = ax_a.twinx()
        hg_cm = np.asarray(tr["hg"]) * 100.0
        ax_ar.fill_between(t_arr, 0.0, hg_cm, color="#f97316", alpha=0.18)
        ax_ar.plot(t_arr, hg_cm, "#ea580c", lw=0.95, alpha=0.78, label="h_g (cm)")
        ax_a.set_ylabel("a_mount_z (m/s²)", fontsize=8.5)
        ax_ar.set_ylabel("h_g (cm)", fontsize=7.5, color="#c2410c")
        ax_a.grid(alpha=0.28)
        psd = m["az_psd"]
        ax_a.text(
            0.02, 0.06,
            f"az={m['a_mount_z_rms']:.2f} | PSD={psd['lt2Hz']:.2f}/{psd['2_8Hz']:.2f}/{psd['8_25Hz']:.2f}",
            transform=ax_a.transAxes, fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.78),
        )
        if row == 0:
            ax_a.set_title("Mount Accel a_mount_z & 3-Band PSD (<2/2-8/8-25Hz)", fontsize=10)
            ax_a.legend(loc="upper left", fontsize=7.5)
            ax_ar.legend(loc="upper right", fontsize=7.5)

        # Col 3: Body tilt & hip abduction deviation
        ax_p.plot(t_arr, tr["tilt"], "#7e22ce", lw=1.25, label="tilt (deg)")
        ax_p.plot(t_arr, tr["hip_rms"], "#0f766e", lw=1.20, label="hip_rms (deg)")
        ax_p.set_ylabel("Angle (deg)", fontsize=8.5)
        ax_p.grid(alpha=0.28)
        ax_p.text(
            0.02, 0.06, f"tilt={m['tilt_rms_deg']:.2f}° | hip={m['hip_dev_rms_deg']:.2f}° (max {m['hip_dev_max_deg']:.1f}°)",
            transform=ax_p.transAxes, fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.78),
        )
        if row == 0:
            ax_p.set_title("Body Tilt & Anti-Splay Hip Deviation", fontsize=10)
            ax_p.legend(loc="upper right", fontsize=7.5)

    for col in range(4):
        axes[-1, col].set_xlabel("Time (s)", fontsize=9)

    opsd = overall["az_psd"]
    mj_ver = mujoco.__version__ if mujoco is not None else "n/a"
    fig.suptitle(
        f"{label} | MuJoCo {mj_ver} | a_mount_z={overall['a_mount_z_rms']:.3f} m/s² "
        f"(PSD <2/2-8/8-25Hz: {opsd['lt2Hz']:.3f}/{opsd['2_8Hz']:.3f}/{opsd['8_25Hz']:.3f}) | "
        f"z_err={overall['z_mount_smooth_rmse']*100:.2f}cm | vx={overall['vx_rmse']:.3f} | "
        f"tilt={overall['tilt_rms_deg']:.2f}° | hip_max={overall['hip_dev_max_deg']:.1f}° | "
        f"surv={overall['survival_rate']*100:.0f}%",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    fig.savefig(curves_path, dpi=140)
    plt.close(fig)


def run_suite_mujoco(
    env: B2WMuJoCoEnv,
    suite: str,
    delay_ms: float = 0.0,
    const_goal: bool = False,
    sensor_bias: bool = False,
    push: bool = False,
    label: str = "B2-W MuJoCo Sim2Sim",
    record_video: Path | None = None,
    frames_dir: Path | None = None,
    curves_path: Path | None = None,
    seed: int = 0,
    pivot_control: bool = False,
    check_pivots: bool = False,
) -> dict[str, Any]:
    """Run all deterministic scenarios in `suite` and return metrics matching Isaac Lab tools."""
    runner = env.runner
    terrain = env.terrain
    clips = pivot_checks(runner.z_stand, CONTROL_DT) if check_pivots else build_eval_commands(suite, runner.z_stand)
    lane_map = {name: xy for name, xy in (terrain.eval_lanes if terrain is not None else [])}

    delay_sub = max(0, min(int(round(delay_ms / (SIM_DT * 1000.0))), SUBSTEPS))

    rng = np.random.default_rng(seed)
    q_bias = rng.uniform(-0.03, 0.03, size=len(runner.leg_idx)).astype(np.float32) if sensor_bias else np.zeros(len(runner.leg_idx), dtype=np.float32)
    g_bias = np.array([0.025, -0.020, 0.0], dtype=np.float32) if sensor_bias else np.zeros(3, dtype=np.float32)
    w_bias = np.array([0.030, -0.025, 0.020], dtype=np.float32) if sensor_bias else np.zeros(3, dtype=np.float32)

    renderer = None
    writer = None
    cam = None
    if record_video is not None or frames_dir is not None:
        renderer = mujoco.Renderer(env.model, height=720, width=1280)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(env.model, cam)
        cam.distance = 2.65
        cam.elevation = -20.0
        cam.azimuth = 128.0
    if record_video is not None:
        import imageio.v2 as imageio

        record_video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(record_video), fps=25, codec="libx264", quality=8)
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)

    # Obstacle-aligned keyframe indices (50 Hz control steps)
    keyframe_steps = {
        "flat_cruise": 160,
        "flat_fwd_bwd": 160,
        "low_threshold": 240,
        "high_threshold": 280,
        "asym_gravel": 260,
        "pivot_360": 240,
        "steps_updown": 380,
        "gravel_ramp_9deg": 340,
        "discrete_bumps": 360,
        "double_oblique_curbs": 380,
        "compound_waves_bumps": 380,
    }

    r_mount = runner.back_offset
    fk_thigh = np.array([t[1] for t in runner.leg_triplets], dtype=np.int64)
    fk_calf = np.array([t[2] for t in runner.leg_triplets], dtype=np.int64)

    per_clip: dict[str, dict[str, Any]] = {}
    curve_traces: dict[str, dict[str, list[float]]] = {}
    t_infer_ms: list[float] = []

    follow_alpha = 1.0 - math.exp(-CONTROL_DT / 0.18)
    try:
        for c_idx, (cname, cmd_clip) in enumerate(clips):
            T = cmd_clip.shape[0]
            acc_ref = compute_ref_acc(cmd_clip, CONTROL_DT)
            x0, y0 = lane_map.get("pivot_360" if check_pivots else cname, (0.0, 0.0))
            env.reset(x0=x0, y0=y0, lidar_seed=seed * 100 + c_idx)
            if pivot_control and cname in PIVOTS:
                runner.start_pivot()
            if cam is not None:
                cam.lookat[:] = [x0, y0, 0.50]

            a_prev_applied = np.zeros(runner.act_dim, dtype=np.float32)
            a_prev2 = np.zeros(runner.act_dim, dtype=np.float32)
            a_mount_prev = np.zeros(3, dtype=np.float64)

            vx_e, vx_drops, wz_e, h_e, zm_e, tilts = [], [], [], [], [], []
            ab_norms, azs, ab_errs, alpha_xys, jerks = [], [], [], [], []
            hip_devs_sq, hip_max_deg, leg_devs_sq, leg_syms_sq = [], 0.0, [], []
            da1s, da2s = [], []
            min_wb_m = 10.0
            max_wb_m = 0.0
            final_x_m = float(x0)
            wlift_max_list, piv_lift_list = [], []
            wheel_ids = [env.model.geom(f"{leg}_wheel_collision").id for leg in ("FL", "FR", "RL", "RR")]
            ground_id = env.model.geom("ground").id
            poses = [(x0, y0, 0.0)]
            wheelbases, wheel_xyz, clearances, margins, contacts = [], [], [], [], []
            body_x = []
            wheel_sat_steps = 0
            tau_max = {"hip": 0.0, "thigh": 0.0, "calf": 0.0, "wheel": 0.0}
            tr_t, tr_vx, tr_vxc, tr_wz, tr_wzc, tr_az = [], [], [], [], [], []
            tr_tilt, tr_hip, tr_hg, tr_zm, tr_zm_ref, tr_z_rigid = [], [], [], [], [], []
            survived = True

            for step_i in range(T - 1):
                s0 = env.read_state()
                p0, R0, v0, wb0, ww0 = s0["p"], s0["R"], s0["v"], s0["w_b"], s0["w_w"]
                q_leg, qd_leg, qd_whl, g_b = s0["q_leg"], s0["qd_leg"], s0["qd_whl"], s0["g_b"]

                q_obs = q_leg + q_bias
                w_obs = wb0.astype(np.float32) + w_bias
                g_obs = g_b + g_bias
                g_obs = g_obs / max(float(np.linalg.norm(g_obs)), 1e-6)

                scan = env.sample_scan(p0, R0)

                if const_goal:
                    goal = np.tile(cmd_clip[step_i], runner.K)
                else:
                    idxs = np.minimum(step_i + 1 + np.arange(runner.K), T - 1)
                    goal = cmd_clip[idxs].reshape(-1)

                t0 = time.perf_counter()
                a_cur, _, wheel_target = runner.infer(
                    q_obs, qd_leg, qd_whl, w_obs, g_obs, goal, scan=scan,
                    phase_commands=cmd_clip[step_i:step_i + 2], heading=math.atan2(R0[1, 0], R0[0, 0]), xy=p0[:2],
                )
                t_infer_ms.append((time.perf_counter() - t0) * 1000.0)

                # Periodic planar +/-0.40 m/s velocity impulses
                push_dv = None
                if push and step_i > 25 and step_i % 125 == 0:
                    sgn = 1.0 if ((step_i // 125 + c_idx) % 2 == 0) else -1.0
                    push_dv = (0.35 * sgn, 0.40 * (-sgn))

                tu = env.step_control(a_cur, a_prev_applied, delay_sub=delay_sub, push_dv=push_dv)
                for tk in tau_max:
                    tau_max[tk] = max(tau_max[tk], tu[tk])
                s1 = env.read_state()
                # Same end-of-control-step PD estimate as Isaac. Keep substep peaks in tau_util.
                wheel_effort = runner.kd_wheel * np.abs(wheel_target - s1["qd_whl"])
                if wheel_effort.max() >= 0.98 * runner.effort_limit_wheel:
                    wheel_sat_steps += 1
                p1, R1, v1, wb1, ww1, q1 = s1["p"], s1["R"], s1["v"], s1["w_b"], s1["w_w"], s1["q_leg"]

                # Exact heading-frame velocity & analytic arm-mount acceleration matching supermimic_b2w/mdp.py
                fx, fy = float(R1[0, 0]), float(R1[1, 0])
                fn = math.sqrt(fx * fx + fy * fy + 1e-8)
                v_fwd = (float(v1[0]) * fx + float(v1[1]) * fy) / fn

                H1 = _yaw_mat(R1)
                a_base_w = (v1 - v0) / CONTROL_DT
                alpha_w = (ww1 - ww0) / CONTROL_DT
                w_mid = 0.5 * (ww0 + ww1)
                r_w = R1 @ r_mount
                a_mount_w = a_base_w + np.cross(alpha_w, r_w) + np.cross(w_mid, np.cross(w_mid, r_w))
                a_mount_h = H1.T @ a_mount_w
                alpha_b = R1.T @ alpha_w
                jerk = float(np.linalg.norm((a_mount_h - a_mount_prev) / CONTROL_DT)) if step_i > 0 else 0.0
                a_mount_prev = a_mount_h.copy()

                hg = terrain.height(float(p1[0]), float(p1[1])) if terrain is not None else 0.0
                hs = terrain.smooth_height(float(p1[0]), float(p1[1])) if terrain is not None else 0.0
                p_mount = p1 + r_w
                z_mount = float(p_mount[2])
                z_mount_ref = hs + float(cmd_clip[step_i, 3]) + float(r_mount[2])
                z_rigid = hg + float(cmd_clip[step_i, 3]) + float(r_mount[2])

                z_rel = float(p1[2]) - hg
                tilt_deg = math.degrees(math.acos(float(np.clip(R1[2, 2], -1.0, 1.0))))

                leg_dev = q1 - runner.default_q_leg
                hip_dev = leg_dev[runner.hip_local_idx]
                hip_rms_now = math.sqrt(float(np.mean(np.degrees(hip_dev) ** 2)))
                th_q = q1[fk_thigh]
                ca_q = q1[fk_calf]
                x_h = -0.35 * np.sin(th_q) - 0.35 * np.sin(th_q + ca_q)
                wb_l = (0.3285 + float(x_h[0])) - (-0.3285 + float(x_h[2]))
                wb_r = (0.3285 + float(x_h[1])) - (-0.3285 + float(x_h[3]))
                min_wb_m = min(min_wb_m, min(wb_l, wb_r))
                max_wb_m = max(max_wb_m, max(wb_l, wb_r))
                final_x_m = float(p1[0])
                poses.append((p1[0], p1[1], math.atan2(fy, fx)))
                wheelbases.append((wb_l, wb_r))
                lo, hi = env.info["leg_limits"].T
                margin = np.minimum(q1 - lo, hi - q1)[runner.leg_triplets]
                margins.append(margin.reshape(2, 2, 3).min(axis=(0, 2)))
                # Cylinder centers include the lateral offset from the foot body origin.
                xyz = env.data.geom_xpos[wheel_ids]
                wheel_xyz.append(xyz)
                body_x.append((xyz - p1) @ R1[:, 0])
                axis_z = env.data.geom_xmat[wheel_ids, 8]
                radius_z = 0.1129 * np.sqrt(np.maximum(1.0 - axis_z**2, 1e-6)) + 0.025 * np.abs(axis_z)
                ground_z = terrain.height_batch(xyz[:, :2]) if terrain is not None else 0.0
                foot_clrs = np.maximum(xyz[:, 2] - radius_z - ground_z, 0.0) * 100.0
                clearances.append(foot_clrs)
                step_wlift_max = float(foot_clrs.max())
                wlift_max_list.append(step_wlift_max)
                if cname in PIVOTS:
                    normal = np.zeros(4)
                    wrench = np.empty(6)
                    for idx, contact in enumerate(env.data.contact):
                        if contact.efc_address < 0 or ground_id not in contact.geom:
                            continue
                        gid = int(contact.geom[0] if contact.geom[1] == ground_id else contact.geom[1])
                        if gid in wheel_ids:
                            mujoco.mj_contactForce(env.model, env.data, idx, wrench)
                            normal[wheel_ids.index(gid)] += wrench[0]
                    contacts.append(normal > 1.0)
                sym_sq = 0.25 * (
                    (th_q[0] - th_q[1]) ** 2 + (th_q[2] - th_q[3]) ** 2
                    + (ca_q[0] - ca_q[1]) ** 2 + (ca_q[2] - ca_q[3]) ** 2
                )

                da1 = float(np.linalg.norm(a_cur - a_prev_applied))
                da2 = float(np.linalg.norm(a_cur - 2.0 * a_prev_applied + a_prev2)) if step_i > 0 else 0.0
                a_prev2 = a_prev_applied.copy()
                a_prev_applied = a_cur.copy()

                c_idx_next = min(step_i + 1, T - 1)
                vxc_now = float(cmd_clip[c_idx_next, 0])
                wzc_now = float(cmd_clip[c_idx_next, 2])
                if abs(vxc_now) <= 0.15 and abs(wzc_now) >= 0.25:
                    piv_lift_list.append(step_wlift_max)
                vx_err = v_fwd - vxc_now
                vx_e.append(vx_err)
                if vxc_now > 0.35:
                    vx_drops.append(max(0.0, vxc_now - v_fwd))
                wz_e.append(float(wb1[2]) - wzc_now)
                h_e.append(float(p1[2]) - (hs + float(cmd_clip[c_idx_next, 3])))
                zm_e.append(z_mount - z_mount_ref)
                tilts.append(tilt_deg)
                ab_norms.append(float(np.linalg.norm(a_mount_h)))
                azs.append(float(a_mount_h[2]))
                ab_errs.append(float(np.linalg.norm(a_mount_h - acc_ref[c_idx_next])))
                alpha_xys.append(float(math.hypot(float(alpha_b[0]), float(alpha_b[1]))))
                jerks.append(jerk)
                hip_devs_sq.append(hip_rms_now**2)
                hip_max_deg = max(hip_max_deg, float(np.max(np.abs(np.degrees(hip_dev)))))
                leg_devs_sq.append(float(np.mean(np.degrees(leg_dev) ** 2)))
                leg_syms_sq.append(float(math.degrees(math.sqrt(sym_sq)) ** 2))
                da1s.append(da1)
                da2s.append(da2)

                tr_t.append(step_i * CONTROL_DT)
                tr_vx.append(v_fwd)
                tr_vxc.append(vxc_now)
                tr_wz.append(float(wb1[2]))
                tr_wzc.append(wzc_now)
                tr_az.append(float(a_mount_h[2]))
                tr_tilt.append(tilt_deg)
                tr_hip.append(hip_rms_now)
                tr_hg.append(hg)
                tr_zm.append(z_mount)
                tr_zm_ref.append(z_mount_ref)
                tr_z_rigid.append(z_rigid)

                # Follow at control rate, keeping the camera level over short obstacles.
                if cam is not None and cname not in PIVOTS:
                    cam.lookat[:2] += follow_alpha * (p1[:2] - cam.lookat[:2])
                    if suite == "playground_diversity":
                        cam.lookat[2] += follow_alpha * (hs + 0.50 - cam.lookat[2])

                # Video / keyframe capture
                want_frame = (writer is not None and step_i % 2 == 0) or (
                    frames_dir is not None and keyframe_steps.get(cname) == step_i
                )
                if want_frame and renderer is not None and cam is not None:
                    renderer.update_scene(env.data, camera=cam)
                    rgb = renderer.render()
                    scan_tag = f"LiDAR({runner.scan_dim}pt)" if runner.scan_dim > 0 else "Blind"
                    hud = [
                        f"{label} | {cname} ({step_i * CONTROL_DT:.1f}s) | {scan_tag} | delay={delay_ms:.0f}ms",
                        f"vx: {v_fwd:+.2f} / {vxc_now:+.2f} m/s | wz: {wb1[2]:+.2f} / {wzc_now:+.2f} | hip_rms: {hip_rms_now:.1f} deg",
                        f"a_mount: [{a_mount_h[0]:+.2f}, {a_mount_h[1]:+.2f}, {a_mount_h[2]:+.2f}] m/s^2 | tilt: {tilt_deg:.1f} deg | h_g: {hg*100:+.1f}cm",
                    ]
                    rgb_hud = _draw_hud(rgb, hud)
                    if writer is not None and step_i % 2 == 0:
                        writer.append_data(rgb_hud)
                    if frames_dir is not None and keyframe_steps.get(cname) == step_i:
                        Image.fromarray(rgb_hud).save(frames_dir / f"{cname}.jpg", quality=88)

                if z_rel < TERM_HEIGHT_DEFAULT or float(R1[2, 2]) < 0.707 or float(np.linalg.norm(v1)) > 12.0:
                    survived = False
                    break

            az_arr = np.asarray(azs, dtype=np.float64)
            vx_e_arr = np.asarray(vx_e, dtype=np.float64)
            a_rms = float(np.sqrt(np.mean(np.square(ab_norms))))
            az_rms = float(np.sqrt(np.mean(np.square(az_arr))))
            steady_az_rms = float(np.sqrt(np.mean(np.square(az_arr[25:])))) if len(az_arr) > 25 else az_rms
            a_err_rms = float(np.sqrt(np.mean(np.square(ab_errs))))
            a_p95 = float(np.percentile(ab_norms, 95))
            motion = motion_metrics(cname, CONTROL_DT, poses, cmd_clip[1:, 2], az_arr,
                                    wheelbases, wheel_xyz, clearances, margins, contacts)
            per_clip[cname] = {
                "wheel_alignment": wheel_alignment(body_x),
                "motion": motion,
                "vx_rmse": float(np.sqrt(np.mean(np.square(vx_e_arr)))),
                "vx_std": float(np.std(vx_e_arr)),
                "vx_drop_max": float(max(vx_drops)) if vx_drops else 0.0,
                "wz_rmse": float(np.sqrt(np.mean(np.square(wz_e)))),
                "height_rmse": float(np.sqrt(np.mean(np.square(h_e)))),
                "z_mount_smooth_rmse": float(np.sqrt(np.mean(np.square(zm_e)))),
                "tilt_rms_deg": float(np.sqrt(np.mean(np.square(tilts)))),
                # Emit both a_mount_* (primary B2-W) and a_back_* (legacy compatibility)
                "a_mount_rms": a_rms,
                "a_mount_z_rms": az_rms,
                "steady_a_mount_z_rms": steady_az_rms,
                "a_mount_err_rms": a_err_rms,
                "a_mount_p95": a_p95,
                "a_back_rms": a_rms,
                "a_back_z_rms": az_rms,
                "a_back_err_rms": a_err_rms,
                "a_back_p95": a_p95,
                "alpha_xy_rms": float(np.sqrt(np.mean(np.square(alpha_xys)))),
                "jerk_rms": float(np.sqrt(np.mean(np.square(jerks)))),
                "hip_dev_rms_deg": float(np.sqrt(np.mean(hip_devs_sq))),
                "hip_dev_max_deg": float(hip_max_deg),
                "min_wheelbase_m": float(min_wb_m),
                "max_wheelbase_m": float(max_wb_m),
                "wheel_sat_frac": float(wheel_sat_steps / max(len(azs), 1)),
                "leg_dev_rms_deg": float(np.sqrt(np.mean(leg_devs_sq))),
                "leg_sym_rms_deg": float(np.sqrt(np.mean(leg_syms_sq))),
                "asym_leg_diff_deg": float(np.sqrt(np.mean(leg_syms_sq))),
                "pivot_yaw_deg": float(np.degrees(np.sum(tr_wz) * CONTROL_DT)),
                "pivot_lift_max_cm": float(np.max(piv_lift_list)) if piv_lift_list else 0.0,
                "pivot_lift_p90_cm": float(np.percentile(piv_lift_list, 90)) if piv_lift_list else 0.0,
                "high_thresh_lift_max_cm": float(np.max(wlift_max_list)) if wlift_max_list else 0.0,
                "final_x_m": float(final_x_m),
                "da1_rms": float(np.sqrt(np.mean(np.square(da1s)))),
                "da2_rms": float(np.sqrt(np.mean(np.square(da2s)))),
                "az_psd": _az_psd_bands(az_arr),
                "tau_util": tau_max,
                "survived": survived,
                "steps": len(azs),
            }
            curve_traces[cname] = {
                "t": tr_t, "vx": tr_vx, "vxc": tr_vxc, "wz": tr_wz, "wzc": tr_wzc,
                "az": tr_az, "tilt": tr_tilt, "hip_rms": tr_hip, "hg": tr_hg,
                "z_mount": tr_zm, "z_mount_ref": tr_zm_ref, "z_rigid": tr_z_rigid,
            }
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()

    vals = list(per_clip.values())
    mean_a_rms = float(np.mean([v["a_mount_rms"] for v in vals]))
    mean_az_rms = float(np.mean([v["a_mount_z_rms"] for v in vals]))
    mean_a_err = float(np.mean([v["a_mount_err_rms"] for v in vals]))
    mean_a_p95 = float(np.mean([v["a_mount_p95"] for v in vals]))
    overall = {
        "vx_rmse": float(np.mean([v["vx_rmse"] for v in vals])),
        "vx_std": float(np.mean([v["vx_std"] for v in vals])),
        "vx_drop_max": float(np.max([v["vx_drop_max"] for v in vals])),
        "wz_rmse": float(np.mean([v["wz_rmse"] for v in vals])),
        "height_rmse": float(np.mean([v["height_rmse"] for v in vals])),
        "z_mount_smooth_rmse": float(np.mean([v["z_mount_smooth_rmse"] for v in vals])),
        "tilt_rms_deg": float(np.mean([v["tilt_rms_deg"] for v in vals])),
        "a_mount_rms": mean_a_rms,
        "a_mount_z_rms": mean_az_rms,
        "steady_a_mount_z_rms": float(np.mean([v["steady_a_mount_z_rms"] for v in vals])),
        "a_mount_err_rms": mean_a_err,
        "a_mount_p95": mean_a_p95,
        "a_back_rms": mean_a_rms,
        "a_back_z_rms": mean_az_rms,
        "a_back_err_rms": mean_a_err,
        "a_back_p95": mean_a_p95,
        "alpha_xy_rms": float(np.mean([v["alpha_xy_rms"] for v in vals])),
        "jerk_rms": float(np.mean([v["jerk_rms"] for v in vals])),
        "hip_dev_rms_deg": float(np.mean([v["hip_dev_rms_deg"] for v in vals])),
        "hip_dev_max_deg": float(np.max([v["hip_dev_max_deg"] for v in vals])),
        "min_wheelbase_m": float(np.min([v["min_wheelbase_m"] for v in vals])),
        "max_wheelbase_m": float(np.max([v["max_wheelbase_m"] for v in vals])),
        "wheel_sat_frac": float(np.mean([v["wheel_sat_frac"] for v in vals])),
        "leg_dev_rms_deg": float(np.mean([v["leg_dev_rms_deg"] for v in vals])),
        "leg_sym_rms_deg": float(np.mean([v["leg_sym_rms_deg"] for v in vals])),
        "da1_rms": float(np.mean([v["da1_rms"] for v in vals])),
        "da2_rms": float(np.mean([v["da2_rms"] for v in vals])),
        "az_psd": {
            k: float(np.mean([v["az_psd"][k] for v in vals]))
            for k in ("lt2Hz", "2_8Hz", "8_25Hz", "total_rms")
        },
        "tau_util": {
            k: float(np.max([v["tau_util"][k] for v in vals]))
            for k in ("hip", "thigh", "calf", "wheel")
        },
        "survival_rate": float(np.mean([1.0 if v["survived"] else 0.0 for v in vals])),
        "onnx_infer_ms_mean": float(np.mean(t_infer_ms)) if t_infer_ms else 0.0,
        "onnx_infer_ms_p99": float(np.percentile(t_infer_ms, 99)) if t_infer_ms else 0.0,
    }

    if curves_path is not None:
        _plot_eval_curves(clips, curve_traces, per_clip, overall, label, curves_path)

    return {"per_clip": per_clip, "_overall": overall,
            "_meta": {"pivot_control": pivot_control, "pivot_checks": check_pivots,
                      "wheel_align": runner.alignment is not None}}


# ---------------------------------------------------------------------------
# 6. 14-Condition Cross-Engine Sim2Sim Stress Specification
# ---------------------------------------------------------------------------
def build_14_stress_specs() -> list[dict[str, Any]]:
    """Return the canonical 14-condition B2-W cross-engine Sim2Sim stress benchmark."""
    return [
        {
            "name": "nominal",
            "mu": 0.90, "solref": "0.012 1.0", "solimp": "0.95 0.99 0.001",
            "delay_ms": 0.0, "payload_kg": 0.0, "com_z_m": 0.00,
            "jfric": None, "jarm": None, "const_goal": False, "bias": False, "push": False,
            "lidar": LidarSimCfg.clean(),
        },
        {
            "name": "realistic_lidar",
            "mu": 0.90, "solref": "0.012 1.0", "solimp": "0.95 0.99 0.001",
            "delay_ms": 0.0, "payload_kg": 0.0, "com_z_m": 0.00,
            "jfric": None, "jarm": None, "const_goal": False, "bias": False, "push": False,
            "lidar": LidarSimCfg.realistic(),
        },
        {
            "name": "const_goal",
            "mu": 0.90, "solref": "0.012 1.0", "solimp": "0.95 0.99 0.001",
            "delay_ms": 0.0, "payload_kg": 0.0, "com_z_m": 0.00,
            "jfric": None, "jarm": None, "const_goal": True, "bias": False, "push": False,
            "lidar": LidarSimCfg.clean(),
        },
        {
            "name": "delay_10ms",
            "mu": 0.90, "solref": "0.012 1.0", "solimp": "0.95 0.99 0.001",
            "delay_ms": 10.0, "payload_kg": 0.0, "com_z_m": 0.00,
            "jfric": None, "jarm": None, "const_goal": False, "bias": False, "push": False,
            "lidar": LidarSimCfg.clean(),
        },
        {
            "name": "delay_20ms",
            "mu": 0.90, "solref": "0.012 1.0", "solimp": "0.95 0.99 0.001",
            "delay_ms": 20.0, "payload_kg": 0.0, "com_z_m": 0.00,
            "jfric": None, "jarm": None, "const_goal": False, "bias": False, "push": False,
            "lidar": LidarSimCfg.clean(),
        },
        {
            "name": "low_friction",
            "mu": 0.35, "solref": "0.012 1.0", "solimp": "0.95 0.99 0.001",
            "delay_ms": 0.0, "payload_kg": 0.0, "com_z_m": 0.00,
            "jfric": None, "jarm": None, "const_goal": False, "bias": False, "push": False,
            "lidar": LidarSimCfg.clean(),
        },
        {
            "name": "soft_contact_gravel",
            "mu": 0.55, "solref": "0.04 0.85", "solimp": "0.85 0.95 0.005",
            "delay_ms": 0.0, "payload_kg": 0.0, "com_z_m": 0.00,
            "jfric": None, "jarm": None, "const_goal": False, "bias": False, "push": False,
            "lidar": LidarSimCfg.clean(),
        },
        {
            "name": "bouncy_hard_contact",
            "mu": 0.90, "solref": "0.008 0.55", "solimp": "0.95 0.99 0.001",
            "delay_ms": 0.0, "payload_kg": 0.0, "com_z_m": 0.00,
            "jfric": None, "jarm": None, "const_goal": False, "bias": False, "push": False,
            "lidar": LidarSimCfg.clean(),
        },
        {
            "name": "payload_10kg",
            "mu": 0.90, "solref": "0.012 1.0", "solimp": "0.95 0.99 0.001",
            "delay_ms": 0.0, "payload_kg": 10.0, "com_z_m": 0.05,
            "jfric": None, "jarm": None, "const_goal": False, "bias": False, "push": False,
            "lidar": LidarSimCfg.clean(),
        },
        {
            "name": "sensor_bias",
            "mu": 0.90, "solref": "0.012 1.0", "solimp": "0.95 0.99 0.001",
            "delay_ms": 0.0, "payload_kg": 0.0, "com_z_m": 0.00,
            "jfric": None, "jarm": None, "const_goal": False, "bias": True, "push": False,
            "lidar": LidarSimCfg.clean(),
        },
        {
            "name": "push_disturb",
            "mu": 0.90, "solref": "0.012 1.0", "solimp": "0.95 0.99 0.001",
            "delay_ms": 0.0, "payload_kg": 0.0, "com_z_m": 0.00,
            "jfric": None, "jarm": None, "const_goal": False, "bias": False, "push": True,
            "lidar": LidarSimCfg.clean(),
        },
        {
            "name": "lidar_severe_dropout",
            "mu": 0.90, "solref": "0.012 1.0", "solimp": "0.95 0.99 0.001",
            "delay_ms": 0.0, "payload_kg": 0.0, "com_z_m": 0.00,
            "jfric": None, "jarm": None, "const_goal": False, "bias": False, "push": False,
            "lidar": LidarSimCfg.severe_dropout(),
        },
        {
            "name": "raw_stiction",
            "mu": 0.85, "solref": "0.012 1.0", "solimp": "0.95 0.99 0.001",
            "delay_ms": 10.0, "payload_kg": 0.0, "com_z_m": 0.00,
            "jfric": 0.30, "jarm": 0.02, "const_goal": True, "bias": False, "push": False,
            "lidar": LidarSimCfg.clean(),
        },
        {
            "name": "combined_real",
            "mu": 0.50, "solref": "0.025 0.90", "solimp": "0.90 0.97 0.003",
            "delay_ms": 10.0, "payload_kg": 6.0, "com_z_m": 0.03,
            "jfric": None, "jarm": None, "const_goal": True, "bias": True, "push": False,
            "lidar": LidarSimCfg.realistic(),
        },
    ]


# ---------------------------------------------------------------------------
# 7. Interactive passive 3D MuJoCo viewer
# ---------------------------------------------------------------------------
def _lidar_cfg_for_mode(scan_mode: str) -> LidarSimCfg:
    key = scan_mode.strip().lower()
    if key == "clean":
        return LidarSimCfg.clean()
    if key == "realistic":
        return LidarSimCfg.realistic()
    if key == "severe":
        return LidarSimCfg.severe_dropout()
    raise ValueError(f"Unknown scan_mode '{scan_mode}' (expected clean|realistic|severe)")


def run_interactive_viewer(
    runner: OnnxPolicyRunner,
    xml_path: Path,
    terrain_name: str,
    terrain_scale: float,
    scan_mode: str,
    delay_ms: float,
    scenario_idx: int = 1,
    pivot_control: bool = False,
) -> None:
    if mujoco is None:
        raise ImportError("mujoco is required for --mode viewer.")
    from mujoco import viewer as mjviewer

    with tempfile.TemporaryDirectory() as tmp:
        terrain = build_terrain_numpy(terrain_name, scale=terrain_scale)
        env = B2WMuJoCoEnv(
            runner=runner,
            xml_path=xml_path,
            terrain=terrain,
            lidar_cfg=_lidar_cfg_for_mode(scan_mode),
            tex_tmp_dir=Path(tmp),
        )
        clips = build_eval_commands(terrain_name, runner.z_stand)
        cname, cmd_clip = clips[scenario_idx % len(clips)]
        lane_map = {name: xy for name, xy in (terrain.eval_lanes if terrain is not None else [])}
        x0, y0 = lane_map.get(cname, (0.0, 0.0))

        env.reset(x0=x0, y0=y0)
        delay_sub = max(0, min(int(round(delay_ms / (SIM_DT * 1000.0))), SUBSTEPS))
        a_prev = np.zeros(runner.act_dim, dtype=np.float32)
        step_i = 0
        print(
            f"[viewer] Scenario '{cname}' (terrain={terrain_name}, scan_mode={scan_mode}, "
            f"delay={delay_ms}ms, mass={env.info['total_mass_kg']:.2f}kg, xml={env.info['xml_used']})",
            flush=True,
        )
        with mjviewer.launch_passive(env.model, env.data) as v:
            while v.is_running():
                t0 = time.perf_counter()
                if step_i == 0 and pivot_control and cname in PIVOTS:
                    runner.start_pivot()
                s0 = env.read_state()
                scan = env.sample_scan(s0["p"], s0["R"])
                idxs = np.minimum(step_i + 1 + np.arange(runner.K), len(cmd_clip) - 1)
                a_cur, _, _ = runner.infer(
                    s0["q_leg"], s0["qd_leg"], s0["qd_whl"],
                    s0["w_b"].astype(np.float32), s0["g_b"],
                    cmd_clip[idxs].reshape(-1), scan=scan, phase_commands=cmd_clip[step_i:step_i + 2],
                    heading=math.atan2(s0["R"][1, 0], s0["R"][0, 0]), xy=s0["p"][:2],
                )
                env.step_control(a_cur, a_prev, delay_sub=delay_sub)
                a_prev = a_cur
                v.sync()
                step_i += 1
                if step_i >= len(cmd_clip) - 1:
                    step_i = 0
                    a_prev.fill(0.0)
                    env.reset(x0=x0, y0=y0)
                dt_sleep = CONTROL_DT - (time.perf_counter() - t0)
                if dt_sleep > 0:
                    time.sleep(dt_sleep)


# ---------------------------------------------------------------------------
# 8. Main CLI (14-condition full_bench, single suite, or interactive viewer)
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo + ONNX Runtime Sim2Sim verifier for SuperMimic Unitree B2-W")
    parser.add_argument("--onnx", type=str, required=True, help="Path to exported policy .onnx")
    parser.add_argument("--meta", type=str, default=None, help="Optional deployment .json metadata path")
    parser.add_argument("--xml", type=str, default=str(DEFAULT_XML), help="Path to B2-W MJCF XML")
    parser.add_argument("--label", type=str, default="B2-W LiDAR-Scan")
    parser.add_argument("--mode", type=str, default="full_bench", choices=["full_bench", "single", "viewer"])
    parser.add_argument(
        "--terrain",
        type=str,
        default="eval_b2w",
        choices=["flat", "eval_b2w", "playground_diversity"],
    )
    parser.add_argument("--terrain_scale", type=float, default=1.0)
    parser.add_argument("--scan_mode", type=str, default="clean", choices=["clean", "realistic", "severe"])
    parser.add_argument("--delay_ms", type=float, default=0.0)
    parser.add_argument("--mu", type=float, default=0.90)
    parser.add_argument("--payload_kg", type=float, default=0.0)
    parser.add_argument("--scenario", type=int, default=1, help="Scenario index for --mode viewer")
    parser.add_argument("--video", type=int, default=1, choices=[0, 1])
    parser.add_argument("--out_dir", type=str, default=str(REPO / "eval_sim2sim_mujoco"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wheel_align", action="store_true", help="Blend mirrored actions on flat straight travel")
    parser.add_argument("--pivot_control", action="store_true", help="Use pose feedback and symmetry on in-place pivots")
    parser.add_argument("--pivot_checks", action="store_true", help="Run reverse, 90-degree and stop/reverse checks")
    args = parser.parse_args()
    if args.pivot_checks and (args.mode != "single" or args.terrain != "eval_b2w"):
        parser.error("--pivot_checks requires --mode single --terrain eval_b2w")

    xml_path = Path(args.xml)
    runner = OnnxPolicyRunner(args.onnx, args.meta, wheel_align=args.wheel_align)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "viewer":
        run_interactive_viewer(
            runner, xml_path, args.terrain, args.terrain_scale, args.scan_mode, args.delay_ms, args.scenario, args.pivot_control
        )
        return

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)

        if args.mode == "single":
            terrain = build_terrain_numpy(args.terrain, scale=args.terrain_scale)
            env = B2WMuJoCoEnv(
                runner=runner,
                xml_path=xml_path,
                terrain=terrain,
                mu=args.mu,
                payload_kg=args.payload_kg,
                lidar_cfg=_lidar_cfg_for_mode(args.scan_mode),
                tex_tmp_dir=tmp_dir,
                seed=args.seed,
            )
            if terrain is not None:
                hf_err = env.verify_hfield_parity()
                print(f"[sim2sim] {args.terrain} hfield raycast parity max_err = {hf_err:.2e} m", flush=True)
            res = run_suite_mujoco(
                env,
                args.terrain,
                pivot_control=args.pivot_control, check_pivots=args.pivot_checks,
                delay_ms=args.delay_ms,
                label=args.label,
                record_video=(out_dir / "eval_video.mp4") if args.video else None,
                frames_dir=(out_dir / "frames") if args.video else None,
                curves_path=out_dir / "eval_curves.png",
                seed=args.seed,
            )
            (out_dir / "eval_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            o = res["_overall"]
            print(
                f"[sim2sim] {args.label} ({args.terrain}, scan={args.scan_mode}, delay={args.delay_ms:.0f}ms, "
                f"xml={env.info['xml_used']}, mass={env.info['total_mass_kg']:.2f}kg) | "
                f"surv={o['survival_rate']*100:.0f}% | vx={o['vx_rmse']:.3f} wz={o['wz_rmse']:.3f} | "
                f"z_err={o['z_mount_smooth_rmse']*100:.2f}cm | tilt={o['tilt_rms_deg']:.2f}deg | "
                f"a_mount_z={o['a_mount_z_rms']:.3f} (p95={o['a_mount_p95']:.2f}) | "
                f"hip={o['hip_dev_rms_deg']:.2f}(max {o['hip_dev_max_deg']:.1f}) | "
                f"ort={o['onnx_infer_ms_mean']:.2f}ms",
                flush=True,
            )
            return

        # Full cross-engine benchmark suite:
        #   1. Flat regression (5 dynamic clips)
        #   2. Primary eval_b2w s=1.0 (7 lanes, video + keyframes + eval_curves.png)
        #   3. Out-of-distribution playground_diversity (5 lanes + eval_curves_playground.png)
        #   4. 0 / 5 / 10 / 15 / 20 ms latency sweep on eval_b2w s=1.0
        #   5. 14-condition Sim2Sim stress & contact/LiDAR robustness suite on eval_b2w s=1.0
        summary: dict[str, Any] = {
            "label": args.label,
            "robot": "unitree_b2w",
            "onnx": str(Path(args.onnx).name),
            "scan_dim": runner.scan_dim,
            "mujoco_version": mujoco.__version__,
            "onnxruntime_version": ort.__version__,
            "sim_dt": SIM_DT,
            "control_dt": CONTROL_DT,
        }

        # 1. Flat regression
        env_flat = B2WMuJoCoEnv(runner=runner, xml_path=xml_path, terrain=None, tex_tmp_dir=tmp_dir, seed=args.seed)
        summary["total_mass_kg"] = env_flat.info["total_mass_kg"]
        summary["xml_used"] = env_flat.info["xml_used"]
        summary["has_visual_meshes"] = env_flat.info["has_meshes"]
        print(
            f"[sim2sim] built B2-W MJCF ({env_flat.info['xml_used']}): "
            f"total_mass={env_flat.info['total_mass_kg']:.3f} kg, meshes={env_flat.info['has_meshes']}, "
            f"scan_dim={runner.scan_dim}",
            flush=True,
        )
        res_flat = run_suite_mujoco(
            env_flat,
            "flat",
            label=f"{args.label} (MuJoCo Flat)",
            curves_path=out_dir / "eval_curves_flat.png",
            seed=args.seed,
        )
        summary["flat"] = res_flat
        o = res_flat["_overall"]
        print(
            f"[sim2sim] FLAT (5)       | surv={o['survival_rate']*100:5.1f}% | vx={o['vx_rmse']:.3f} wz={o['wz_rmse']:.3f} | "
            f"tilt={o['tilt_rms_deg']:.2f}deg | az={o['a_mount_z_rms']:.3f} | hip={o['hip_dev_rms_deg']:.2f}(max {o['hip_dev_max_deg']:.1f}) | "
            f"PSD={o['az_psd']['lt2Hz']:.3f}/{o['az_psd']['2_8Hz']:.3f}/{o['az_psd']['8_25Hz']:.3f} | ort={o['onnx_infer_ms_mean']:.2f}ms",
            flush=True,
        )

        # 2. Primary eval_b2w s=1.0 (7 lanes) + video + keyframes + curves
        t_b2w = build_eval_b2w_numpy(scale=1.0)
        env_b2w = B2WMuJoCoEnv(runner=runner, xml_path=xml_path, terrain=t_b2w, tex_tmp_dir=tmp_dir, seed=args.seed)
        hf_err = env_b2w.verify_hfield_parity()
        summary["hfield_raycast_max_err_m"] = hf_err
        print(f"[sim2sim] eval_b2w(s=1.0) hfield raycast parity max_err = {hf_err:.2e} m", flush=True)

        res_b2w = run_suite_mujoco(
            env_b2w,
            "eval_b2w",
            pivot_control=args.pivot_control,
            label=f"{args.label} (MuJoCo eval_b2w)",
            record_video=(out_dir / "eval_video.mp4") if args.video else None,
            frames_dir=(out_dir / "frames") if args.video else None,
            curves_path=out_dir / "eval_curves.png",
            seed=args.seed,
        )
        summary["eval_b2w_s10"] = res_b2w
        o = res_b2w["_overall"]
        print(
            f"[sim2sim] EVAL_B2W (7)   | surv={o['survival_rate']*100:5.1f}% | vx={o['vx_rmse']:.3f} wz={o['wz_rmse']:.3f} | "
            f"z_err={o['z_mount_smooth_rmse']*100:.2f}cm | tilt={o['tilt_rms_deg']:.2f}deg | az={o['a_mount_z_rms']:.3f} | "
            f"hip={o['hip_dev_rms_deg']:.2f}(max {o['hip_dev_max_deg']:.1f}) | leg_sym={o['leg_sym_rms_deg']:.2f}deg | "
            f"PSD={o['az_psd']['lt2Hz']:.3f}/{o['az_psd']['2_8Hz']:.3f}/{o['az_psd']['8_25Hz']:.3f}",
            flush=True,
        )

        # 3. Out-of-distribution playground_diversity (5 lanes)
        t_pg = build_playground_diversity_numpy(scale=1.0)
        env_pg = B2WMuJoCoEnv(runner=runner, xml_path=xml_path, terrain=t_pg, tex_tmp_dir=tmp_dir, seed=args.seed)
        pg_err = env_pg.verify_hfield_parity()
        summary["playground_hfield_max_err_m"] = pg_err
        res_pg = run_suite_mujoco(
            env_pg,
            "playground_diversity",
            label=f"{args.label} (MuJoCo Playground)",
            curves_path=out_dir / "eval_curves_playground.png",
            seed=args.seed,
        )
        summary["playground_diversity"] = res_pg
        o = res_pg["_overall"]
        print(
            f"[sim2sim] PLAYGROUND (5) | surv={o['survival_rate']*100:5.1f}% | vx={o['vx_rmse']:.3f} wz={o['wz_rmse']:.3f} | "
            f"z_err={o['z_mount_smooth_rmse']*100:.2f}cm | tilt={o['tilt_rms_deg']:.2f}deg | az={o['a_mount_z_rms']:.3f} | "
            f"hip={o['hip_dev_rms_deg']:.2f}(max {o['hip_dev_max_deg']:.1f})",
            flush=True,
        )

        # 4. Exact 0 / 5 / 10 / 15 / 20 ms latency sweep
        delay_sweep: dict[str, dict[str, Any]] = {}
        print("[sim2sim] === 0-20 ms Latency Sweep (MuJoCo eval_b2w s=1.0) ===", flush=True)
        for d_ms in (0.0, 5.0, 10.0, 15.0, 20.0):
            r_d = run_suite_mujoco(env_b2w, "eval_b2w", delay_ms=d_ms, seed=args.seed, pivot_control=args.pivot_control)
            od = r_d["_overall"]
            delay_sweep[f"{int(d_ms)}ms"] = od
            print(
                f"  delay={int(d_ms):2d}ms | surv={od['survival_rate']*100:5.1f}% | az={od['a_mount_z_rms']:.3f} | "
                f"vx={od['vx_rmse']:.3f} wz={od['wz_rmse']:.3f} | tilt={od['tilt_rms_deg']:.2f}deg | "
                f"hip_max={od['hip_dev_max_deg']:.1f}deg | "
                f"PSD={od['az_psd']['lt2Hz']:.3f}/{od['az_psd']['2_8Hz']:.3f}/{od['az_psd']['8_25Hz']:.3f}",
                flush=True,
            )
        summary["delay_sweep"] = delay_sweep

        # 5. 14-Condition Cross-Engine Sim2Sim Stress & Robustness Suite
        stress_specs = build_14_stress_specs()
        stress_out: dict[str, dict[str, Any]] = {}
        print("[sim2sim] === 14-Condition MuJoCo Sim2Sim Stress Suite (eval_b2w s=1.0) ===", flush=True)
        for sc in stress_specs:
            env_sc = B2WMuJoCoEnv(
                runner=runner,
                xml_path=xml_path,
                terrain=t_b2w,
                mu=sc["mu"],
                contact_solref=sc["solref"],
                contact_solimp=sc["solimp"],
                payload_kg=sc["payload_kg"],
                com_z_m=sc["com_z_m"],
                joint_frictionloss=sc["jfric"],
                joint_armature=sc["jarm"],
                lidar_cfg=sc["lidar"],
                tex_tmp_dir=tmp_dir,
                seed=args.seed,
            )
            sc_curves = (out_dir / "eval_curves_realistic_lidar.png") if sc["name"] == "realistic_lidar" else None
            r_sc = run_suite_mujoco(
                env_sc,
                "eval_b2w",
                pivot_control=args.pivot_control,
                delay_ms=sc["delay_ms"],
                const_goal=sc["const_goal"],
                sensor_bias=sc["bias"],
                push=sc["push"],
                label=f"{args.label} ({sc['name']})",
                curves_path=sc_curves,
                seed=args.seed,
            )
            os_c = r_sc["_overall"]
            stress_out[sc["name"]] = os_c
            print(
                f"  {sc['name']:22s} | surv={os_c['survival_rate']*100:5.1f}% | vx={os_c['vx_rmse']:.3f} wz={os_c['wz_rmse']:.3f} | "
                f"tilt={os_c['tilt_rms_deg']:.2f}deg | az={os_c['a_mount_z_rms']:.3f} p95={os_c['a_mount_p95']:.2f} | "
                f"hip={os_c['hip_dev_rms_deg']:.2f}(max {os_c['hip_dev_max_deg']:4.1f}) | "
                f"PSD={os_c['az_psd']['lt2Hz']:.3f}/{os_c['az_psd']['2_8Hz']:.3f}/{os_c['az_psd']['8_25Hz']:.3f}",
                flush=True,
            )
        summary["stress_suite"] = stress_out

        out_json = out_dir / "sim2sim_summary.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[sim2sim] saved full 14-condition benchmark JSON: {out_json}", flush=True)


if __name__ == "__main__":
    main()
