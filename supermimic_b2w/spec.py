# SPDX-License-Identifier: MIT
"""Unitree B2-W robot specification, joint indexing, and official URDF actuator/sensor constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - allow pure-NumPy metadata inspection without torch
    torch = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import torch as _torch

# Timing (200 Hz PhysX, 50 Hz RL control)
SIM_DT = 0.005
DECIMATION = 4
CONTROL_DT = SIM_DT * DECIMATION  # 0.02 s

# Official Unitree B2-W actuator parameters (aligned with unitree_ros b2w_description.urdf):
#   hip:    firm lateral PD (KP=200, KD=5.0) to support 82.4 kg chassis without sideways splay;
#           effort=200 Nm, vel=23 rad/s
#   thigh:  compliant active-suspension PD (KP=150, KD=4.0); effort=200 Nm, vel=23 rad/s
#   calf:   compliant active-suspension PD (KP=150, KD=4.0); effort=320 Nm, vel=14 rad/s
#   wheels: velocity-controlled (KP=0, KD=1.0); effort=20 Nm, vel=50 rad/s
KP_HIP = 200.0
KD_HIP = 5.0
EFFORT_LIMIT_HIP = 200.0
VEL_LIMIT_HIP = 23.0
ARMATURE_HIP = 0.0

KP_THIGH = 150.0
KD_THIGH = 4.0
EFFORT_LIMIT_THIGH = 200.0
VEL_LIMIT_THIGH = 23.0
ARMATURE_THIGH = 0.0

KP_CALF = 150.0
KD_CALF = 4.0
EFFORT_LIMIT_CALF = 320.0
VEL_LIMIT_CALF = 14.0
ARMATURE_CALF = 0.0

# Legacy scalar aliases kept for backward compatibility
KP_LEG = KP_THIGH
KD_LEG = KD_THIGH
EFFORT_LIMIT_LEG = EFFORT_LIMIT_THIGH
VEL_LIMIT_LEG = VEL_LIMIT_THIGH

KD_WHEEL = 1.0
EFFORT_LIMIT_WHEEL = 20.0
WHEEL_VEL_LIMIT = 50.0
ARMATURE_WHEEL = 0.0

JOINT_FRICTION_LEG = 0.02
JOINT_FRICTION_WHEEL = 0.01

# Action scaling:
#   hip:   +/-0.36 rad max (ACTION_SCALE_HIP=0.12 * ACTION_CLIP=3.0) cancels ~31 Nm gravity sag cleanly
#   leg:   +/-0.90 rad max (ACTION_SCALE_LEG=0.30 * ACTION_CLIP=3.0) full stroke over 5-10 cm thresholds
#   wheel: +/-36.0 rad/s max (ACTION_SCALE_WHEEL=12.0 * ACTION_CLIP=3.0, <= 50 rad/s motor ceiling)
ACTION_SCALE_HIP = 0.12
ACTION_SCALE_LEG = 0.30
ACTION_SCALE_WHEEL = 12.0
ACTION_CLIP = 3.0

# Nominal standing and reset heights [m] (default pose thigh=0.8, calf=-1.5 gives z_touch=0.6244 m;
# z_reset >= 0.63 guarantees +5.6 mm wheel-above-ground spawn clearance on hfield/trimesh terrains)
Z_STAND_DEFAULT = 0.56
Z_RESET_DEFAULT = 0.63

# Route-2 hybrid turning: gentle diagonal trot stepping during in-place pivot (|vx| ~ 0, |wz| > 0.2)
PIVOT_STEP_FREQ = 1.6        # Hz
PIVOT_STEP_HEIGHT = 0.045    # m target wheel clearance during pivot swing


def compute_pivot_gate(vx_cmd, wz_cmd):
    """Smooth gate in [0, 1]: 1.0 during in-place pivot (|vx|<=0.08, |wz|>=0.35), 0.0 at standstill or cruise."""
    if torch is not None and (torch.is_tensor(vx_cmd) or torch.is_tensor(wz_cmd)):
        vx_t = vx_cmd if torch.is_tensor(vx_cmd) else torch.as_tensor(vx_cmd, device=wz_cmd.device, dtype=wz_cmd.dtype)
        wz_t = wz_cmd if torch.is_tensor(wz_cmd) else torch.as_tensor(wz_cmd, device=vx_t.device, dtype=vx_t.dtype)
        g_w = ((wz_t.abs() - 0.15) / (0.35 - 0.15)).clamp(0.0, 1.0)
        g_v = ((0.25 - vx_t.abs()) / (0.25 - 0.08)).clamp(0.0, 1.0)
        return g_w * g_v
    import numpy as np

    vx_a = np.asarray(vx_cmd, dtype=np.float64)
    wz_a = np.asarray(wz_cmd, dtype=np.float64)
    g_w = np.clip((np.abs(wz_a) - 0.15) / (0.35 - 0.15), 0.0, 1.0)
    g_v = np.clip((0.25 - np.abs(vx_a)) / (0.25 - 0.08), 0.0, 1.0)
    out = g_w * g_v
    return float(out) if out.ndim == 0 else out

# Future Kinova Gen3 arm mount reference point in `base_link` frame [m].
# Minimizing linear + angular acceleration at this point directly stabilizes a future top-mounted arm.
DEFAULT_BACK_OFFSET = (0.1635, 0.0, 0.1198)

# Official B2-W onboard sensor extrinsics relative to `base_link` [m] (from unitree_ros b2w_description.urdf)
LIDAR_OFFSET_B = (0.34218, 0.0, 0.17851)
FRONT_DEPTH_CAM_OFFSET_B = (0.42161, 0.025, 0.061851)
REAR_DEPTH_CAM_OFFSET_B = (-0.42244, -0.025, 0.038026)
IMU_OFFSET_B = (0.0, -0.02341, 0.04927)

# Official B2-W kinematic geometry (from unitree_ros/robots/b2w_description/urdf/b2w_description.urdf)
# Leg order for wheel forward kinematics: FL, FR, RL, RR
LEG_PREFIXES = ("FL", "FR", "RL", "RR")
HIP_OFFSETS_B = (
    (0.3285, 0.072, 0.0),    # FL
    (0.3285, -0.072, 0.0),   # FR
    (-0.3285, 0.072, 0.0),   # RL
    (-0.3285, -0.072, 0.0),  # RR
)
THIGH_Y_OFFSET = 0.11973      # hip -> thigh lateral offset [m]
WHEEL_Y_EXTRA = 0.04582       # thigh/calf -> wheel center extra lateral offset [m]
THIGH_LENGTH = 0.3500         # thigh -> calf [m]
CALF_LENGTH = 0.3500          # calf -> foot_joint axle [m]
WHEEL_RADIUS = 0.1129         # effective wheel tire radius [m]
WHEEL_HALF_WIDTH = 0.0250     # wheel half thickness [m]

# Official URDF joint position limits [rad] and total bare-robot mass [kg]
URDF_LIMIT_HIP = (-0.87, 0.87)
URDF_LIMIT_THIGH = (-0.94, 4.69)
URDF_LIMIT_CALF = (-2.82, -0.43)
NOMINAL_TOTAL_MASS = 82.42

# Default canonical joint ordering (used for CPU unit tests when Isaac Sim is not running)
CANONICAL_LEG_JOINTS = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)
CANONICAL_WHEEL_JOINTS = (
    "FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint",
)
CANONICAL_JOINTS = CANONICAL_LEG_JOINTS + CANONICAL_WHEEL_JOINTS

# Default standing joint angles (z_wheel_touch = 0.6244 m with THIGH=CALF=0.35, R=0.1129)
DEFAULT_JOINT_POS_MAP = {
    "hip": 0.0,
    "thigh": 0.8,
    "calf": -1.5,
    "foot": 0.0,
}


def default_sensor_extrinsics(
    back_offset: tuple[float, float, float] = DEFAULT_BACK_OFFSET,
) -> dict[str, list[float]]:
    return {
        "lidar": list(LIDAR_OFFSET_B),
        "front_depth_cam": list(FRONT_DEPTH_CAM_OFFSET_B),
        "rear_depth_cam": list(REAR_DEPTH_CAM_OFFSET_B),
        "imu": list(IMU_OFFSET_B),
        "arm_mount": [float(x) for x in back_offset],
    }


@dataclass
class RobotSpec:
    """Explicit separation between bounded leg positions (q) and all joint velocities (qd).

    Wheel angles rotate continuously without bound and MUST be excluded from `q_idx`
    so world-model state normalization and multi-step rollouts stay bounded.
    """

    joint_names: list[str]
    leg_idx: list[int]               # indices into articulation joints (12)
    wheel_idx: list[int]             # indices into articulation joints (4)
    q_idx: list[int]                 # indices kept in state.q (12 leg joints, NO wheels)
    qd_idx: list[int]                # indices kept in state.qd (12 leg + 4 wheel = 16)
    leg_action_scales: list[float]   # per-leg action scale (0.12 hip, 0.30 thigh/calf)
    hip_local_idx: list[int] = field(default_factory=list)       # indices into 12-dim q_leg (4)
    thigh_local_idx: list[int] = field(default_factory=list)     # indices into 12-dim q_leg (4)
    calf_local_idx: list[int] = field(default_factory=list)      # indices into 12-dim q_leg (4)
    leg_triplets: list[tuple[int, int, int]] = field(default_factory=list)  # [(hip,thigh,calf)] for FL,FR,RL,RR
    leg_kp: list[float] = field(default_factory=list)
    leg_kd: list[float] = field(default_factory=list)
    leg_effort_limit: list[float] = field(default_factory=list)
    leg_vel_limit: list[float] = field(default_factory=list)
    q_lo: _torch.Tensor | None = None
    q_hi: _torch.Tensor | None = None
    back_offset: tuple[float, float, float] = DEFAULT_BACK_OFFSET
    sim_dt: float = SIM_DT
    decimation: int = DECIMATION
    control_dt: float = CONTROL_DT
    wheel_vel_limit: float = WHEEL_VEL_LIMIT
    action_clip: float = ACTION_CLIP
    sensor_extrinsics: dict[str, list[float]] = field(default_factory=default_sensor_extrinsics)
    extra: dict = field(default_factory=dict)

    @property
    def nj(self) -> int:
        return len(self.joint_names)

    @property
    def nl(self) -> int:
        return len(self.leg_idx)

    @property
    def nw(self) -> int:
        return len(self.wheel_idx)

    @property
    def nq(self) -> int:
        return len(self.q_idx)

    @property
    def nd(self) -> int:
        return len(self.qd_idx)

    @property
    def na(self) -> int:
        return self.nl + self.nw

    def describe(self) -> str:
        hip_s = self.leg_action_scales[self.hip_local_idx[0]] if self.hip_local_idx else ACTION_SCALE_HIP
        calf_e = self.leg_effort_limit[self.calf_local_idx[0]] if self.calf_local_idx else EFFORT_LIMIT_CALF
        return (
            f"B2W RobotSpec: nj={self.nj} (legs={self.nl}, wheels={self.nw}) | "
            f"state q={self.nq} qd={self.nd} act={self.na} | "
            f"hip_scale={hip_s:.2f} calf_effort={calf_e:.1f}Nm | "
            f"r_mount={self.back_offset} | dt={self.control_dt:.3f}s"
        )

    def to_meta(self) -> dict:
        return {
            "robot": "unitree_b2w",
            "joint_names": list(self.joint_names),
            "leg_idx": list(self.leg_idx),
            "wheel_idx": list(self.wheel_idx),
            "q_idx": list(self.q_idx),
            "qd_idx": list(self.qd_idx),
            "leg_action_scales": list(self.leg_action_scales),
            "hip_local_idx": list(self.hip_local_idx),
            "thigh_local_idx": list(self.thigh_local_idx),
            "calf_local_idx": list(self.calf_local_idx),
            "leg_triplets": [list(t) for t in self.leg_triplets],
            "leg_kp": list(self.leg_kp),
            "leg_kd": list(self.leg_kd),
            "leg_effort_limit": list(self.leg_effort_limit),
            "leg_vel_limit": list(self.leg_vel_limit),
            "back_offset": list(self.back_offset),
            "sensor_extrinsics": {k: list(v) for k, v in self.sensor_extrinsics.items()},
            "z_stand_default": float(Z_STAND_DEFAULT),
            "z_reset_default": float(Z_RESET_DEFAULT),
            "pivot_step_freq": float(PIVOT_STEP_FREQ),
            "pivot_step_height": float(PIVOT_STEP_HEIGHT),
            "wheel_radius": float(WHEEL_RADIUS),
            "wheel_half_width": float(WHEEL_HALF_WIDTH),
            "sim_dt": float(self.sim_dt),
            "decimation": int(self.decimation),
            "control_dt": float(self.control_dt),
            "action_scale_wheel": float(ACTION_SCALE_WHEEL),
            "kd_wheel": float(KD_WHEEL),
            "effort_limit_wheel": float(EFFORT_LIMIT_WHEEL),
            "wheel_vel_limit": float(self.wheel_vel_limit),
            "action_clip": float(self.action_clip),
            "joint_friction": {
                "leg": float(JOINT_FRICTION_LEG),
                "wheel": float(JOINT_FRICTION_WHEEL),
            },
            "armature": {
                "hip": float(ARMATURE_HIP),
                "thigh": float(ARMATURE_THIGH),
                "calf": float(ARMATURE_CALF),
                "wheel": float(ARMATURE_WHEEL),
            },
        }


def is_wheel_joint(name: str) -> bool:
    return name.endswith("_foot_joint") or "wheel" in name.lower()


def build_spec(
    joint_names: Sequence[str],
    q_lo: _torch.Tensor | None = None,
    q_hi: _torch.Tensor | None = None,
    back_offset: tuple[float, float, float] = DEFAULT_BACK_OFFSET,
    hip_action_scale: float = ACTION_SCALE_HIP,
    leg_action_scale: float = ACTION_SCALE_LEG,
    kp_hip: float = KP_HIP,
    kd_hip: float = KD_HIP,
    kp_thigh: float = KP_THIGH,
    kd_thigh: float = KD_THIGH,
    kp_calf: float = KP_CALF,
    kd_calf: float = KD_CALF,
) -> RobotSpec:
    """Build RobotSpec directly from the articulation's runtime `joint_names`."""
    names = [str(n) for n in joint_names]
    leg_idx = [i for i, n in enumerate(names) if not is_wheel_joint(n)]
    wheel_idx = [i for i, n in enumerate(names) if is_wheel_joint(n)]
    if len(leg_idx) != 12 or len(wheel_idx) != 4:
        raise ValueError(
            f"Expected 12 leg joints and 4 wheel joints for B2-W, got "
            f"legs={len(leg_idx)} ({[names[i] for i in leg_idx]}), "
            f"wheels={len(wheel_idx)} ({[names[i] for i in wheel_idx]})."
        )

    leg_names = [names[i] for i in leg_idx]
    leg_scales: list[float] = []
    hip_local: list[int] = []
    thigh_local: list[int] = []
    calf_local: list[int] = []
    leg_kp: list[float] = []
    leg_kd: list[float] = []
    leg_effort: list[float] = []
    leg_vel: list[float] = []

    for loc, n in enumerate(leg_names):
        if "_hip_" in n:
            hip_local.append(loc)
            leg_scales.append(float(hip_action_scale))
            leg_kp.append(float(kp_hip))
            leg_kd.append(float(kd_hip))
            leg_effort.append(float(EFFORT_LIMIT_HIP))
            leg_vel.append(float(VEL_LIMIT_HIP))
        elif "_thigh_" in n:
            thigh_local.append(loc)
            leg_scales.append(float(leg_action_scale))
            leg_kp.append(float(kp_thigh))
            leg_kd.append(float(kd_thigh))
            leg_effort.append(float(EFFORT_LIMIT_THIGH))
            leg_vel.append(float(VEL_LIMIT_THIGH))
        elif "_calf_" in n:
            calf_local.append(loc)
            leg_scales.append(float(leg_action_scale))
            leg_kp.append(float(kp_calf))
            leg_kd.append(float(kd_calf))
            leg_effort.append(float(EFFORT_LIMIT_CALF))
            leg_vel.append(float(VEL_LIMIT_CALF))
        else:
            leg_scales.append(float(leg_action_scale))
            leg_kp.append(float(kp_thigh))
            leg_kd.append(float(kd_thigh))
            leg_effort.append(float(EFFORT_LIMIT_THIGH))
            leg_vel.append(float(VEL_LIMIT_THIGH))

    # Order-independent FL/FR/RL/RR -> (hip_loc, thigh_loc, calf_loc) lookup for wheel FK
    name_to_loc = {n: loc for loc, n in enumerate(leg_names)}
    triplets: list[tuple[int, int, int]] = []
    for pfx in LEG_PREFIXES:
        h_k, t_k, c_k = f"{pfx}_hip_joint", f"{pfx}_thigh_joint", f"{pfx}_calf_joint"
        if h_k in name_to_loc and t_k in name_to_loc and c_k in name_to_loc:
            triplets.append((name_to_loc[h_k], name_to_loc[t_k], name_to_loc[c_k]))

    # Keep state q = leg_idx order, state qd = leg_idx + wheel_idx order (matches action order!)
    q_idx = list(leg_idx)
    qd_idx = list(leg_idx) + list(wheel_idx)
    back_off = tuple(float(x) for x in back_offset)
    return RobotSpec(
        joint_names=names,
        leg_idx=leg_idx,
        wheel_idx=wheel_idx,
        q_idx=q_idx,
        qd_idx=qd_idx,
        leg_action_scales=leg_scales,
        hip_local_idx=hip_local,
        thigh_local_idx=thigh_local,
        calf_local_idx=calf_local,
        leg_triplets=triplets,
        leg_kp=leg_kp,
        leg_kd=leg_kd,
        leg_effort_limit=leg_effort,
        leg_vel_limit=leg_vel,
        q_lo=q_lo,
        q_hi=q_hi,
        back_offset=back_off,
        sensor_extrinsics=default_sensor_extrinsics(back_off),
    )


def default_joint_pos_for_names(joint_names: Sequence[str], device: str = "cpu") -> _torch.Tensor:
    if torch is None:
        raise ImportError("PyTorch is required for default_joint_pos_for_names().")
    vals = []
    for n in joint_names:
        if "_hip_" in n:
            vals.append(DEFAULT_JOINT_POS_MAP["hip"])
        elif "_thigh_" in n:
            vals.append(DEFAULT_JOINT_POS_MAP["thigh"])
        elif "_calf_" in n:
            vals.append(DEFAULT_JOINT_POS_MAP["calf"])
        else:
            vals.append(DEFAULT_JOINT_POS_MAP["foot"])
    return torch.tensor(vals, dtype=torch.float32, device=device)
