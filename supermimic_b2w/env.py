# SPDX-License-Identifier: MIT
"""Isaac Sim 5.1 / Isaac Lab 2.3 batched simulation environment for Unitree B2-W (LiDAR-Scan + 10-dim DR)."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass

from .mdp import MAX_STEP_REWARD, XI_DIM
from .rotations import mat_to_quat, quat_to_mat, so3_exp
from .terrain import SCAN_CLIP, ScanNoiseCfg
from .spec import (
    ACTION_SCALE_WHEEL,
    ARMATURE_CALF,
    ARMATURE_HIP,
    ARMATURE_THIGH,
    ARMATURE_WHEEL,
    DECIMATION,
    DEFAULT_JOINT_POS_MAP,
    EFFORT_LIMIT_CALF,
    EFFORT_LIMIT_HIP,
    EFFORT_LIMIT_THIGH,
    EFFORT_LIMIT_WHEEL,
    JOINT_FRICTION_LEG,
    JOINT_FRICTION_WHEEL,
    KD_CALF,
    KD_HIP,
    KD_THIGH,
    KD_WHEEL,
    KP_CALF,
    KP_HIP,
    KP_THIGH,
    PIVOT_STEP_FREQ,
    SIM_DT,
    VEL_LIMIT_CALF,
    VEL_LIMIT_HIP,
    VEL_LIMIT_THIGH,
    WHEEL_VEL_LIMIT,
    Z_RESET_DEFAULT,
    Z_STAND_DEFAULT,
    RobotSpec,
    compute_pivot_gate,
)
from .terrain import SCAN_X_OFFSETS, SCAN_Y_OFFSETS, TERRAIN_DIM

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFFICIAL_URDF_PATH = os.path.join(REPO_ROOT, "assets", "b2w_urdf", "b2w_description.urdf")
PRIMITIVE_URDF_PATH = os.path.join(REPO_ROOT, "assets", "b2w_urdf", "b2w_primitive.urdf")


def _t(v):
    return v.torch if hasattr(v, "torch") else v


def _urdf_meshes_ready(urdf_path: str) -> bool:
    """Return True iff every relative mesh referenced by `urdf_path` exists and is non-empty."""
    if not os.path.isfile(urdf_path):
        return False
    urdf_dir = os.path.dirname(os.path.abspath(urdf_path))
    meshes_dir = os.path.join(urdf_dir, "meshes")
    if not os.path.isdir(meshes_dir):
        return False
    try:
        with open(urdf_path, "r", encoding="utf-8", errors="ignore") as f:
            xml_text = f.read()
    except OSError:
        return False
    mesh_refs = re.findall(r'<mesh\s+[^>]*filename="([^"]+)"', xml_text)
    if not mesh_refs:
        return True
    for ref in mesh_refs:
        if ref.startswith("package://"):
            return False
        full = os.path.normpath(os.path.join(urdf_dir, ref))
        if not os.path.isfile(full) or os.path.getsize(full) == 0:
            return False
    return True


def resolve_b2w_urdf(urdf_path: str | None = None, prefer_primitive: bool = False) -> tuple[str, bool]:
    """Resolve the B2-W URDF path, falling back cleanly to `b2w_primitive.urdf` if meshes are absent.

    Returns:
        (resolved_path, uses_official_meshes)
    """
    if urdf_path is not None:
        p = os.path.abspath(urdf_path)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Requested B2-W URDF not found: {p}")
        return p, _urdf_meshes_ready(p)

    if not prefer_primitive and _urdf_meshes_ready(OFFICIAL_URDF_PATH):
        return OFFICIAL_URDF_PATH, True

    if os.path.isfile(PRIMITIVE_URDF_PATH):
        if not prefer_primitive:
            print(
                f"[env] Official B2-W meshes not found in {os.path.join(REPO_ROOT, 'assets', 'b2w_urdf', 'meshes')}; "
                f"falling back to {PRIMITIVE_URDF_PATH} (identical physics/inertia/colliders).",
                flush=True,
            )
        return PRIMITIVE_URDF_PATH, False

    if os.path.isfile(OFFICIAL_URDF_PATH):
        return OFFICIAL_URDF_PATH, False

    raise FileNotFoundError(
        f"Neither {OFFICIAL_URDF_PATH} nor {PRIMITIVE_URDF_PATH} exists. Check assets/b2w_urdf/."
    )


def make_material(
    friction: float = 1.0,
    combine_mode: str = "max",
    restitution: float = 0.0,
    restitution_combine_mode: str = "max",
) -> sim_utils.RigidBodyMaterialCfg:
    """Rigid-body contact material.

    During DR (`combine_mode='min'`, ground `friction >= max_dr_mu`, ground `restitution = 0.0`,
    `restitution_combine_mode='max'`), each environment's per-robot shape friction and restitution
    directly control the effective ground-wheel contact properties.
    """
    return sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode=combine_mode,
        restitution_combine_mode=restitution_combine_mode,
        static_friction=float(friction),
        dynamic_friction=float(friction),
        restitution=float(restitution),
    )


def make_sim_cfg(
    device: str,
    friction: float = 1.0,
    combine_mode: str = "max",
    restitution: float = 0.0,
    restitution_combine_mode: str = "max",
) -> sim_utils.SimulationCfg:
    return sim_utils.SimulationCfg(
        dt=SIM_DT,
        render_interval=DECIMATION,
        device=device,
        physics_material=make_material(
            friction,
            combine_mode=combine_mode,
            restitution=restitution,
            restitution_combine_mode=restitution_combine_mode,
        ),
    )


def make_b2w_robot_cfg(
    kp_hip: float = KP_HIP,
    kd_hip: float = KD_HIP,
    kp_thigh: float = KP_THIGH,
    kd_thigh: float = KD_THIGH,
    kp_calf: float = KP_CALF,
    kd_calf: float = KD_CALF,
    use_armature: bool = True,
    urdf_path: str | None = None,
    prefer_primitive: bool = False,
) -> ArticulationCfg:
    """Self-contained Unitree B2-W ArticulationCfg loaded via Isaac Lab `UrdfFileCfg` (zero `robot_lab` dependency).

    Uses official B2-W kinematics, 82.42 kg merged inertia, smooth cylindrical wheel colliders,
    split `DCMotorCfg` (`hip`, `thigh`, `calf`) + velocity `ImplicitActuatorCfg` (`wheels`).
    """
    resolved_urdf, _ = resolve_b2w_urdf(urdf_path=urdf_path, prefer_primitive=prefer_primitive)
    a_hip = ARMATURE_HIP if use_armature else 0.0
    a_thigh = ARMATURE_THIGH if use_armature else 0.0
    a_calf = ARMATURE_CALF if use_armature else 0.0
    a_wheel = ARMATURE_WHEEL if use_armature else 0.0
    f_leg = JOINT_FRICTION_LEG if use_armature else 0.0
    f_wheel = JOINT_FRICTION_WHEEL if use_armature else 0.0

    jd_cls = sim_utils.UrdfFileCfg.JointDriveCfg
    joint_drive_cfg = jd_cls(
        drive_type="force",
        target_type="none",
        gains=jd_cls.PDGainsCfg(stiffness=0.0, damping=0.0),
    )

    spawn_cfg = sim_utils.UrdfFileCfg(
        asset_path=resolved_urdf,
        fix_base=False,
        merge_fixed_joints=True,
        make_instanceable=True,
        self_collision=False,
        activate_contact_sensors=False,
        joint_drive=joint_drive_cfg,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    )

    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=spawn_cfg,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, Z_RESET_DEFAULT),
            joint_pos={
                ".*_hip_joint": float(DEFAULT_JOINT_POS_MAP["hip"]),
                ".*_thigh_joint": float(DEFAULT_JOINT_POS_MAP["thigh"]),
                ".*_calf_joint": float(DEFAULT_JOINT_POS_MAP["calf"]),
                ".*_foot_joint": float(DEFAULT_JOINT_POS_MAP["foot"]),
            },
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.9,
        actuators={
            "hip": DCMotorCfg(
                joint_names_expr=[".*_hip_joint"],
                effort_limit=EFFORT_LIMIT_HIP,
                saturation_effort=EFFORT_LIMIT_HIP,
                velocity_limit=VEL_LIMIT_HIP,
                stiffness=float(kp_hip),
                damping=float(kd_hip),
                armature=a_hip,
                friction=f_leg,
            ),
            "thigh": DCMotorCfg(
                joint_names_expr=[".*_thigh_joint"],
                effort_limit=EFFORT_LIMIT_THIGH,
                saturation_effort=EFFORT_LIMIT_THIGH,
                velocity_limit=VEL_LIMIT_THIGH,
                stiffness=float(kp_thigh),
                damping=float(kd_thigh),
                armature=a_thigh,
                friction=f_leg,
            ),
            "calf": DCMotorCfg(
                joint_names_expr=[".*_calf_joint"],
                effort_limit=EFFORT_LIMIT_CALF,
                saturation_effort=EFFORT_LIMIT_CALF,
                velocity_limit=VEL_LIMIT_CALF,
                stiffness=float(kp_calf),
                damping=float(kd_calf),
                armature=a_calf,
                friction=f_leg,
            ),
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=[".*_foot_joint"],
                effort_limit_sim=EFFORT_LIMIT_WHEEL,
                velocity_limit_sim=WHEEL_VEL_LIMIT,
                stiffness=0.0,
                damping=KD_WHEEL,
                armature=a_wheel,
                friction=f_wheel,
            ),
        },
    )


def _bind_terrain_vertex_color_material(mesh_prim_path: str = "/World/ground/mesh") -> None:
    """Bind a matte UsdPreviewSurface reading `primvars:displayColor` so RTX renders vertex colors cleanly."""
    try:
        import omni.usd
        from pxr import Sdf, UsdShade

        stage = omni.usd.get_context().get_stage()
        mesh_prim = stage.GetPrimAtPath(mesh_prim_path)
        if not mesh_prim.IsValid():
            return
        mat_path = "/World/ground/terrainDisplayMat"
        mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.88)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set((0.06, 0.06, 0.06))

        reader = UsdShade.Shader.Define(stage, f"{mat_path}/DisplayColorReader")
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
        reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set((0.20, 0.22, 0.25))
        color_out = reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)

        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh_prim).Bind(mat)
    except Exception as e:  # noqa: BLE001
        print(f"[env] vertex-color terrain material setup skipped ({e})", flush=True)


def make_scene_cfg(
    num_envs: int,
    robot_cfg,
    env_spacing: float = 2.5,
    friction: float = 1.0,
    use_ground_plane: bool = True,
    friction_combine: str = "max",
    restitution: float = 0.0,
    restitution_combine: str = "max",
):
    dome_cfg = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=450.0, color=(0.36, 0.44, 0.56)),
    )
    sun_cfg = AssetBaseCfg(
        prim_path="/World/sun",
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.844818, -0.125478, 0.468290, 0.226368)),
        spawn=sim_utils.DistantLightCfg(intensity=2400.0, color=(1.0, 0.96, 0.90), angle=1.5),
    )
    if use_ground_plane:
        @configclass
        class _B2WSceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(
                prim_path="/World/ground",
                spawn=sim_utils.GroundPlaneCfg(
                    size=(400.0, 400.0),
                    color=(0.18, 0.21, 0.25),
                    physics_material=make_material(
                        friction,
                        combine_mode=friction_combine,
                        restitution=restitution,
                        restitution_combine_mode=restitution_combine,
                    ),
                ),
            )
            light = dome_cfg
            sun = sun_cfg
            robot = robot_cfg
    else:
        @configclass
        class _B2WSceneCfg(InteractiveSceneCfg):
            light = dome_cfg
            sun = sun_cfg
            robot = robot_cfg

    kwargs = dict(num_envs=num_envs, env_spacing=env_spacing, replicate_physics=True)
    try:
        return _B2WSceneCfg(**kwargs, filter_collisions=True)
    except TypeError:
        return _B2WSceneCfg(**kwargs)


def make_world(
    sim_cfg,
    num_envs: int,
    env_spacing: float = 2.5,
    friction: float = 1.0,
    terrain=None,
    friction_combine: str = "max",
    restitution: float = 0.0,
    restitution_combine: str = "max",
    kp_hip: float = KP_HIP,
    kd_hip: float = KD_HIP,
    kp_thigh: float = KP_THIGH,
    kd_thigh: float = KD_THIGH,
    kp_calf: float = KP_CALF,
    kd_calf: float = KD_CALF,
    use_armature: bool = True,
    urdf_path: str | None = None,
    prefer_primitive: bool = False,
    wheel_contacts: bool = False,
):
    robot_cfg = make_b2w_robot_cfg(
        kp_hip=kp_hip,
        kd_hip=kd_hip,
        kp_thigh=kp_thigh,
        kd_thigh=kd_thigh,
        kp_calf=kp_calf,
        kd_calf=kd_calf,
        use_armature=use_armature,
        urdf_path=urdf_path,
        prefer_primitive=prefer_primitive,
    )
    sim = SimulationContext(sim_cfg)
    if terrain is not None:
        from isaaclab.terrains.utils import create_prim_from_mesh

        mesh = terrain.to_trimesh()
        create_prim_from_mesh(
            "/World/ground",
            mesh,
            physics_material=make_material(
                friction,
                combine_mode=friction_combine,
                restitution=restitution,
                restitution_combine_mode=restitution_combine,
            ),
        )
        _bind_terrain_vertex_color_material("/World/ground/mesh")
    scene_cfg = make_scene_cfg(
        num_envs,
        robot_cfg,
        env_spacing=env_spacing,
        friction=friction,
        use_ground_plane=(terrain is None),
        friction_combine=friction_combine,
        restitution=restitution,
        restitution_combine=restitution_combine,
    )
    if wheel_contacts:
        from isaaclab.sensors import ContactSensorCfg

        scene_cfg.robot.spawn.activate_contact_sensors = True
        scene_cfg.wheel_contacts = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*_foot")
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    return sim, scene, scene["robot"]


@torch.no_grad()
def measure_stand_height(
    sim,
    scene,
    robot,
    spec: RobotSpec,
    z_init: float = Z_RESET_DEFAULT,
    steps: int = 100,
    tail: int = 30,
    verbose: bool = True,
) -> tuple[float, float, torch.Tensor]:
    """Hold default standing pose with zero wheel velocity and measure settled root height."""
    N = int(getattr(robot, "num_instances", 1))
    dev = str(getattr(robot, "device", "cuda:0"))
    org = scene.env_origins
    default_q = _t(robot.data.default_joint_pos)[0].clone()
    q = default_q.unsqueeze(0).repeat(N, 1)
    qd = torch.zeros_like(q)

    pose = torch.zeros(N, 7, device=dev)
    pose[:, :3] = org
    pose[:, 2] = org[:, 2] + float(z_init)
    pose[:, 3] = 1.0
    robot.write_root_pose_to_sim(pose, env_ids=None)
    robot.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), env_ids=None)
    robot.write_joint_state_to_sim(q, qd, None, None)
    scene.update(0.0)

    leg_ids = list(spec.leg_idx)
    wheel_ids = list(spec.wheel_idx)
    leg_t = torch.tensor(leg_ids, dtype=torch.long, device=dev)
    default_leg = default_q[leg_t].unsqueeze(0).expand(N, -1)
    zero_wheel = torch.zeros(N, len(wheel_ids), device=dev)

    zs, cos_t = [], []
    for i in range(steps):
        for _ in range(DECIMATION):
            robot.set_joint_position_target(default_leg, joint_ids=leg_ids)
            robot.set_joint_velocity_target(zero_wheel, joint_ids=wheel_ids)
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(SIM_DT)
        if i >= steps - tail:
            d = robot.data
            p_w = _t(d.root_link_pose_w) if hasattr(d, "root_link_pose_w") else _t(d.root_pose_w)
            zs.append(p_w[:, 2] - org[:, 2])
            cos_t.append(quat_to_mat(p_w[:, 3:7])[:, 2, 2])

    z_t = torch.stack(zs)
    c_t = torch.stack(cos_t)
    z = float(z_t.median(dim=0).values.mean()) if N > 1 else float(z_t.median())
    c = float(c_t.mean())
    q_settled = _t(robot.data.joint_pos)[0].clone()
    if verbose:
        print(f"[settle] after {steps} steps: z_stand={z:.4f} m (z_init={z_init:.3f}), upright cos={c:.4f}", flush=True)
    return z, c, q_settled


@dataclass
class ScanDRCfg(ScanNoiseCfg):
    """Realistic 3D LiDAR + dual-D435i elevation-map degradation parameters for Policy observation DR."""

    enabled: bool = True
    dropout_max: float = 0.15        # max per-episode blind-spot / dropout fraction
    patch_dropout_prob: float = 0.35 # chance of a 2x2 occluded blind-spot patch when dropout is active


def _apply_scan_dropout(rel: torch.Tensor, dropout_prob: torch.Tensor | float, patch_prob: float = 0.35) -> torch.Tensor:
    """Apply per-env random cell dropout + occasional 2x2 blind-spot patch occlusion."""
    if torch.is_tensor(dropout_prob):
        p_drop = dropout_prob.to(device=rel.device, dtype=rel.dtype).clamp(0.0, 0.95)
        if float(p_drop.max()) <= 0.0:
            return rel
        cell_mask = torch.rand_like(rel) < p_drop.unsqueeze(-1)
        nx_s, ny_s = len(SCAN_X_OFFSETS), len(SCAN_Y_OFFSETS)
        if patch_prob > 0.0 and rel.ndim == 2 and rel.shape[-1] == nx_s * ny_s:
            B = rel.shape[0]
            p_patch = (p_drop * (float(patch_prob) / 0.15)).clamp(0.0, float(patch_prob))
            patch_on = torch.rand(B, device=rel.device) < p_patch
            if patch_on.any():
                cx = torch.randint(0, max(nx_s - 1, 1), (B,), device=rel.device)
                cy = torch.randint(0, max(ny_s - 1, 1), (B,), device=rel.device)
                ix = torch.arange(nx_s, device=rel.device).view(1, nx_s, 1)
                iy = torch.arange(ny_s, device=rel.device).view(1, 1, ny_s)
                pmask = (
                    patch_on.view(B, 1, 1)
                    & (ix >= cx.view(B, 1, 1))
                    & (ix <= cx.view(B, 1, 1) + 1)
                    & (iy >= cy.view(B, 1, 1))
                    & (iy <= cy.view(B, 1, 1) + 1)
                )
                cell_mask = cell_mask | pmask.reshape(B, nx_s * ny_s)
        return torch.where(cell_mask, torch.zeros_like(rel), rel)
    p_val = float(dropout_prob)
    if p_val <= 0.0:
        return rel
    return torch.where(torch.rand_like(rel) < p_val, torch.zeros_like(rel), rel)


def _call_relief_noisy(
    terrain,
    p: torch.Tensor,
    R: torch.Tensor,
    xy_drift: torch.Tensor,
    yaw_drift: torch.Tensor,
    z_bias: torch.Tensor,
    noise_std: float,
    dropout_prob: torch.Tensor | float,
    outlier_prob: float,
    outlier_amp: float,
    blur_alpha: float,
    patch_dropout_prob: float = 0.35,
) -> torch.Tensor:
    """Invoke `terrain.relief_noisy(...)` (scalar dropout=0) and apply vectorized per-env cell+patch dropout."""
    if hasattr(terrain, "relief_noisy"):
        rel = terrain.relief_noisy(
            p,
            R,
            xy_drift=xy_drift,
            yaw_drift=yaw_drift,
            z_bias=z_bias,
            noise_std=float(noise_std),
            dropout_prob=0.0,
            outlier_prob=float(outlier_prob),
            outlier_amp=float(outlier_amp),
            blur_alpha=float(blur_alpha),
        )
    else:
        rel = terrain.relief(p, R)
        if noise_std > 0.0:
            rel = rel + torch.randn_like(rel) * float(noise_std)
        rel = (rel + z_bias.unsqueeze(-1)).clamp(-SCAN_CLIP, SCAN_CLIP)
    return _apply_scan_dropout(rel, dropout_prob, patch_prob=patch_dropout_prob)


class B2WSim:
    """Vectorized Unitree B2-W simulation wrapper with 10-dim Sim2Real DR and asymmetric LiDAR scan buffer."""

    def __init__(
        self,
        sim,
        scene,
        robot,
        spec: RobotSpec,
        cmd,
        mdp,
        gamma: float = 0.99,
        eval_mode: bool = False,
        max_episode_steps: int = 500,
        reset_noise: bool = True,
        z_stand: float = Z_RESET_DEFAULT,
        friction: float = 1.0,
        restitution: float = 0.0,
        com_random: tuple[float, float, float] = (0.06, 0.05, 0.04),
        com_z_range: tuple[float, float] | None = None,
        friction_range: tuple[float, float] | None = (0.35, 1.15),
        restitution_range: tuple[float, float] | None = (0.0, 0.15),
        mass_range: tuple[float, float] = (-8.0, 12.0),
        delay_substeps_max: int = 4,
        kp_range: tuple[float, float] = (0.85, 1.15),
        kd_range: tuple[float, float] = (0.80, 1.20),
        joint_fric_range: tuple[float, float] = (0.5, 2.0),
        push_prob: float = 0.004,
        push_vel: float = 0.40,
        q_bias_max: float = 0.025,
        g_bias_max: float = 0.020,
        w_bias_max: float = 0.04,
        scan_dr: bool = True,
        scan_dr_cfg: ScanDRCfg | None = None,
        terrain=None,
        verbose: bool = True,
    ):
        self.sim = sim
        self.scene = scene
        self.robot = robot
        self.spec = spec
        self.cmd = cmd
        self.mdp = mdp
        self.terrain = terrain
        self.gamma = float(gamma)
        self.device = cmd.cmd.device
        self.N = int(scene.cfg.num_envs)
        self.eval_mode = bool(eval_mode)
        self.max_episode_steps = int(max_episode_steps) if not eval_mode else 10**9
        self.reset_noise = bool(reset_noise and not eval_mode)
        self.z_stand = float(z_stand)
        self.render_physics = False
        self.delay_substeps_max = 0 if self.eval_mode else int(max(0, min(delay_substeps_max, DECIMATION)))
        self.push_prob = 0.0 if self.eval_mode else float(push_prob)
        self.push_vel = float(push_vel)
        self.q_bias_max = 0.0 if self.eval_mode else float(q_bias_max)
        self.g_bias_max = 0.0 if self.eval_mode else float(g_bias_max)
        self.w_bias_max = 0.0 if self.eval_mode else float(w_bias_max)
        dev = self.device

        if list(robot.joint_names) != list(spec.joint_names):
            raise RuntimeError(
                f"Joint order mismatch between sim and spec:\nsim : {list(robot.joint_names)}\nspec: {spec.joint_names}"
            )

        self.default_q = _t(robot.data.default_joint_pos)[0].clone()
        self.leg_ids = list(spec.leg_idx)
        self.wheel_ids = list(spec.wheel_idx)
        self.leg_t = torch.tensor(self.leg_ids, dtype=torch.long, device=dev)
        self.wheel_t = torch.tensor(self.wheel_ids, dtype=torch.long, device=dev)
        self.q_idx_t = torch.tensor(spec.q_idx, dtype=torch.long, device=dev)
        self.qd_idx_t = torch.tensor(spec.qd_idx, dtype=torch.long, device=dev)
        self.default_leg = self.default_q[self.leg_t]
        self.leg_scales = torch.tensor(spec.leg_action_scales, dtype=torch.float32, device=dev)
        self.nl = len(self.leg_ids)

        # Context xi (10-dim):
        #   [friction(0), restitution(1), com_offset(2:5), mass_delta(5),
        #    delay_frac(6), kp_scale(7), kd_scale(8), joint_fric_scale(9)]
        xi_dim = int(getattr(mdp, "xi_dim", XI_DIM))
        self.xi = torch.zeros(self.N, xi_dim, device=dev)
        self.xi[:, 0] = float(friction)
        if xi_dim >= 10:
            self.xi[:, 1] = float(restitution)
            self.xi[:, 7] = 1.0
            self.xi[:, 8] = 1.0
            self.xi[:, 9] = 1.0
        elif xi_dim >= 8:
            self.xi[:, 6] = 1.0
            self.xi[:, 7] = 1.0

        self.delay_substeps = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.q_bias = torch.zeros(self.N, spec.nq, device=dev)
        self.g_bias = torch.zeros(self.N, 3, device=dev)
        self.w_bias = torch.zeros(self.N, 3, device=dev)

        # Asymmetric LiDAR scan buffer state
        self.scan_dr = bool(scan_dr and not self.eval_mode)
        self.scan_cfg = scan_dr_cfg if scan_dr_cfg is not None else ScanDRCfg(enabled=self.scan_dr)
        self.scan_dim = int(terrain.terrain_dim) if terrain is not None else 0
        self._scan_ring_len = max(int(self.scan_cfg.delay_steps_max), 5) + 1  # supports up to 100 ms eval delay
        self.scan_xy_drift = torch.zeros(self.N, 2, device=dev)
        self.scan_yaw_drift = torch.zeros(self.N, device=dev)
        self.scan_z_bias = torch.zeros(self.N, device=dev)
        self.scan_period = torch.ones(self.N, dtype=torch.long, device=dev)
        self.scan_phase = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.scan_delay = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.scan_dropout_p = torch.zeros(self.N, device=dev)
        self._scan_noise_std = float(self.scan_cfg.noise_std) if self.scan_dr else 0.0
        self._scan_outlier_prob = float(self.scan_cfg.outlier_prob) if self.scan_dr else 0.0
        self._scan_outlier_amp = float(self.scan_cfg.outlier_amp) if self.scan_dr else 0.0
        self._scan_blur_alpha = float(self.scan_cfg.blur_alpha) if self.scan_dr else 0.0
        self._scan_patch_dropout_prob = float(getattr(self.scan_cfg, "patch_dropout_prob", 0.35)) if self.scan_dr else 0.0
        self._scan_initialized = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self._scan_last_measured = torch.zeros(self.N, max(self.scan_dim, 1), device=dev)
        self._scan_ring = torch.zeros(self.N, self._scan_ring_len, max(self.scan_dim, 1), device=dev)
        self._last_policy_scan = torch.zeros(self.N, max(self.scan_dim, 1), device=dev)

        self._com_ok = False
        self._mat_ok = False
        self._mass_ok = False
        self._gain_ok = False
        self._jfric_ok = False
        if not self.eval_mode:
            self._setup_com(com_random, com_z_range=com_z_range)
            self._setup_material(friction_range, restitution_range, base_friction=friction, base_restitution=restitution)
            if mass_range[1] > mass_range[0]:
                self._setup_mass(mass_range)
            if (kp_range[1] > kp_range[0]) or (kd_range[1] > kd_range[0]):
                self._setup_gains(kp_range, kd_range)
            if joint_fric_range[1] > joint_fric_range[0]:
                self._setup_joint_friction(joint_fric_range)

        # Episode & adaptive sampling bookkeeping
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.phi = torch.zeros(self.N, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, spec.na, device=dev)
        self.a_prev2 = torch.zeros(self.N, spec.na, device=dev)
        self.a_back_prev = torch.zeros(self.N, 3, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.max_step_reward = float(getattr(mdp, "max_step_reward", MAX_STEP_REWARD))
        self.G_max = self.max_step_reward / (1.0 - self.gamma)
        self.bin_G = torch.zeros(cmd.num_bins, device=dev)
        self.bin_w_avg = torch.full((cmd.num_bins,), 1.0 / max(cmd.num_bins, 1), device=dev)
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)

        self.reset(torch.arange(self.N, device=dev))
        if verbose:
            t_str = self.terrain.name if self.terrain is not None else "flat"
            dr_str = (
                f"com={'on' if self._com_ok else 'off'} mat={'on' if self._mat_ok else 'off'} "
                f"mass={'on' if self._mass_ok else 'off'} gain={'on' if self._gain_ok else 'off'} "
                f"jfric={'on' if self._jfric_ok else 'off'} delay=0..{self.delay_substeps_max}sub "
                f"push={self.push_prob:.4f} scan_dr={'on' if self.scan_dr else 'off'}"
            )
            print(
                f"[env] B2WSim N={self.N} z_reset={self.z_stand:.4f} m terrain={t_str} "
                f"na={spec.na} nq={spec.nq} nd={spec.nd} xi={xi_dim} scan={self.scan_dim} | DR: {dr_str}",
                flush=True,
            )

    def _find_base_body_id(self) -> int | None:
        for pattern in ("base_link", "base", "trunk"):
            try:
                ids, _ = self.robot.find_bodies(pattern)
                if ids:
                    return int(ids[0])
            except Exception:  # noqa: BLE001
                continue
        return 0

    def _setup_com(
        self,
        rng: tuple[float, float, float],
        com_z_range: tuple[float, float] | None = None,
    ) -> None:
        if max(rng) <= 0.0 and (com_z_range is None or com_z_range[0] == com_z_range[1] == 0.0):
            return
        dev = self.device
        try:
            base_id = self._find_base_body_id()
            if base_id is None:
                return
            z_lo, z_hi = com_z_range if com_z_range is not None else (-rng[2], rng[2])
            offset = torch.stack(
                (
                    torch.empty(self.N, device=dev).uniform_(-rng[0], rng[0]),
                    torch.empty(self.N, device=dev).uniform_(-rng[1], rng[1]),
                    torch.empty(self.N, device=dev).uniform_(z_lo, z_hi),
                ),
                dim=-1,
            )
            coms = self.robot.root_physx_view.get_coms().clone()
            coms[:, base_id, :3] += offset.to(coms.device)
            all_ids = torch.arange(self.N, dtype=torch.int32, device=coms.device)
            self.robot.root_physx_view.set_coms(coms, all_ids)
            if self.xi.shape[-1] >= 10:
                self.xi[:, 2:5] = offset
            else:
                self.xi[:, 1:4] = offset
            self._com_ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[env] CoM randomization unavailable ({e}); xi com set to 0", flush=True)

    def _setup_material(
        self,
        mu_range: tuple[float, float] | None,
        rest_range: tuple[float, float] | None,
        base_friction: float = 1.0,
        base_restitution: float = 0.0,
    ) -> None:
        do_mu = mu_range is not None and mu_range[1] > mu_range[0]
        do_rest = rest_range is not None and rest_range[1] > rest_range[0]
        if not do_mu and not do_rest:
            return
        dev = self.device
        try:
            mats = self.robot.root_physx_view.get_material_properties().clone()
            if do_mu:
                mu = torch.empty(self.N, device=dev).uniform_(float(mu_range[0]), float(mu_range[1]))
            else:
                mu = torch.full((self.N,), float(base_friction), device=dev)
            if do_rest:
                rest = torch.empty(self.N, device=dev).uniform_(float(rest_range[0]), float(rest_range[1]))
            else:
                rest = torch.full((self.N,), float(base_restitution), device=dev)

            mu_m = mu.to(mats.device).unsqueeze(-1)
            rest_m = rest.to(mats.device).unsqueeze(-1)
            mats[..., 0] = mu_m
            mats[..., 1] = mu_m
            if mats.shape[-1] >= 3:
                mats[..., 2] = rest_m
            all_ids = torch.arange(self.N, dtype=torch.int32, device=mats.device)
            self.robot.root_physx_view.set_material_properties(mats, all_ids)
            self.xi[:, 0] = mu
            if self.xi.shape[-1] >= 10:
                self.xi[:, 1] = rest
            self._mat_ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[env] Material (friction/restitution) randomization unavailable ({e})", flush=True)

    def _setup_mass(self, mass_range: tuple[float, float]) -> None:
        dev = self.device
        try:
            base_id = self._find_base_body_id()
            if base_id is None:
                return
            masses = self.robot.root_physx_view.get_masses().clone()
            dm = torch.empty(self.N, device=dev).uniform_(float(mass_range[0]), float(mass_range[1]))
            old_m = masses[:, base_id].clone().clamp_min(5.0)
            new_m = (old_m + dm.to(masses.device)).clamp_min(15.0)
            masses[:, base_id] = new_m
            all_ids = torch.arange(self.N, dtype=torch.int32, device=masses.device)
            self.robot.root_physx_view.set_masses(masses, all_ids)
            try:
                inertias = self.robot.root_physx_view.get_inertias().clone()
                ratio = (new_m / old_m).to(inertias.device)
                inertias[:, base_id] *= ratio.view(-1, *([1] * (inertias.ndim - 2)))
                self.robot.root_physx_view.set_inertias(inertias, all_ids)
            except Exception:  # noqa: BLE001
                pass
            dm_actual = (new_m - old_m).to(dev)
            if self.xi.shape[-1] >= 10:
                self.xi[:, 5] = dm_actual
            elif self.xi.shape[-1] >= 5:
                self.xi[:, 4] = dm_actual
            self._mass_ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[env] Mass randomization unavailable ({e})", flush=True)

    def _setup_gains(self, kp_range: tuple[float, float], kd_range: tuple[float, float]) -> None:
        dev = self.device
        try:
            kp_s = torch.empty(self.N, device=dev).uniform_(float(kp_range[0]), float(kp_range[1]))
            kd_s = torch.empty(self.N, device=dev).uniform_(float(kd_range[0]), float(kd_range[1]))
            for name in ("hip", "thigh", "calf"):
                act = self.robot.actuators.get(name) if hasattr(self.robot, "actuators") else None
                if act is None:
                    continue
                if torch.is_tensor(act.stiffness):
                    act.stiffness = act.stiffness * kp_s.to(act.stiffness.device).unsqueeze(-1)
                if torch.is_tensor(act.damping):
                    act.damping = act.damping * kd_s.to(act.damping.device).unsqueeze(-1)
            if hasattr(self.robot, "write_joint_damping_to_sim"):
                kd_w = (KD_WHEEL * kd_s).unsqueeze(-1).expand(self.N, len(self.wheel_ids))
                self.robot.write_joint_damping_to_sim(kd_w, joint_ids=self.wheel_ids)
            if self.xi.shape[-1] >= 10:
                self.xi[:, 7] = kp_s
                self.xi[:, 8] = kd_s
            elif self.xi.shape[-1] >= 8:
                self.xi[:, 6] = kp_s
                self.xi[:, 7] = kd_s
            self._gain_ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[env] Actuator gain randomization unavailable ({e})", flush=True)

    def _setup_joint_friction(self, fric_range: tuple[float, float]) -> None:
        dev = self.device
        try:
            jf_s = torch.empty(self.N, device=dev).uniform_(float(fric_range[0]), float(fric_range[1]))
            applied = False
            if hasattr(self.robot, "write_joint_friction_coefficient_to_sim"):
                leg_f = (JOINT_FRICTION_LEG * jf_s).unsqueeze(-1).expand(self.N, len(self.leg_ids))
                whl_f = (JOINT_FRICTION_WHEEL * jf_s).unsqueeze(-1).expand(self.N, len(self.wheel_ids))
                self.robot.write_joint_friction_coefficient_to_sim(leg_f, joint_ids=self.leg_ids)
                self.robot.write_joint_friction_coefficient_to_sim(whl_f, joint_ids=self.wheel_ids)
                applied = True
            elif hasattr(self.robot, "root_physx_view") and hasattr(self.robot.root_physx_view, "set_dof_friction_coefficients"):
                fr = torch.zeros(self.N, self.spec.nj, device=dev)
                fr[:, self.leg_t] = (JOINT_FRICTION_LEG * jf_s).unsqueeze(-1)
                fr[:, self.wheel_t] = (JOINT_FRICTION_WHEEL * jf_s).unsqueeze(-1)
                all_ids = torch.arange(self.N, dtype=torch.int32, device=dev)
                self.robot.root_physx_view.set_dof_friction_coefficients(fr, all_ids)
                applied = True
            for name in ("hip", "thigh", "calf", "wheels"):
                act = self.robot.actuators.get(name) if hasattr(self.robot, "actuators") else None
                if act is not None and torch.is_tensor(getattr(act, "friction", None)):
                    act.friction = act.friction * jf_s.to(act.friction.device).unsqueeze(-1)
                    applied = True
            if applied:
                if self.xi.shape[-1] >= 10:
                    self.xi[:, 9] = jf_s
                self._jfric_ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[env] Joint friction randomization unavailable ({e})", flush=True)

    # ------------------------------------------------------------------
    # Asymmetric LiDAR scan helpers (eval profile, online ring buffer, BPTT)
    # ------------------------------------------------------------------
    def set_scan_profile(
        self,
        xy_drift: tuple[float, float] = (0.0, 0.0),
        yaw_drift: float = 0.0,
        z_bias: float = 0.0,
        noise_std: float = 0.0,
        dropout_prob: float = 0.0,
        outlier_prob: float = 0.0,
        outlier_amp: float = 0.0,
        blur_alpha: float = 0.0,
        update_period: int = 1,
        delay_steps: int = 0,
        patch_dropout_prob: float = 0.0,
    ) -> None:
        """Configure deterministic LiDAR scan degradation profile (for `eval_video.py` & `diag_sim2real.py`)."""
        self.scan_dr = False
        self.scan_xy_drift[:, 0] = float(xy_drift[0])
        self.scan_xy_drift[:, 1] = float(xy_drift[1])
        self.scan_yaw_drift.fill_(float(yaw_drift))
        self.scan_z_bias.fill_(float(z_bias))
        self.scan_period.fill_(max(1, int(update_period)))
        self.scan_phase.zero_()
        self.scan_delay.fill_(max(0, min(int(delay_steps), self._scan_ring_len - 1)))
        self.scan_dropout_p.fill_(max(0.0, min(float(dropout_prob), 0.95)))
        self._scan_noise_std = float(noise_std)
        self._scan_outlier_prob = float(outlier_prob)
        self._scan_outlier_amp = float(outlier_amp)
        self._scan_blur_alpha = float(blur_alpha)
        self._scan_patch_dropout_prob = float(patch_dropout_prob)
        self._scan_initialized.zero_()

    def _reset_scan_state(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        self._scan_initialized[env_ids] = False
        if not self.scan_dr:
            return
        cfg = self.scan_cfg
        self.scan_xy_drift[env_ids] = torch.empty(n, 2, device=dev).uniform_(-cfg.xy_drift_max, cfg.xy_drift_max)
        self.scan_yaw_drift[env_ids] = torch.empty(n, device=dev).uniform_(-cfg.yaw_drift_max, cfg.yaw_drift_max)
        self.scan_z_bias[env_ids] = torch.empty(n, device=dev).uniform_(-cfg.z_bias_max, cfg.z_bias_max)
        p_max = max(1, int(cfg.update_period_max))
        period = torch.randint(1, p_max + 1, (n,), device=dev)
        self.scan_period[env_ids] = period
        self.scan_phase[env_ids] = (torch.rand(n, device=dev) * period.float()).long()
        d_max = max(0, min(int(cfg.delay_steps_max), self._scan_ring_len - 1))
        self.scan_delay[env_ids] = torch.randint(0, d_max + 1, (n,), device=dev)
        self.scan_dropout_p[env_ids] = torch.empty(n, device=dev).uniform_(0.0, float(cfg.dropout_max))

    def get_privileged_relief(self, S=None) -> torch.Tensor | None:
        """Clean ground-truth heading-frame terrain relief `(N, 77)` for WorldModel and Critic."""
        if self.terrain is None:
            return None
        if S is None:
            S = self.state()
        return self.terrain.relief(S[0], S[1])

    @torch.no_grad()
    def get_policy_scan(self, S=None, advance: bool = True) -> torch.Tensor | None:
        """Realistic degraded LiDAR scan `(N, 77)` with drift, ZOH rate, delay ring buffer, noise, outliers & dropout."""
        if self.terrain is None or self.scan_dim <= 0:
            return None
        if S is None:
            S = self.state()
        p, R = S[0], S[1]

        meas = _call_relief_noisy(
            self.terrain,
            p,
            R,
            xy_drift=self.scan_xy_drift,
            yaw_drift=self.scan_yaw_drift,
            z_bias=self.scan_z_bias,
            noise_std=self._scan_noise_std,
            dropout_prob=self.scan_dropout_p,
            outlier_prob=self._scan_outlier_prob,
            outlier_amp=self._scan_outlier_amp,
            blur_alpha=self._scan_blur_alpha,
            patch_dropout_prob=self._scan_patch_dropout_prob,
        )

        if advance:
            uninit = ~self._scan_initialized
            do_upd = uninit | (((self.ep_step + self.scan_phase) % self.scan_period.clamp_min(1)) == 0)
            self._scan_last_measured = torch.where(do_upd.unsqueeze(-1), meas, self._scan_last_measured)
            if uninit.any():
                u_ids = uninit.nonzero(as_tuple=False).squeeze(-1)
                self._scan_ring[u_ids] = meas[u_ids].unsqueeze(1).expand(-1, self._scan_ring_len, -1)
                self._scan_initialized[u_ids] = True
            if (~uninit).any():
                shifted = torch.cat((self._scan_ring[:, 1:, :], self._scan_last_measured.unsqueeze(1)), dim=1)
                self._scan_ring = torch.where(uninit[:, None, None], self._scan_ring, shifted)

        L = self._scan_ring_len
        idx = (L - 1 - self.scan_delay).clamp(0, L - 1)
        env_ar = torch.arange(self.N, device=self.device)
        scan = self._scan_ring[env_ar, idx]
        self._last_policy_scan = scan
        return scan

    def sample_imagined_scan_ctx(self, B: int) -> dict[str, torch.Tensor | int | float | None]:
        """Sample per-rollout realistic LiDAR degradation parameters for an imagined BPTT horizon."""
        dev = self.device
        cfg = self.scan_cfg
        ring_len = max(int(cfg.delay_steps_max), 3) + 1
        if not self.scan_dr:
            return {
                "enabled": False,
                "xy_drift": torch.zeros(B, 2, device=dev),
                "yaw_drift": torch.zeros(B, device=dev),
                "z_bias": torch.zeros(B, device=dev),
                "period": torch.ones(B, dtype=torch.long, device=dev),
                "phase": torch.zeros(B, dtype=torch.long, device=dev),
                "delay": torch.zeros(B, dtype=torch.long, device=dev),
                "dropout_p": torch.zeros(B, device=dev),
                "ring_len": ring_len,
                "ring": None,
                "last_meas": None,
            }
        p_max = max(1, int(cfg.update_period_max))
        period = torch.randint(1, p_max + 1, (B,), device=dev)
        phase = (torch.rand(B, device=dev) * period.float()).long()
        d_max = max(0, min(int(cfg.delay_steps_max), ring_len - 1))
        delay = torch.randint(0, d_max + 1, (B,), device=dev)
        return {
            "enabled": True,
            "xy_drift": torch.empty(B, 2, device=dev).uniform_(-cfg.xy_drift_max, cfg.xy_drift_max),
            "yaw_drift": torch.empty(B, device=dev).uniform_(-cfg.yaw_drift_max, cfg.yaw_drift_max),
            "z_bias": torch.empty(B, device=dev).uniform_(-cfg.z_bias_max, cfg.z_bias_max),
            "period": period,
            "phase": phase,
            "delay": delay,
            "dropout_p": torch.empty(B, device=dev).uniform_(0.0, float(cfg.dropout_max)),
            "ring_len": ring_len,
            "ring": None,
            "last_meas": None,
        }

    def obs_scan_for_imagined_rollout(
        self,
        p: torch.Tensor,
        R: torch.Tensor,
        ctx: dict | None = None,
        step_idx: int = 0,
    ) -> torch.Tensor | None:
        """Compute Policy's degraded LiDAR scan during BPTT imagined rollouts while WM uses clean `relief_true`.

        Updates `ctx['ring']` and `ctx['last_meas']` in-place across the imagined horizon `step_idx = 0..H-1`.
        """
        if self.terrain is None or self.scan_dim <= 0:
            return None
        B = p.shape[0]
        if ctx is None:
            ctx = self.sample_imagined_scan_ctx(B)

        if not ctx["enabled"]:
            return self.terrain.relief(p, R)

        cfg = self.scan_cfg
        meas = _call_relief_noisy(
            self.terrain,
            p,
            R,
            xy_drift=ctx["xy_drift"],
            yaw_drift=ctx["yaw_drift"],
            z_bias=ctx["z_bias"],
            noise_std=float(cfg.noise_std),
            dropout_prob=ctx["dropout_p"],
            outlier_prob=float(cfg.outlier_prob),
            outlier_amp=float(cfg.outlier_amp),
            blur_alpha=float(cfg.blur_alpha),
            patch_dropout_prob=float(getattr(cfg, "patch_dropout_prob", 0.35)),
        )
        L = int(ctx["ring_len"])
        if ctx["ring"] is None:
            ctx["last_meas"] = meas
            ctx["ring"] = meas.unsqueeze(1).expand(B, L, -1).contiguous()
        else:
            do_upd = ((int(step_idx) + ctx["phase"]) % ctx["period"].clamp_min(1)) == 0
            last_meas = torch.where(do_upd.unsqueeze(-1), meas, ctx["last_meas"])
            ctx["last_meas"] = last_meas
            ctx["ring"] = torch.cat((ctx["ring"][:, 1:, :], last_meas.unsqueeze(1)), dim=1)

        idx = (L - 1 - ctx["delay"]).clamp(0, L - 1)
        b_ar = torch.arange(B, device=p.device)
        return ctx["ring"][b_ar, idx]

    def _root_pose(self, d):
        for name in ("root_link_pose_w", "root_pose_w"):
            v = getattr(d, name, None)
            if v is not None:
                return _t(v)
        raise AttributeError("Cannot find root_link_pose_w / root_pose_w in ArticulationData")

    def _root_vel(self, d):
        for name in ("root_link_vel_w", "root_vel_w"):
            v = getattr(d, name, None)
            if v is not None:
                return _t(v)
        return torch.cat((_t(d.root_lin_vel_w), _t(d.root_ang_vel_w)), dim=-1)

    def state(self):
        d = self.robot.data
        pose = self._root_pose(d)
        vel = self._root_vel(d)
        p = pose[:, :3] if self.terrain is not None else (pose[:, :3] - self.scene.env_origins)
        R = quat_to_mat(pose[:, 3:7])
        jp, jv = _t(d.joint_pos), _t(d.joint_vel)
        return (p, R, vel[:, :3], vel[:, 3:6], jp[:, self.q_idx_t], jv[:, self.qd_idx_t])

    def sample_frames(self, n: int, xy: torch.Tensor | None = None):
        m = self.cmd
        dev = self.device
        soft = torch.softmax(-20.0 * self.bin_G.clamp(min=0.0, max=self.G_max) / self.G_max, dim=0)
        self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        probs = 0.5 / m.num_bins + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        bins = torch.multinomial(probs, n, replacement=True)

        # Terrain-aware command matching:
        #   flat tiles -> ~45% in-place pivot clips; high_thresholds tiles -> ~65% steady cruise clips
        if xy is not None and self.terrain is not None and hasattr(self.terrain, "tile_class_at"):
            tcls = self.terrain.tile_class_at(xy)
            pivot_bins = getattr(m, "pivot_bins", None)
            if pivot_bins is not None and pivot_bins.numel() > 0:
                use_piv = (tcls == 1) & (torch.rand(n, device=dev) < 0.55)
                if use_piv.any():
                    r_idx = torch.randint(0, int(pivot_bins.numel()), (n,), device=dev)
                    bins = torch.where(use_piv, pivot_bins[r_idx], bins)
            cruise_bins = getattr(m, "cruise_bins", None)
            if cruise_bins is not None and cruise_bins.numel() > 0:
                use_cr = (tcls == 2) & (torch.rand(n, device=dev) < 0.65)
                if use_cr.any():
                    r_idx = torch.randint(0, int(cruise_bins.numel()), (n,), device=dev)
                    bins = torch.where(use_cr, cruise_bins[r_idx], bins)

        start = m.bin_start[bins]
        end = torch.minimum(start + 50, m.clip_end[m.bin_clip[bins]])
        f = start + (torch.rand(n, device=dev) * (end - start).float()).long()
        return f, bins

    def reset(
        self,
        env_ids: torch.Tensor,
        frames: torch.Tensor | None = None,
        reset_xy: torch.Tensor | None = None,
    ) -> None:
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device

        q = self.default_q.unsqueeze(0).repeat(n, 1).clone()
        qd = torch.zeros(n, self.spec.nj, device=dev)
        if self.reset_noise:
            q[:, self.leg_t] += torch.empty(n, self.nl, device=dev).uniform_(-0.04, 0.04)
            if self.spec.hip_local_idx:
                hip_art_ids = self.leg_t[torch.tensor(self.spec.hip_local_idx, dtype=torch.long, device=dev)]
                q[:, hip_art_ids] = self.default_q[hip_art_ids] + torch.empty(
                    n, len(self.spec.hip_local_idx), device=dev
                ).uniform_(-0.015, 0.015)
            xy_rng = 0.8 if self.terrain is not None else 0.05
            p = torch.stack(
                (
                    torch.empty(n, device=dev).uniform_(-xy_rng, xy_rng),
                    torch.empty(n, device=dev).uniform_(-xy_rng, xy_rng),
                    torch.empty(n, device=dev).uniform_(-0.01, 0.025),
                ),
                dim=-1,
            )
            rv = torch.stack(
                (
                    torch.empty(n, device=dev).uniform_(-0.04, 0.04),
                    torch.empty(n, device=dev).uniform_(-0.04, 0.04),
                    torch.empty(n, device=dev).uniform_(-3.1416, 3.1416),
                ),
                dim=-1,
            )
            R = so3_exp(rv)
        else:
            p = torch.zeros(n, 3, device=dev)
            R = torch.eye(3, device=dev).expand(n, 3, 3)

        if self.spec.q_lo is not None and self.spec.q_hi is not None:
            q_lo = self.spec.q_lo.to(dev)
            q_hi = self.spec.q_hi.to(dev)
            q[:, self.leg_t] = torch.maximum(torch.minimum(q[:, self.leg_t], q_hi[self.leg_t]), q_lo[self.leg_t])

        xy = None
        if self.terrain is not None:
            if reset_xy is not None:
                xy = reset_xy.to(device=dev, dtype=torch.float32)
            else:
                xy = self.scene.env_origins[env_ids, :2] + p[:, :2]
                xy = torch.stack(
                    (
                        xy[:, 0].clamp(self.terrain.x_min + 3.5, self.terrain.x_max - 3.5),
                        xy[:, 1].clamp(self.terrain.y_min + 3.5, self.terrain.y_max - 3.5),
                    ),
                    dim=-1,
                )
            h_under = self.terrain.max_footprint_height(xy)
            pos_w = torch.stack((xy[:, 0], xy[:, 1], h_under + self.z_stand + p[:, 2]), dim=-1)
            pose = torch.cat((pos_w, mat_to_quat(R)), dim=-1)
        else:
            p = torch.stack((p[:, 0], p[:, 1], self.z_stand + p[:, 2]), dim=-1)
            pose = torch.cat((p + self.scene.env_origins[env_ids], mat_to_quat(R)), dim=-1)

        if frames is None:
            frames, bins = self.sample_frames(n, xy=xy)
        else:
            bins = self.cmd.frame_bin[frames]

        self.robot.reset(env_ids=env_ids)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)
        self.robot.write_joint_state_to_sim(q, qd, None, env_ids)
        self.robot.set_joint_position_target(q[:, self.leg_t], joint_ids=self.leg_ids, env_ids=env_ids)
        self.robot.set_joint_velocity_target(qd[:, self.wheel_t], joint_ids=self.wheel_ids, env_ids=env_ids)
        # Do NOT call scene.update(0.0) here: PhysX GPU tensors do not reflect write_root_* until sim.step().

        self.f[env_ids] = frames
        self.phi[env_ids] = 0.0
        self.ep_step[env_ids] = 0
        self.a_prev[env_ids] = 0.0
        self.a_prev2[env_ids] = 0.0
        self.a_back_prev[env_ids] = 0.0
        self.start_bin[env_ids] = bins
        self.ep_disc_ret[env_ids] = 0.0
        self.ep_ret[env_ids] = 0.0
        self.done_eval[env_ids] = False
        self.failed_eval[env_ids] = False

        # Re-randomize per-episode control latency (0..delay_substeps_max) and sensor zero-biases
        delay_idx = 6 if self.xi.shape[-1] >= 10 else 5
        if self.delay_substeps_max > 0:
            d_sub = torch.randint(0, self.delay_substeps_max + 1, (n,), device=dev)
            self.delay_substeps[env_ids] = d_sub
            if self.xi.shape[-1] > delay_idx:
                self.xi[env_ids, delay_idx] = d_sub.float() / float(DECIMATION)
        else:
            self.delay_substeps[env_ids] = 0
            if self.xi.shape[-1] > delay_idx:
                self.xi[env_ids, delay_idx] = 0.0

        if self.q_bias_max > 0.0:
            self.q_bias[env_ids] = torch.empty(n, self.spec.nq, device=dev).uniform_(-self.q_bias_max, self.q_bias_max)
        else:
            self.q_bias[env_ids] = 0.0
        if self.g_bias_max > 0.0:
            self.g_bias[env_ids, :2] = torch.empty(n, 2, device=dev).uniform_(-self.g_bias_max, self.g_bias_max)
            self.g_bias[env_ids, 2] = 0.0
        else:
            self.g_bias[env_ids] = 0.0
        if self.w_bias_max > 0.0:
            self.w_bias[env_ids] = torch.empty(n, 3, device=dev).uniform_(-self.w_bias_max, self.w_bias_max)
        else:
            self.w_bias[env_ids] = 0.0

        # Re-randomize per-episode LiDAR degradation & invalidate ring buffer
        self._reset_scan_state(env_ids)

    def apply_action(self, a: torch.Tensor) -> None:
        clip = float(self.spec.action_clip)
        a = torch.clamp(a, -clip, clip)
        q_leg = self.default_leg + self.leg_scales * a[:, : self.nl]
        v_wheel = torch.clamp(ACTION_SCALE_WHEEL * a[:, self.nl :], -self.spec.wheel_vel_limit, self.spec.wheel_vel_limit)
        self.robot.set_joint_position_target(q_leg, joint_ids=self.leg_ids)
        self.robot.set_joint_velocity_target(v_wheel, joint_ids=self.wheel_ids)

    def physics(self, a: torch.Tensor, a_prev: torch.Tensor | None = None) -> None:
        # DCMotorCfg (legs) is an explicit actuator in Isaac Lab: write_data_to_sim() and
        # scene.update(SIM_DT) MUST run every physics substep (200 Hz) for accurate PD torque.
        use_delay = (a_prev is not None) and (self.delay_substeps_max > 0)
        for sub in range(DECIMATION):
            if use_delay:
                a_eff = torch.where((sub < self.delay_substeps).unsqueeze(-1), a_prev, a)
            else:
                a_eff = a
            self.apply_action(a_eff)
            self.scene.write_data_to_sim()
            self.sim.step(render=self.render_physics)
            self.scene.update(SIM_DT)

    def gait_phase(self, f: torch.Tensor | None = None, phi: torch.Tensor | None = None) -> torch.Tensor:
        """2-dim pivot-gated gait clock `[pivot_gate * sin(phi), pivot_gate * cos(phi)]`."""
        return self.mdp.gait_phase_features(self.f if f is None else f, self.phi if phi is None else phi)

    def step(self, a: torch.Tensor, scan_obs: torch.Tensor | None = None) -> dict:
        clip = float(self.spec.action_clip)
        a = torch.clamp(a, -clip, clip)
        S0 = self.state()
        f = self.f.clone()
        phi0 = self.phi.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        a_prev2 = self.a_prev2.clone()
        a_back_prev = self.a_back_prev.clone()
        ep_step = self.ep_step.clone()

        rel0 = self.terrain.relief(S0[0], S0[1]) if self.terrain is not None else None
        if scan_obs is None and self.terrain is not None and self.scan_dim > 0:
            scan_obs = self._last_policy_scan.clone()

        # Occasional random planar push disturbance (masked out of WM windows via `done | pushed`)
        pushed = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        if (not self.eval_mode) and self.push_prob > 0.0:
            cand = (ep_step > 15) & (torch.rand(self.N, device=self.device) < self.push_prob)
            p_ids = cand.nonzero(as_tuple=False).squeeze(-1)
            if len(p_ids) > 0:
                vel = self._root_vel(self.robot.data)[p_ids].clone()
                vel[:, 0] += torch.empty(len(p_ids), device=self.device).uniform_(-self.push_vel, self.push_vel)
                vel[:, 1] += torch.empty(len(p_ids), device=self.device).uniform_(-self.push_vel, self.push_vel)
                self.robot.write_root_link_velocity_to_sim(vel, env_ids=p_ids)
                pushed[p_ids] = True

        self.physics(a, a_prev=a_prev)

        S1 = self.state()
        clip_end = self.cmd.clip_end[self.cmd.clip_id[f]]
        f1_raw = f + 1
        f1 = torch.minimum(f1_raw, clip_end)
        r, a_back_h, terms = self.mdp.reward(
            S0, S1, f1, a, a_prev, a_back_prev=a_back_prev, a_prev2=a_prev2, phi=phi0, terms=True
        )
        term = self.mdp.termination(S1)
        timeout = (f1_raw >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        if self.terrain is not None and not self.eval_mode:
            timeout = timeout | (~self.terrain.in_bounds(S1[0][:, :2], margin=2.5))
        done = term | timeout

        out = {
            "s": self.mdp.flatten_state(S0),
            "s1": self.mdp.flatten_state(S1),
            "a": a.clone(),
            "a_prev": a_prev,
            "a_prev2": a_prev2,
            "a_back_prev": a_back_prev,
            "a_back": a_back_h.detach().clone(),
            "xi": xi,
            "f": f,
            "phi": phi0,
            "r": r,
            "term": term,
            "done": done,
            "pushed": pushed,
            "ep_step": ep_step,
            "terms": terms,
        }
        if rel0 is not None:
            out["relief"] = rel0.detach()
        if scan_obs is not None:
            out["scan_obs"] = scan_obs.detach()

        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1
        cmd_next = self.cmd.cmd_at(f1)
        pg_next = compute_pivot_gate(cmd_next[:, 0], cmd_next[:, 2])
        phi_adv = torch.remainder(phi0 + 2.0 * math.pi * PIVOT_STEP_FREQ * self.mdp.dt, 2.0 * math.pi)
        self.phi = torch.where(pg_next > 0.01, phi_adv, torch.zeros_like(phi0))
        self.ep_step = ep_step + 1
        self.a_prev2 = a_prev
        self.a_prev = a.clone()
        self.a_back_prev = a_back_h.detach().clone()

        if self.eval_mode:
            self.failed_eval |= term & ~self.done_eval
            self.done_eval |= done
            return out

        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            T = self.ep_step[ids].float()
            boot = torch.where(
                term[ids],
                torch.zeros_like(T),
                (self.gamma**T) * (self.ep_ret[ids] / T) / (1.0 - self.gamma),
            )
            G = self.ep_disc_ret[ids] + boot
            b = self.start_bin[ids]
            self.bin_G.index_put_((b,), 0.8 * self.bin_G[b] + 0.2 * G)
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * self.max_step_reward)
            self.reset(ids)
        return out
