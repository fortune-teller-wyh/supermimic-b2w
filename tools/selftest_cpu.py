# SPDX-License-Identifier: MIT
"""Dual-mode CPU self-test & cross-module physics/parity audit for supermimic-b2w.

Runs automatically in two modes (no Isaac Sim required):
  1. Always-on Pure-Stdlib + NumPy/SciPy Audit (runs on Windows/Linux without PyTorch/MuJoCo):
     - `py_compile` syntax check across all `.py` files in `supermimic_b2w/`, `tools/`, `assets/`.
     - Deep XML & physics audit of `b2w_description.urdf`, `b2w_primitive.urdf`, `b2w.xml`,
       and `b2w_primitive.xml`:
         * Total mass parity (< 0.05 kg vs 82.42 kg) & exact 17-body inertia tensor parity
         * Symmetric L/R wheel cylinder colliders (y = +/-0.04582 m, r = 0.1129 m, L = 0.050 m)
         * Symmetric thigh collision boxes, actuator limits (200/200/320/20 Nm), joint names,
           sensor references, reference sites (`imu`, `mount`, `lidar`), and mesh-free primitives
     - Pure-NumPy B2-W spec, terrain heightfield builders (`mixed_b2w`, `eval_b2w`,
       `playground_diversity`), and deterministic command suites (`eval_suite_b2w/flat/playground`).
     - Cross-file parity checks between `supermimic_b2w/terrain.py`, `tools/export_onnx.py`,
       and `tools/sim2sim_mujoco.py` (zero torch/Isaac imports in sim2sim, matching scan offsets,
       scenarios, and JSON deployment metadata keys).
     - Git hygiene check ensuring no multi-MB raw mesh binaries are tracked.
     - Optional MuJoCo XML compile & standing-height FK smoke check if `mujoco` is installed.
  2. Full PyTorch CPU Mode (runs automatically when `torch` is installed, e.g. on Linux GPU server):
     - Batched SO(3) rotation checks.
     - B2-W `RobotSpec` order-independence, 4-wheel FK accuracy (`z_wheel_bottom ≈ 0` at 0.6244 m),
       anti-splay hip penalty, L/R symmetry, wheel lift, and soft joint limits.
     - Exact analytical arm-mount `(0.1635, 0, 0.1198)` linear & angular acceleration physics.
     - `HeightfieldTerrain` barycentric `height` vs `to_trimesh()`, `smooth_height`, `relief`,
       and `relief_noisy` across `mixed_b2w`, `eval_b2w`, and `playground_diversity`.
     - `CommandLib` reference acceleration & eval suites.
     - Asymmetric `WorldModel(terrain_dim=77, use_prev_action=True) -> Policy(scan_dim=77) -> MDP`
       BPTT gradient flow, 10-dim `normalize_xi`, `ReplayBuffer`, `RareWindowArchive`,
       blind->scan `load_warmstart`, and end-to-end ONNX export + metadata smoke test.
"""

from __future__ import annotations

import ast
import importlib
import json
import math
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    import mujoco  # type: ignore[import-not-found]
    HAS_MUJOCO = True
except ImportError:
    mujoco = None
    HAS_MUJOCO = False


# ===========================================================================
# PART 1: Pure-stdlib + NumPy/SciPy Audits (always executed)
# ===========================================================================


def _parse_floats(s: str) -> np.ndarray:
    return np.array([float(x) for x in s.strip().split()], dtype=np.float64)


def _quat_wxyz_to_R(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def test_py_compile_all() -> None:
    """Compile every .py file across supermimic_b2w/, tools/, and assets/."""
    roots = [REPO / "supermimic_b2w", REPO / "tools", REPO / "assets"]
    py_files: list[Path] = []
    for root in roots:
        if root.is_dir():
            py_files.extend(sorted(root.rglob("*.py")))
    assert len(py_files) >= 12, f"Expected >= 12 Python files, found {len(py_files)}"
    for path in py_files:
        py_compile.compile(str(path), doraise=True)
    print(f"[PASS] py_compile_all ({len(py_files)} files)")


def _audit_urdf(urdf_path: Path, expect_zero_meshes: bool) -> dict:
    assert urdf_path.is_file(), f"Missing URDF: {urdf_path}"
    root = ET.parse(urdf_path).getroot()
    assert root.tag == "robot", f"{urdf_path}: expected <robot>, got <{root.tag}>"

    # Check mesh references
    meshes = list(root.iter("mesh"))
    if expect_zero_meshes:
        assert len(meshes) == 0, f"{urdf_path.name} must contain ZERO <mesh> elements, found {len(meshes)}"
    else:
        for m in meshes:
            fn = m.attrib.get("filename", "")
            assert not fn.startswith("package://"), f"{urdf_path.name} still contains package:// mesh ref: {fn}"
            assert fn.startswith("meshes/"), f"{urdf_path.name} mesh ref should be relative meshes/: {fn}"

    links = {el.attrib["name"]: el for el in root.findall("link")}
    joints = {el.attrib["name"]: el for el in root.findall("joint")}

    # Extract inertial per link & total mass
    inertials: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
    total_mass = 0.0
    for lname, lel in links.items():
        inn = lel.find("inertial")
        if inn is None:
            continue
        mass = float(inn.find("mass").attrib["value"])
        xyz = _parse_floats(inn.find("origin").attrib.get("xyz", "0 0 0"))
        ia = inn.find("inertia").attrib
        I = np.array(
            [
                [float(ia["ixx"]), float(ia["ixy"]), float(ia["ixz"])],
                [float(ia["ixy"]), float(ia["iyy"]), float(ia["iyz"])],
                [float(ia["ixz"]), float(ia["iyz"]), float(ia["izz"])],
            ],
            dtype=np.float64,
        )
        inertials[lname] = (mass, xyz, I)
        total_mass += mass

    assert abs(total_mass - 82.42) < 0.05, f"{urdf_path.name}: total mass {total_mass:.4f} kg != ~82.42 kg"

    # Verify all 16 active joints, types, axes, effort & velocity limits
    expected_limits = {
        "hip": (200.0, 23.0, -0.87, 0.87, "revolute", (1.0, 0.0, 0.0)),
        "thigh": (200.0, 23.0, -0.94, 4.69, "revolute", (0.0, 1.0, 0.0)),
        "calf": (320.0, 14.0, -2.82, -0.43, "revolute", (0.0, 1.0, 0.0)),
        "foot": (20.0, 50.0, None, None, "continuous", (0.0, 1.0, 0.0)),
    }
    act_joints: list[str] = []
    for leg in ("FL", "FR", "RL", "RR"):
        for part, (eff, vel, lo, hi, jtype, axis_exp) in expected_limits.items():
            jname = f"{leg}_{part}_joint"
            assert jname in joints, f"{urdf_path.name}: missing joint {jname}"
            jel = joints[jname]
            assert jel.attrib["type"] == jtype, f"{urdf_path.name}: {jname} type {jel.attrib['type']} != {jtype}"
            axis = _parse_floats(jel.find("axis").attrib["xyz"])
            assert np.allclose(axis, axis_exp, atol=1e-6), f"{urdf_path.name}: {jname} axis {axis} != {axis_exp}"
            lim = jel.find("limit").attrib
            assert abs(float(lim["effort"]) - eff) < 1e-6, f"{jname} effort {lim['effort']} != {eff}"
            assert abs(float(lim["velocity"]) - vel) < 1e-6, f"{jname} velocity {lim['velocity']} != {vel}"
            if lo is not None and hi is not None:
                assert abs(float(lim["lower"]) - lo) < 1e-6, f"{jname} lower {lim['lower']} != {lo}"
                assert abs(float(lim["upper"]) - hi) < 1e-6, f"{jname} upper {lim['upper']} != {hi}"
            act_joints.append(jname)

    # Verify symmetric smooth wheel cylinder colliders (+0.04582 FL/RL, -0.04582 FR/RR, r=0.1129, L=0.050)
    for leg, sign in (("FL", +1.0), ("FR", -1.0), ("RL", +1.0), ("RR", -1.0)):
        fl = links[f"{leg}_foot"]
        cols = fl.findall("collision")
        assert len(cols) == 1, f"{urdf_path.name}: {leg}_foot should have exactly 1 collision geom"
        c = cols[0]
        cyl = c.find("geometry/cylinder")
        assert cyl is not None, f"{urdf_path.name}: {leg}_foot collision must be analytical <cylinder>"
        r = float(cyl.attrib["radius"])
        L = float(cyl.attrib["length"])
        xyz = _parse_floats(c.find("origin").attrib["xyz"])
        rpy = _parse_floats(c.find("origin").attrib["rpy"])
        assert abs(r - 0.1129) < 1e-6, f"{urdf_path.name}: {leg}_foot radius {r} != 0.1129"
        assert abs(L - 0.050) < 1e-6, f"{urdf_path.name}: {leg}_foot length {L} != 0.050"
        assert np.allclose(xyz, [0.0, sign * 0.04582, 0.0], atol=1e-6), f"{leg}_foot origin {xyz}"
        assert abs(abs(rpy[0]) - math.pi / 2.0) < 1e-5, f"{leg}_foot rpy {rpy} not aligned with Y"

    # Verify all 4 thighs share identical symmetric collision box (upstream FL_thigh asymmetry fixed)
    thigh_boxes = []
    for leg in ("FL", "FR", "RL", "RR"):
        tl = links[f"{leg}_thigh"]
        col = tl.find("collision")
        assert col is not None, f"{urdf_path.name}: {leg}_thigh missing collision"
        box = col.find("geometry/box")
        assert box is not None, f"{urdf_path.name}: {leg}_thigh collision must be <box>"
        thigh_boxes.append((_parse_floats(col.find("origin").attrib["xyz"]), _parse_floats(box.attrib["size"])))
    for i in range(1, 4):
        assert np.allclose(thigh_boxes[i][0], thigh_boxes[0][0], atol=1e-6), f"{urdf_path.name}: thigh collision xyz asymmetric"
        assert np.allclose(thigh_boxes[i][1], thigh_boxes[0][1], atol=1e-6), f"{urdf_path.name}: thigh collision box size asymmetric"

    # Verify zero faceted mesh collisions anywhere in URDF
    for lname, lel in links.items():
        for col in lel.findall("collision"):
            assert col.find("geometry/mesh") is None, f"{urdf_path.name}: link {lname} still uses faceted mesh collision"

    return {"total_mass": total_mass, "inertials": inertials, "act_joints": set(act_joints)}


def _audit_mjcf(mjcf_path: Path, urdf_info: dict, expect_zero_meshes: bool) -> dict:
    assert mjcf_path.is_file(), f"Missing MJCF: {mjcf_path}"
    root = ET.parse(mjcf_path).getroot()
    assert root.tag == "mujoco", f"{mjcf_path}: expected <mujoco>, got <{root.tag}>"

    asset_meshes = list(root.findall("./asset/mesh"))
    geom_meshes = [g for g in root.iter("geom") if g.attrib.get("type") == "mesh" or "mesh" in g.attrib]
    if expect_zero_meshes:
        assert len(asset_meshes) == 0 and len(geom_meshes) == 0, (
            f"{mjcf_path.name} must contain ZERO mesh assets/geoms (found {len(asset_meshes)} assets, {len(geom_meshes)} geoms)"
        )

    # Compute merged base_link + head_Link + tail_link reference inertial from URDF
    urdf_in = dict(urdf_info["inertials"])
    merge_parts = [urdf_in[k] for k in ("base_link", "head_Link", "tail_link")]
    M_base = sum(p[0] for p in merge_parts)
    com_base = sum(p[0] * p[1] for p in merge_parts) / M_base
    I_base = np.zeros((3, 3), dtype=np.float64)
    for m_i, xyz_i, I_i in merge_parts:
        d = xyz_i - com_base
        I_base += I_i + m_i * (float(np.dot(d, d)) * np.eye(3) - np.outer(d, d))
    urdf_in["base_link"] = (M_base, com_base, I_base)

    # Audit every body inertial against URDF (mass, CoM, reconstructed 3x3 inertia tensor)
    total_mass = 0.0
    max_I_err = 0.0
    bodies = list(root.iter("body"))
    assert len(bodies) == 17, f"{mjcf_path.name}: expected 17 bodies (base + 4x4 legs), got {len(bodies)}"
    for b in bodies:
        bname = b.attrib["name"]
        inn = b.find("inertial")
        assert inn is not None, f"{mjcf_path.name}: body {bname} missing explicit <inertial>"
        mass = float(inn.attrib["mass"])
        pos = _parse_floats(inn.attrib["pos"])
        quat = _parse_floats(inn.attrib["quat"])
        diagI = _parse_floats(inn.attrib["diaginertia"])
        assert np.all(diagI > 0.0), f"{mjcf_path.name}: non-positive diaginertia on {bname}"
        R = _quat_wxyz_to_R(quat)
        I_rec = R @ np.diag(diagI) @ R.T
        assert bname in urdf_in, f"{mjcf_path.name}: unexpected body {bname}"
        um, upos, uI = urdf_in[bname]
        assert abs(mass - um) < 1e-4, f"{mjcf_path.name}: {bname} mass {mass} != URDF {um}"
        assert np.max(np.abs(pos - upos)) < 1e-4, f"{mjcf_path.name}: {bname} CoM {pos} != URDF {upos}"
        err_I = float(np.max(np.abs(I_rec - uI)))
        max_I_err = max(max_I_err, err_I)
        assert err_I < 1e-4, f"{mjcf_path.name}: {bname} inertia tensor mismatch {err_I:.2e}"
        total_mass += mass

    assert abs(total_mass - urdf_info["total_mass"]) < 0.05, (
        f"{mjcf_path.name}: mass {total_mass:.4f} vs URDF {urdf_info['total_mass']:.4f}"
    )

    # Audit joints (exclude default template joints inside <default>)
    wb = root.find("worldbody")
    assert wb is not None
    mj_joints = {j.attrib["name"]: j for j in wb.iter("joint") if "name" in j.attrib}
    assert set(mj_joints.keys()) == urdf_info["act_joints"], (
        f"{mjcf_path.name}: joint mismatch vs URDF: {set(mj_joints.keys()) ^ urdf_info['act_joints']}"
    )
    for jname, jel in mj_joints.items():
        assert float(jel.attrib.get("armature", "0.0")) == 0.0, f"{mjcf_path.name}: {jname} armature != 0.0"
        assert float(jel.attrib.get("damping", "0.0")) == 0.0, f"{mjcf_path.name}: {jname} damping != 0.0"
        exp_fl = 0.01 if jname.endswith("_foot_joint") else 0.02
        assert abs(float(jel.attrib.get("frictionloss", "0.0")) - exp_fl) < 1e-6, (
            f"{mjcf_path.name}: {jname} frictionloss != {exp_fl}"
        )

    # Audit smooth symmetric wheel collision cylinders
    for leg, sign in (("FL", +1.0), ("FR", -1.0), ("RL", +1.0), ("RR", -1.0)):
        fbody = next(b for b in bodies if b.attrib["name"] == f"{leg}_foot")
        wcols = [g for g in fbody.findall("geom") if g.attrib.get("class") in ("foot", "collision")]
        assert len(wcols) == 1, f"{mjcf_path.name}: {leg}_foot should have 1 collision geom"
        wg = wcols[0]
        assert wg.attrib.get("type") == "cylinder", f"{mjcf_path.name}: {leg}_foot collider must be cylinder"
        sz = _parse_floats(wg.attrib["size"])
        pos = _parse_floats(wg.attrib["pos"])
        assert np.allclose(sz, [0.1129, 0.025], atol=1e-6), f"{mjcf_path.name}: {leg}_foot size {sz}"
        assert np.allclose(pos, [0.0, sign * 0.04582, 0.0], atol=1e-6), f"{mjcf_path.name}: {leg}_foot pos {pos}"
        # Verify visual geoms have contype=0/conaffinity=0 via class="visual"
        for g in fbody.findall("geom"):
            if g is not wg:
                assert g.attrib.get("class") == "visual", f"{mjcf_path.name}: unmasked non-visual geom on {leg}_foot"

    # Audit actuators: 200 / 200 / 320 / 20 Nm and valid joint refs
    act_el = root.find("actuator")
    assert act_el is not None
    motors = act_el.findall("motor")
    assert len(motors) == 16, f"{mjcf_path.name}: expected 16 motors, got {len(motors)}"
    motor_joints = set()
    for mot in motors:
        jref = mot.attrib["joint"]
        assert jref in mj_joints, f"{mjcf_path.name}: actuator {mot.attrib.get('name')} references unknown joint {jref}"
        motor_joints.add(jref)
        cr = _parse_floats(mot.attrib["ctrlrange"])
        if "_hip_" in jref or "_thigh_" in jref:
            exp = 200.0
        elif "_calf_" in jref:
            exp = 320.0
        else:
            exp = 20.0
        assert np.allclose(cr, [-exp, exp], atol=1e-6), f"{mjcf_path.name}: {jref} ctrlrange {cr} != [-{exp}, {exp}]"
    assert motor_joints == urdf_info["act_joints"]

    # Audit sensors: no dangling joint/site references
    sites = {s.attrib["name"]: _parse_floats(s.attrib["pos"]) for s in wb.iter("site") if "name" in s.attrib}
    for req_site, exp_pos in (
        ("imu", [0.0, -0.02341, 0.04927]),
        ("mount", [0.1635, 0.0, 0.1198]),
        ("lidar", [0.34218, 0.0, 0.17851]),
    ):
        assert req_site in sites, f"{mjcf_path.name}: missing required site '{req_site}'"
        assert np.allclose(sites[req_site], exp_pos, atol=1e-5), f"{mjcf_path.name}: site {req_site} pos {sites[req_site]}"

    sensor_el = root.find("sensor")
    if sensor_el is not None:
        for s in sensor_el:
            if "joint" in s.attrib:
                assert s.attrib["joint"] in mj_joints, f"{mjcf_path.name}: sensor {s.attrib.get('name')} dangling joint {s.attrib['joint']}"
            if "site" in s.attrib:
                assert s.attrib["site"] in sites, f"{mjcf_path.name}: sensor {s.attrib.get('name')} dangling site {s.attrib['site']}"
            if s.attrib.get("objtype") == "site" and "objname" in s.attrib:
                assert s.attrib["objname"] in sites, f"{mjcf_path.name}: sensor {s.attrib.get('name')} dangling objname {s.attrib['objname']}"

    # Audit keyframe dimensions (7 freejoint + 16 joints = 23 qpos, 16 ctrl)
    kf = root.find("./keyframe/key")
    if kf is not None:
        qp = _parse_floats(kf.attrib["qpos"])
        ct = _parse_floats(kf.attrib["ctrl"])
        assert len(qp) == 23 and len(ct) == 16, f"{mjcf_path.name}: keyframe len qpos={len(qp)} ctrl={len(ct)}"

    return {"total_mass": total_mass, "max_I_err": max_I_err}


def test_urdf_mjcf_physics_audit() -> None:
    """Audit all four B2-W URDF/MJCF XML assets for mass, inertia, symmetry, limits, and sites."""
    u_off = _audit_urdf(REPO / "assets" / "b2w_urdf" / "b2w_description.urdf", expect_zero_meshes=False)
    u_prm = _audit_urdf(REPO / "assets" / "b2w_urdf" / "b2w_primitive.urdf", expect_zero_meshes=True)
    assert abs(u_off["total_mass"] - u_prm["total_mass"]) < 1e-6

    m_off = _audit_mjcf(REPO / "assets" / "b2w_mjcf" / "b2w.xml", u_off, expect_zero_meshes=False)
    m_prm = _audit_mjcf(REPO / "assets" / "b2w_mjcf" / "b2w_primitive.xml", u_off, expect_zero_meshes=True)
    assert abs(m_off["total_mass"] - m_prm["total_mass"]) < 1e-6

    dm = abs(u_off["total_mass"] - m_off["total_mass"])
    print(
        f"[PASS] urdf_mjcf_physics_audit (URDF={u_off['total_mass']:.4f} kg, MJCF={m_off['total_mass']:.4f} kg, "
        f"dm={dm:.2e} kg, max_I_err={max(m_off['max_I_err'], m_prm['max_I_err']):.2e})"
    )


def test_spec_terrain_command_numpy() -> None:
    """Pure-NumPy verification of spec constants, terrain builders, and deterministic command suites."""
    import supermimic_b2w.command as b2w_cmd
    import supermimic_b2w.spec as b2w_spec
    import supermimic_b2w.terrain as b2w_terrain

    # Spec constants & to_meta()
    assert b2w_spec.SIM_DT == 0.005 and b2w_spec.DECIMATION == 4 and abs(b2w_spec.CONTROL_DT - 0.02) < 1e-9
    assert b2w_spec.Z_STAND_DEFAULT == 0.55 and b2w_spec.Z_RESET_DEFAULT == 0.595
    assert b2w_spec.PIVOT_STEP_FREQ == 1.6 and b2w_spec.PIVOT_STEP_HEIGHT == 0.055
    assert (b2w_spec.KP_HIP, b2w_spec.KD_HIP, b2w_spec.KP_THIGH, b2w_spec.KD_THIGH, b2w_spec.KP_CALF, b2w_spec.KD_CALF) == (
        180.0, 4.5, 115.0, 3.0, 115.0, 3.0
    )
    assert b2w_spec.ACTION_SCALE_LEG == 0.38
    # Pivot gate checks: 0.0 at standstill & cruise/arc turns, 1.0 during pure in-place pivot
    assert b2w_spec.compute_pivot_gate(0.0, 0.0) == 0.0
    assert b2w_spec.compute_pivot_gate(0.7, 0.0) == 0.0
    assert b2w_spec.compute_pivot_gate(0.5, 0.8) == 0.0
    assert b2w_spec.compute_pivot_gate(0.0, 0.8) == 1.0
    assert b2w_spec.compute_pivot_gate(0.05, -0.6) == 1.0
    assert b2w_spec.DEFAULT_BACK_OFFSET == (0.1635, 0.0, 0.1198)
    assert b2w_spec.WHEEL_RADIUS == 0.1129 and b2w_spec.WHEEL_Y_EXTRA == 0.04582
    assert (b2w_spec.EFFORT_LIMIT_HIP, b2w_spec.EFFORT_LIMIT_THIGH, b2w_spec.EFFORT_LIMIT_CALF, b2w_spec.EFFORT_LIMIT_WHEEL) == (
        200.0, 200.0, 320.0, 20.0
    )
    spec = b2w_spec.build_spec(b2w_spec.CANONICAL_JOINTS)
    meta = spec.to_meta()
    for key in ("leg_vel_limit", "sensor_extrinsics", "back_offset", "leg_kp", "leg_kd", "leg_effort_limit"):
        assert key in meta, f"RobotSpec.to_meta() missing '{key}'"
    assert len(meta["leg_vel_limit"]) == 12
    assert "lidar" in meta["sensor_extrinsics"] and "arm_mount" in meta["sensor_extrinsics"]

    # Scan grid & terrain builders (pure NumPy)
    assert len(b2w_terrain.SCAN_X_OFFSETS) == 13 and len(b2w_terrain.SCAN_Y_OFFSETS) == 7
    assert b2w_terrain.TERRAIN_DIM == 91 and b2w_terrain.SCAN_CLIP == 0.50

    z_mix, xm_m, ym_m, res_m, _, tiles_m = b2w_terrain.make_mixed_b2w_grid(scale=1.0, seed=0, return_tiles=True)
    assert z_mix.shape == (2401, 2401) and abs(res_m - 0.03) < 1e-6 and xm_m == -36.0 and ym_m == -36.0
    assert len(tiles_m) == 25 and tiles_m.count("flat") == 5 and tiles_m.count("high_thresholds") == 4
    assert np.isfinite(z_mix).all() and float(z_mix.max()) > 0.14

    z_ev, xm_e, ym_e, res_e, ev_lanes = b2w_terrain.make_eval_b2w_grid(scale=1.0)
    assert np.isfinite(z_ev).all() and abs(res_e - 0.03) < 1e-6 and len(ev_lanes) == 5
    ev_names = [n for n, _ in ev_lanes]
    assert ev_names == [
        "flat_fwd_bwd",
        "low_threshold",
        "high_threshold",
        "asym_gravel",
        "pivot_360",
    ]
    # Check flat_fwd_bwd (y=-12), low_threshold (y=-6: 5/5.5/6cm), high_threshold (y=0: 14cm @ x=2.2,5.0), pivot_360 (y=+12)
    iy_flat = int(round((-12.0 - ym_e) / res_e))
    iy_low = int(round((-6.0 - ym_e) / res_e))
    iy_hi = int(round((0.0 - ym_e) / res_e))
    iy_piv = int(round((12.0 - ym_e) / res_e))
    ix_x22 = int(round((2.2 - xm_e) / res_e))
    ix_x44 = int(round((4.4 - xm_e) / res_e))
    ix_x50 = int(round((5.0 - xm_e) / res_e))
    ix_x66 = int(round((6.6 - xm_e) / res_e))
    assert float(np.abs(z_ev[iy_flat]).max()) < 1e-6, "eval_b2w flat_fwd_bwd lane not flat"
    assert float(np.abs(z_ev[iy_piv]).max()) < 1e-6, "eval_b2w pivot_360 lane not flat"
    assert abs(float(z_ev[iy_low, ix_x22]) - 0.050) < 2e-3
    assert abs(float(z_ev[iy_low, ix_x44]) - 0.055) < 2e-3
    assert abs(float(z_ev[iy_low, ix_x66]) - 0.060) < 2e-3
    assert abs(float(z_ev[iy_hi, ix_x22]) - 0.140) < 2e-3
    assert abs(float(z_ev[iy_hi, ix_x50]) - 0.140) < 2e-3

    z_pg, xm_p, ym_p, res_p, pg_lanes = b2w_terrain.make_playground_diversity_grid(scale=1.0)
    assert np.isfinite(z_pg).all() and abs(res_p - 0.03) < 1e-6 and len(pg_lanes) == 5
    pg_names = [n for n, _ in pg_lanes]

    # Deterministic command suites (pure NumPy)
    clips_b2w, names_b2w = b2w_cmd.make_eval_suite_b2w_np(z_stand=0.55)
    assert names_b2w == ev_names and len(clips_b2w) == 5
    # Lane 4 (pivot_360) must integrate to ~2*pi rad (~360 deg)
    net_yaw = float(np.sum(clips_b2w[4][:, 2]) * b2w_spec.CONTROL_DT)
    assert abs(net_yaw - 2.0 * math.pi) < 0.08, f"pivot_360 net yaw {net_yaw:.4f} rad != 2*pi"

    clips_flat, names_flat = b2w_cmd.make_eval_suite_flat_np(z_stand=0.55)
    assert len(clips_flat) == 5 and len(names_flat) == 5

    clips_pg, names_pg = b2w_cmd.make_eval_suite_playground_np(z_stand=0.55)
    assert names_pg == pg_names and len(clips_pg) == 5

    print(
        f"[PASS] spec_terrain_command_numpy (mixed={z_mix.shape}, eval_b2w={z_ev.shape}, "
        f"playground={z_pg.shape}, pivot_360_yaw={math.degrees(net_yaw):.1f} deg)"
    )


def _extract_string_literals(tree: ast.AST) -> set[str]:
    return {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}


def _extract_imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_cross_module_parity() -> None:
    """AST & constant parity audit across terrain.py, export_onnx.py, sim2sim_mujoco.py, and run_b2w_scan.sh."""
    sim2sim_path = REPO / "tools" / "sim2sim_mujoco.py"
    export_path = REPO / "tools" / "export_onnx.py"
    terrain_path = REPO / "supermimic_b2w" / "terrain.py"
    run_sh_path = REPO / "tools" / "run_b2w_scan.sh"

    assert sim2sim_path.is_file(), f"Missing {sim2sim_path}"
    assert export_path.is_file(), f"Missing {export_path}"
    assert terrain_path.is_file(), f"Missing {terrain_path}"
    assert run_sh_path.is_file(), f"Missing {run_sh_path}"

    sim2sim_src = sim2sim_path.read_text(encoding="utf-8")
    sim2sim_tree = ast.parse(sim2sim_src, filename=str(sim2sim_path))
    export_src = export_path.read_text(encoding="utf-8")
    export_tree = ast.parse(export_src, filename=str(export_path))

    # 1. sim2sim_mujoco.py MUST have ZERO PyTorch / Isaac Sim dependencies
    sim2sim_imports = _extract_imported_roots(sim2sim_tree)
    for forbidden in ("torch", "isaaclab", "isaacsim", "omni", "pxr"):
        assert forbidden not in sim2sim_imports, f"sim2sim_mujoco.py must not import '{forbidden}'"

    # 2. Verify bit-exact terrain, scan-grid, LiDAR & command parity between core-physics and sim2sim_mujoco.py
    import supermimic_b2w.command as b2w_cmd
    import supermimic_b2w.terrain as b2w_terrain
    import tools.sim2sim_mujoco as sim2sim_mod

    sim2sim_lits = _extract_string_literals(sim2sim_tree)
    assert sim2sim_mod.SCAN_X_OFFSETS == b2w_terrain.SCAN_X_OFFSETS
    assert sim2sim_mod.SCAN_Y_OFFSETS == b2w_terrain.SCAN_Y_OFFSETS
    assert sim2sim_mod.TERRAIN_DIM == b2w_terrain.TERRAIN_DIM == 91
    assert sim2sim_mod.SCAN_CLIP == b2w_terrain.SCAN_CLIP
    assert sim2sim_mod._FOOTPRINT_OFFSETS == b2w_terrain._FOOTPRINT_OFFSETS

    max_grid_diff = 0.0
    for suite_name, fn_core, fn_mj in (
        ("eval_b2w", b2w_terrain.make_eval_b2w_grid, sim2sim_mod.build_eval_b2w_numpy),
        ("playground_diversity", b2w_terrain.make_playground_diversity_grid, sim2sim_mod.build_playground_diversity_numpy),
    ):
        z_c, xm_c, ym_c, res_c, lanes_c = fn_core(scale=1.0)
        t_mj = fn_mj(scale=1.0)
        assert z_c.shape == t_mj.z.shape, f"{suite_name}: shape mismatch {z_c.shape} vs {t_mj.z.shape}"
        diff = float(np.max(np.abs(z_c - t_mj.z)))
        max_grid_diff = max(max_grid_diff, diff)
        assert diff == 0.0, f"{suite_name}: heightfield mismatch {diff:.2e} between terrain.py and sim2sim_mujoco.py"
        assert xm_c == t_mj.x_min and ym_c == t_mj.y_min and res_c == t_mj.res and lanes_c == t_mj.eval_lanes

    max_cmd_diff = 0.0
    for suite_name, fn_c in (
        ("eval_b2w", b2w_cmd.make_eval_suite_b2w_np),
        ("flat", b2w_cmd.make_eval_suite_flat_np),
        ("playground_diversity", b2w_cmd.make_eval_suite_playground_np),
    ):
        clips_c, names_c = fn_c(z_stand=0.56)
        clips_mj = sim2sim_mod.build_eval_commands(suite_name, z_stand=0.56)
        assert [n for n, _ in clips_mj] == names_c
        for a_c, (_, a_mj) in zip(clips_c, clips_mj):
            d_c = float(np.max(np.abs(a_c - a_mj)))
            max_cmd_diff = max(max_cmd_diff, d_c)
            assert d_c == 0.0, f"{suite_name}: command mismatch {d_c:.2e} between command.py and sim2sim_mujoco.py"

    # Pure-NumPy LidarElevationSim smoke check
    t_b2w_np = sim2sim_mod.build_eval_b2w_numpy(scale=1.0)
    lidar_clean = sim2sim_mod.LidarElevationSim(cfg=sim2sim_mod.LidarSimCfg.clean(), seed=0)
    lidar_real = sim2sim_mod.LidarElevationSim(cfg=sim2sim_mod.LidarSimCfg.realistic(), seed=0)
    p_probe = np.array([1.0, -12.0, 0.60], dtype=np.float64)
    R_id = np.eye(3, dtype=np.float64)
    sc_clean = lidar_clean.sample(p_probe, R_id, t_b2w_np)
    sc_real = lidar_real.sample(p_probe, R_id, t_b2w_np)
    assert sc_clean.shape == (91,) and sc_real.shape == (91,)
    assert np.isfinite(sc_clean).all() and np.isfinite(sc_real).all()
    assert float(np.abs(sc_real).max()) <= sim2sim_mod.SCAN_CLIP + 1e-6

    # Ensure all 14 required stress conditions appear in sim2sim_mujoco.py
    req_conditions = (
        "nominal",
        "realistic_lidar",
        "const_goal",
        "delay_10ms",
        "delay_20ms",
        "low_friction",
        "soft_contact_gravel",
        "bouncy_hard_contact",
        "payload_10kg",
        "sensor_bias",
        "push_disturb",
        "lidar_severe_dropout",
        "raw_stiction",
        "combined_real",
    )
    for cond in req_conditions:
        assert cond in sim2sim_lits, f"sim2sim_mujoco.py missing required stress condition '{cond}'"

    # 2b. Verify pivot_gate, arm-mount compute_ref_acc, and OnnxPolicyRunner internal phase stepping
    assert sim2sim_mod.compute_pivot_gate(0.0, 0.0) == 0.0
    assert sim2sim_mod.compute_pivot_gate(0.6, 0.8) == 0.0
    assert sim2sim_mod.compute_pivot_gate(0.0, 0.8) == 1.0
    clip_const_piv = np.zeros((10, 4), dtype=np.float32)
    clip_const_piv[:, 2] = 0.8
    acc_piv = sim2sim_mod.compute_ref_acc(clip_const_piv)
    assert abs(float(acc_piv[5, 0]) - (-(0.8**2) * 0.1635)) < 1e-5
    assert abs(float(acc_piv[5, 1])) < 1e-5

    # Stub-test OnnxPolicyRunner internal phase clock for obs_dim=52 (without needing onnxruntime)
    runner_stub = object.__new__(sim2sim_mod.OnnxPolicyRunner)
    runner_stub.obs_dim = 52
    runner_stub.goal_dim = 40
    runner_stub.H = 8
    runner_stub.act_dim = 16
    runner_stub.action_clip = 3.0
    runner_stub.leg_idx = list(range(12))
    runner_stub.default_q_leg = np.zeros(12, dtype=np.float32)
    runner_stub.leg_action_scales = np.full(12, 0.3, dtype=np.float32)
    runner_stub.action_scale_wheel = 12.0
    runner_stub.wheel_vel_limit = 50.0
    runner_stub.use_gait_phase = True
    runner_stub.pivot_step_freq = 1.6
    runner_stub._expects_scan = False
    runner_stub.obs_hist = np.zeros((1, 8, 52), dtype=np.float32)
    runner_stub.a_prev = np.zeros(16, dtype=np.float32)
    runner_stub.pivot = object()
    runner_stub.alignment = None
    runner_stub.reset()
    assert runner_stub.pivot is None

    class _DummySess:
        def run(self, _out, feed):
            assert feed["obs_hist"].shape == (1, 8, 52)
            return [np.zeros((1, 16), dtype=np.float32)]

    runner_stub.session = _DummySess()
    g_piv = np.tile(np.array([0.0, 0.0, 0.8, 0.56], dtype=np.float32), 10)
    g_std = np.tile(np.array([0.0, 0.0, 0.0, 0.56], dtype=np.float32), 10)
    z12, z4, z3 = np.zeros(12, np.float32), np.zeros(4, np.float32), np.zeros(3, np.float32)
    runner_stub.infer(z12, z12, z4, z3, np.array([0, 0, -1], np.float32), g_piv)
    assert abs(runner_stub.phi - (2.0 * math.pi * 1.6 * 0.02)) < 1e-6
    assert abs(float(runner_stub.obs_hist[0, -1, 50])) < 1e-6 and abs(float(runner_stub.obs_hist[0, -1, 51]) - 1.0) < 1e-6
    runner_stub.infer(z12, z12, z4, z3, np.array([0, 0, -1], np.float32), g_piv)
    assert float(runner_stub.obs_hist[0, -1, 50]) > 0.15
    runner_stub.infer(z12, z12, z4, z3, np.array([0, 0, -1], np.float32), g_std)
    assert runner_stub.phi == 0.0 and float(runner_stub.obs_hist[0, -1, 50]) == 0.0 and float(runner_stub.obs_hist[0, -1, 51]) == 0.0

    # 3. Verify JSON deploy metadata key parity between export_onnx.py and sim2sim_mujoco.py
    export_lits = _extract_string_literals(export_tree)
    req_meta_keys = (
        "scan_dim",
        "scan_x_offsets",
        "scan_y_offsets",
        "scan_clip",
        "z_stand",
        "default_q",
        "spec",
        "obs_layout",
        "cmd_layout",
        "hist",
        "goal_frames",
        "leg_vel_limit",
        "back_offset",
    )
    for k in req_meta_keys:
        assert k in export_lits, f"export_onnx.py missing metadata key '{k}'"
    for k in ("scan_dim", "scan_x_offsets", "scan_y_offsets", "scan_clip", "z_stand", "default_q", "spec"):
        assert k in sim2sim_lits, f"sim2sim_mujoco.py does not reference metadata key '{k}'"

    # 4. Verify internal symbol imports across all repo Python files
    all_py = sorted(
        list((REPO / "supermimic_b2w").glob("*.py"))
        + list((REPO / "tools").glob("*.py"))
        + list((REPO / "assets").glob("*.py"))
    )
    mod_defs: dict[str, set[str]] = {}
    script_flags: dict[str, set[str]] = {}
    for py in all_py:
        rel = py.relative_to(REPO)
        parts = list(rel.with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        src_text = py.read_text(encoding="utf-8")
        tree = ast.parse(src_text, filename=str(py))
        defs: set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defs.add(node.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        defs.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                defs.add(node.target.id)
            elif isinstance(node, ast.ImportFrom):
                for al in node.names:
                    defs.add(al.asname or al.name)
            elif isinstance(node, ast.Try):
                for sub in node.body + node.orelse + node.finalbody:
                    if isinstance(sub, ast.ImportFrom):
                        for al in sub.names:
                            defs.add(al.asname or al.name)
        mod_defs[".".join(parts)] = defs

        flags: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-"):
                        flags.add(arg.value)
        if "AppLauncher.add_app_launcher_args" in src_text:
            flags.update({"--headless", "--enable_cameras", "--device", "--livestream", "--xr", "--kit_args"})
        script_flags[rel.as_posix()] = flags

    n_imports = 0
    for py in all_py:
        pkg = ".".join(py.relative_to(REPO).with_suffix("").parts[:-1])
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    target = pkg + ("." + node.module if node.module else "")
                elif node.module and (node.module.startswith("supermimic_b2w") or node.module.startswith("tools")):
                    target = node.module
                else:
                    continue
                assert target in mod_defs, f"{py.name}:{node.lineno}: unknown internal module '{target}'"
                for al in node.names:
                    if al.name == "*":
                        continue
                    n_imports += 1
                    assert al.name in mod_defs[target], f"{py.name}:{node.lineno}: '{al.name}' not defined in '{target}'"

    # 5. Verify run_b2w_scan.sh references valid scripts, LF-only endings, and valid CLI flags
    sh_bytes = run_sh_path.read_bytes()
    assert b"\r\n" not in sh_bytes, "tools/run_b2w_scan.sh must use LF line endings (no CRLF)"
    sh_text = sh_bytes.decode("utf-8")
    for script_ref in (
        "assets/fetch_official_meshes.py",
        "tools/selftest_cpu.py",
        "tools/calibrate.py",
        "supermimic_b2w/train.py",
        "tools/eval_video.py",
        "tools/diag_sim2real.py",
        "tools/export_onnx.py",
        "tools/sim2sim_mujoco.py",
        "tools/compare_runs.py",
    ):
        assert script_ref in sh_text, f"run_b2w_scan.sh missing pipeline step '{script_ref}'"
        assert (REPO / script_ref).is_file(), f"run_b2w_scan.sh references missing file '{script_ref}'"

    sh_joined = re.sub(r"\\\r?\n\s*", " ", sh_text)
    n_cli_flags = 0
    for line in sh_joined.splitlines():
        m = re.search(r"(assets/\S+\.py|tools/\S+\.py|supermimic_b2w/\S+\.py)(.*)", line)
        if not m:
            continue
        sc, rest = m.group(1), m.group(2)
        used = re.findall(r"(?<!\S)(--[a-zA-Z0-9_-]+)", rest)
        n_cli_flags += len(used)
        unknown = [u for u in used if u not in script_flags.get(sc, set())]
        assert not unknown, f"run_b2w_scan.sh passes unknown CLI flag(s) to {sc}: {unknown}"

    print(
        f"[PASS] cross_module_parity (grid_diff={max_grid_diff:.1e}, cmd_diff={max_cmd_diff:.1e}, "
        f"imports={n_imports}, cli_flags={n_cli_flags}, 14_conditions=OK, deploy_json_keys=OK)"
    )


def test_git_no_large_meshes() -> None:
    """Verify no multi-MB mesh binaries (.dae/.obj/.STL/.stl) are tracked by git."""
    if not (REPO / ".git").exists():
        print("[PASS] git_no_large_meshes (not a git checkout; skipped git ls-files)")
        return
    res = subprocess.run(
        ["git", "ls-files"],
        cwd=str(REPO),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        print("[PASS] git_no_large_meshes (git ls-files unavailable)")
        return
    tracked = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    bad_ext = (".dae", ".obj", ".stl", ".pt", ".pth", ".onnx", ".mp4")
    offenders = [f for f in tracked if f.lower().endswith(bad_ext)]
    assert not offenders, f"Forbidden binary/mesh files tracked by git: {offenders}"
    large = [f for f in tracked if (REPO / f).is_file() and (REPO / f).stat().st_size > 2 * 1024 * 1024]
    assert not large, f"Files > 2 MiB tracked by git: {large}"
    print(f"[PASS] git_no_large_meshes ({len(tracked)} tracked files, 0 forbidden binaries)")


def test_pivot_control() -> None:
    from tools.pivot_control import PivotControl, pivot_checks

    legs = [f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]
    wheels = [f"{leg}_foot_joint" for leg in ("FL", "FR", "RL", "RR")]
    ctrl = PivotControl(legs, wheels, 7, 0.02, 1.6)
    goal = np.tile([0.0, 0.0, 0.75, 0.55], (10, 1)).astype(np.float32)
    ctrl.update(math.pi - 0.01, 0.0, goal, (1.0, 2.0))
    corrected, _ = ctrl.update(-math.pi + 0.01, 0.75, goal, (1.1, 2.0))
    assert abs(corrected[0, 2] - 0.7425) < 1e-5 and ctrl.mirrored
    assert np.allclose(corrected[:, 0], 0.075)
    assert np.all(goal[:, 2] == 0.75) and np.all(goal[:, 0] == 0.0)
    hist = np.arange(8 * 52, dtype=np.float32).reshape(1, 8, 52)
    scan = np.arange(91, dtype=np.float32)[None, :]
    h, g, z = ctrl.inputs(hist, goal, scan)
    np.testing.assert_array_equal(h[0, 0, [0, 4, 24, 28, 29, 30, 32, 34, 50]], [-1, 5, 25, -28, 29, -30, -32, -35, 50])
    assert z[0, 0] == 6 and z[0, 7] == 13 and g[0, 2] == -0.75
    for actual, original in zip(ctrl.inputs(h, g, z), (hist, goal, scan)):
        np.testing.assert_array_equal(actual, original)
    a = hist[0, 0, 34:50]
    np.testing.assert_array_equal(ctrl.action(ctrl.action(a)), a)
    if HAS_TORCH:
        args = (torch.from_numpy(hist), torch.from_numpy(goal), torch.from_numpy(scan))
        for transformed, expected in zip(ctrl.inputs(*args), (h, g, z)):
            np.testing.assert_array_equal(transformed.numpy(), expected)
        np.testing.assert_array_equal(ctrl.action(torch.from_numpy(a)).numpy(), ctrl.action(a))
    np.testing.assert_array_equal(hist.ravel(), np.arange(hist.size))
    reverse = goal.copy()
    reverse[:, 2] *= -1
    corrected, _ = ctrl.update(math.pi / 2, -0.75, reverse, (1.0, 2.04))
    assert np.allclose(corrected[:, 0], -0.04) and np.allclose(corrected[:, 2], -0.50)
    corrected, _ = ctrl.update(math.pi / 2, 0.75, goal, (1.0, 2.0))
    assert np.allclose(corrected[:, 2], 0.95)
    ctrl.update(math.pi / 2, -0.75, reverse, (1.0, 2.0))
    assert not ctrl.mirrored and ctrl.inputs(hist, goal, scan)[0] is hist
    from tools.pivot_control import WheelAlignment
    align = WheelAlignment(legs, wheels, 7)
    flat = np.zeros((1, 91), dtype=np.float32)
    straight = goal.copy()
    straight[:, 2] = 0
    assert align.weight(flat, straight) == 0.5
    curb = flat.copy()
    curb[:, 28:35] = 0.05
    assert 0.0 < align.weight(curb, straight) < 0.5
    for _ in range(15):
        assert align.weight(curb, straight) >= 0
    assert align.weight(curb, straight) == 0
    assert 0 < align.weight(flat, straight) < 0.5
    align.reset()
    assert align.weight(flat, goal) == 0.0
    align.reset()
    assert align.weight(flat, straight) == 0.5
    for _ in range(7):
        high_weight = align.weight(2 * curb, straight)
    assert high_weight == 0.0  # Release within 140 ms on a high step.
    checks = dict(pivot_checks(0.55, 0.02))
    assert abs(np.rad2deg(checks["pivot_reverse"][:, 2].sum() * 0.02) + 360) < 0.2
    assert abs(checks["pivot_switch"][:, 2].sum()) < 1e-4
    print("[PASS] pivot_control")


def test_motion_metrics() -> None:
    from tools.motion_metrics import motion_metrics, wheel_alignment

    dx = wheel_alignment([[0.3, 0.2, -0.3, -0.31], [0.2, 0.3, -0.3, -0.33]])
    assert abs(dx["front"]["mean_abs_m"] - 0.1) < 1e-6
    assert abs(dx["rear"]["max_abs_m"] - 0.03) < 1e-6 and dx["rear"]["within_2cm_frac"] == 0.5

    n = 100
    poses = np.zeros((n + 1, 3))
    poses[:, 2] = np.angle(np.exp(1j * np.linspace(0, 2 * np.pi, n + 1)))
    poses[20, :2] = [0.3, 0.4]
    wb = np.full((n, 2), 0.6)
    wb[19:24, 0] = 0.4
    wheels = np.full((n, 4, 3), 5.4)
    az = np.ones(n)
    az[24] = -3.0
    args = (0.02, poses, np.full(n, np.pi), az, wb, wheels, np.zeros((n, 4)),
            np.ones((n, 2)), np.tile([True, False, False, True], (n, 1)))
    m = motion_metrics("pivot_360", *args)
    assert abs(m["heading_deg"] - 360.0) < 1e-6 and m["heading_error_deg"] < 1e-6
    assert m["max_drift_m"] == 0.5 and m["diagonal_support_frac"] == 1.0
    assert m["left"]["below_054_s"] == 0.1 and m["right"]["below_054_s"] == 0
    assert m["startup_az_peak"] == 3.0 and m["steady_az_peak"] == 1.0
    rates = np.r_[np.full(40, np.pi), np.zeros(10), np.full(40, -np.pi), np.zeros(10)]
    stopped = motion_metrics("pivot_switch", 0.02, np.zeros_like(poses), rates, *args[3:])
    assert stopped["heading_error_deg"] < 1e-6 and stopped["last_second_yaw_range_deg"] == 0.0
    assert abs(stopped["before_reverse_error_deg"] - 144.0) < 1e-6
    assert motion_metrics("high_threshold", *args)["all_wheels_past_last_edge"]
    wheels[-1, 3, 0] = 5.2
    assert not motion_metrics("high_threshold", *args)["all_wheels_past_last_edge"]
    print("[PASS] motion_metrics")


def test_mujoco_optional_smoke() -> None:
    """Optional MuJoCo XML compile & standing wheel-touch check (runs in venv_mujoco)."""
    if not HAS_MUJOCO:
        print("[SKIP] mujoco_optional_smoke (mujoco not installed in this Python env)")
        return
    prm_xml = REPO / "assets" / "b2w_mjcf" / "b2w_primitive.xml"
    model = mujoco.MjModel.from_xml_path(str(prm_xml))
    data = mujoco.MjData(model)
    assert model.nu == 16, f"Expected 16 actuators, got {model.nu}"
    assert abs(float(model.body_mass.sum()) - 82.419857) < 0.05, f"MuJoCo total mass {model.body_mass.sum():.4f}"
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    # Check all 4 wheel cylinder collision geom centers sit at z ≈ wheel_radius (0.1129 m)
    bottoms = []
    for leg in ("FL", "FR", "RL", "RR"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_wheel_collision")
        assert gid >= 0, f"Missing geom {leg}_wheel_collision"
        bottoms.append(float(data.geom_xpos[gid, 2]) - 0.1129)
    max_err = max(abs(b) for b in bottoms)
    assert max_err < 2e-3, f"MuJoCo home keyframe wheel bottoms not near 0: {bottoms}"
    print(f"[PASS] mujoco_optional_smoke (mass={model.body_mass.sum():.4f} kg, wheel_bottom_err={max_err:.2e} m)")


# ===========================================================================
# PART 2: Full PyTorch CPU Mode (automatically executed when torch is present)
# ===========================================================================


def test_rotations() -> None:
    from supermimic_b2w.rotations import mat_to_6d, mat_to_quat, quat_to_mat, so3_exp, so3_log, yaw_mat

    torch.manual_seed(0)
    rv = torch.randn(32, 3) * 0.8
    R = so3_exp(rv)
    I = torch.eye(3).expand(32, 3, 3)
    assert torch.allclose(R @ R.transpose(-1, -2), I, atol=1e-5)
    assert torch.allclose(quat_to_mat(mat_to_quat(R)), R, atol=1e-5)
    assert torch.allclose(so3_log(R), rv, atol=1e-4)
    assert mat_to_6d(R).shape == (32, 6)
    yaw_ang = torch.linspace(-math.pi, math.pi, 16)
    Rz = so3_exp(torch.stack((torch.zeros_like(yaw_ang), torch.zeros_like(yaw_ang), yaw_ang), -1))
    assert torch.allclose(yaw_mat(Rz), Rz, atol=1e-5)
    print("[PASS] rotations")


def test_back_acceleration_physics() -> None:
    """Verify rigid-body a_P = a_O + alpha x r + w x (w x r) at B2-W Kinova Gen3 mount (0.1635, 0, 0.1198)."""
    from supermimic_b2w.mdp import compute_back_acceleration
    from supermimic_b2w.spec import CONTROL_DT, DEFAULT_BACK_OFFSET

    dt = CONTROL_DT
    rx, ry, rz = DEFAULT_BACK_OFFSET
    r_mount = torch.tensor([rx, ry, rz], dtype=torch.float32)
    I = torch.eye(3).unsqueeze(0)
    z3 = torch.zeros(1, 3)
    q = torch.zeros(1, 12)
    qd = torch.zeros(1, 16)

    # 1. Pure linear acceleration
    a_true = torch.tensor([[1.5, -0.5, 2.0]])
    S0 = (z3, I, z3, z3, q, qd)
    S1 = (z3, I, a_true * dt, z3, q, qd)
    a_mnt, alpha_b, _ = compute_back_acceleration(S0, S1, r_mount, dt=dt)
    assert torch.allclose(a_mnt, a_true, atol=1e-5), a_mnt
    assert torch.allclose(alpha_b, z3, atol=1e-5)

    # 2. Pure pitch angular acceleration alpha_y = 10 rad/s^2:
    #    alpha x r = (0, alpha_y, 0) x (rx, 0, rz) = (alpha_y * rz, 0, -alpha_y * rx)
    #    w_mid x (w_mid x r) = (-w_y^2 * rx, 0, -w_y^2 * rz)
    alpha_y = 10.0
    w1 = torch.tensor([[0.0, alpha_y * dt, 0.0]])
    w_mid_y = 0.5 * alpha_y * dt
    S0 = (z3, I, z3, z3, q, qd)
    S1 = (z3, I, z3, w1, q, qd)
    a_mnt, alpha_b, _ = compute_back_acceleration(S0, S1, r_mount, dt=dt)
    expected = torch.tensor(
        [[alpha_y * rz - (w_mid_y**2) * rx, 0.0, -alpha_y * rx - (w_mid_y**2) * rz]]
    )
    assert torch.allclose(a_mnt, expected, atol=1e-5), (a_mnt, expected)
    assert torch.allclose(alpha_b, torch.tensor([[0.0, alpha_y, 0.0]]), atol=1e-4)

    # 3. Steady yaw rate wz = 2.0 rad/s -> centripetal (-wz^2 * rx, 0, 0) due to forward mount x=0.1635 m!
    wz = 2.0
    w_yaw = torch.tensor([[0.0, 0.0, wz]])
    S0 = (z3, I, z3, w_yaw, q, qd)
    S1 = (z3, I, z3, w_yaw, q, qd)
    a_mnt, _, _ = compute_back_acceleration(S0, S1, r_mount, dt=dt)
    assert torch.allclose(a_mnt, torch.tensor([[-(wz**2) * rx, 0.0, 0.0]]), atol=1e-5), a_mnt
    print("[PASS] back_acceleration_physics")


def test_spec_and_wheel_fk() -> None:
    """Verify B2-W order-independent RobotSpec, 4-wheel FK accuracy, anti-splay, symmetry, and soft limits."""
    from supermimic_b2w.command import CommandLib
    from supermimic_b2w.mdp import MDP, RewardCfg
    from supermimic_b2w.spec import (
        ACTION_SCALE_HIP,
        EFFORT_LIMIT_CALF,
        EFFORT_LIMIT_HIP,
        URDF_LIMIT_CALF,
        URDF_LIMIT_HIP,
        URDF_LIMIT_THIGH,
        VEL_LIMIT_CALF,
        VEL_LIMIT_HIP,
        Z_STAND_DEFAULT,
        build_spec,
        default_joint_pos_for_names,
    )

    # Breadth-first PhysX ordering (all hips, thighs, calves, wheels)
    bfs_joints = [
        "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
        "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
        "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
        "FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint",
    ]
    q_lo = torch.tensor([URDF_LIMIT_HIP[0]] * 4 + [URDF_LIMIT_THIGH[0]] * 4 + [URDF_LIMIT_CALF[0]] * 4 + [-1e6] * 4)
    q_hi = torch.tensor([URDF_LIMIT_HIP[1]] * 4 + [URDF_LIMIT_THIGH[1]] * 4 + [URDF_LIMIT_CALF[1]] * 4 + [1e6] * 4)
    spec = build_spec(bfs_joints, q_lo=q_lo, q_hi=q_hi)
    assert spec.hip_local_idx == [0, 1, 2, 3]
    assert spec.calf_local_idx == [8, 9, 10, 11]
    assert all(abs(spec.leg_action_scales[i] - ACTION_SCALE_HIP) < 1e-6 for i in spec.hip_local_idx)
    assert all(abs(spec.leg_effort_limit[i] - EFFORT_LIMIT_HIP) < 1e-6 for i in spec.hip_local_idx)
    assert all(abs(spec.leg_effort_limit[i] - EFFORT_LIMIT_CALF) < 1e-6 for i in spec.calf_local_idx)
    assert all(abs(spec.leg_vel_limit[i] - VEL_LIMIT_HIP) < 1e-6 for i in spec.hip_local_idx)
    assert all(abs(spec.leg_vel_limit[i] - VEL_LIMIT_CALF) < 1e-6 for i in spec.calf_local_idx)

    default_q = default_joint_pos_for_names(bfs_joints, "cpu")
    cmd = CommandLib.eval_suite_flat(device="cpu", z_stand=Z_STAND_DEFAULT)
    mdp = MDP(spec, cmd, default_q=default_q, cfg=RewardCfg())

    # 1. Exact B2-W 4-wheel FK touch height: default pose (hip=0, thigh=0.88, calf=-1.66) -> z_touch = 0.58470 m
    z_touch_exact = 0.35 * (math.cos(0.88) + math.cos(0.88 - 1.66)) + 0.1129
    p_touch = torch.tensor([[0.0, 0.0, z_touch_exact]])
    R_id = torch.eye(3).unsqueeze(0)
    q_def = mdp.default_q_leg.unsqueeze(0)
    pw, rz = mdp.wheel_geometry(p_touch, R_id, q_def)
    bottoms = pw[0, :, 2] - rz[0]
    assert float(bottoms.abs().max()) < 1e-4, f"Expected B2-W wheel bottoms near 0, got {bottoms}"
    # Verify lateral L/R wheel track symmetry: +/-(0.072 + 0.11973 + 0.04582) = +/-0.23755 m
    y_track = 0.072 + 0.11973 + 0.04582
    assert torch.allclose(pw[0, :, 1], torch.tensor([y_track, -y_track, y_track, -y_track]), atol=1e-5)

    # 2. Hip splay penalized far more strongly than thigh flex
    z3 = torch.zeros(1, 3)
    qd0 = torch.zeros(1, 16)
    a0 = torch.zeros(1, 16)
    f0 = torch.tensor([0], dtype=torch.long)

    q_splay = q_def.clone()
    q_splay[0, spec.hip_local_idx] += 0.25
    q_flex = q_def.clone()
    q_flex[0, spec.thigh_local_idx] += 0.25
    S_base = (torch.tensor([[0.0, 0.0, Z_STAND_DEFAULT]]), R_id, z3, z3, q_def, qd0)
    S_splay = (torch.tensor([[0.0, 0.0, Z_STAND_DEFAULT]]), R_id, z3, z3, q_splay, qd0)
    S_flex = (torch.tensor([[0.0, 0.0, Z_STAND_DEFAULT]]), R_id, z3, z3, q_flex, qd0)
    r_splay, _, t_splay = mdp.reward(S_base, S_splay, f0, a0, a0, terms=True)
    r_flex, _, _ = mdp.reward(S_base, S_flex, f0, a0, a0, terms=True)
    assert float(r_splay) < float(r_flex) - 0.02, f"Hip splay should cost more than flex: {r_splay} vs {r_flex}"
    assert abs(math.degrees(float(t_splay["hip_dev_rms"])) - math.degrees(0.25)) < 1e-3

    # 3. Wheel lift penalty activates when chassis is lifted above z_touch
    S_air = (torch.tensor([[0.0, 0.0, z_touch_exact + 0.07]]), R_id, z3, z3, q_def, qd0)
    _, _, t_air = mdp.reward(S_base, S_air, f0, a0, a0, terms=True)
    assert float(t_air["wheel_lift_pen"]) < -1e-4 and float(t_air["wheel_lift_m"]) > 0.05

    # 4. L/R scissor asymmetry penalized more than equal-L2 symmetric leg flex
    q_sym = q_def.clone()
    q_sym[0, mdp._fk_thigh[0]] += 0.20
    q_sym[0, mdp._fk_thigh[1]] += 0.20
    q_scis = q_def.clone()
    q_scis[0, mdp._fk_thigh[0]] += 0.20
    q_scis[0, mdp._fk_thigh[1]] -= 0.20
    r_sym, _, t_sym = mdp.reward(S_base, (S_base[0], R_id, z3, z3, q_sym, qd0), f0, a0, a0, terms=True)
    r_scis, _, t_scis = mdp.reward(S_base, (S_base[0], R_id, z3, z3, q_scis, qd0), f0, a0, a0, terms=True)
    assert float(t_sym["leg_sym_rms"]) < 1e-5 and float(t_scis["leg_sym_rms"]) > 0.15
    assert float(r_scis) < float(r_sym) - 1e-3
    # A diagonal is only as good as its worse wheel. Check both swing phases and the off gate.
    pivot_cmd = CommandLib.eval_suite_b2w(device="cpu")
    pivot = MDP(spec, pivot_cmd, default_q=default_q,
                cfg=RewardCfg(w_pivot_step=0.0, w_pivot_step_sq=0.0, w_pivot_pair=-2.0))
    turn = pivot_cmd.clip_start[-1:] + 100

    # Shifting both right wheels together preserves wheelbase but must cost alignment on flat ground.
    align = MDP(spec, pivot_cmd, default_q=default_q, cfg=RewardCfg(w_wheel_align=-60.0))
    q_shift = q_def.clone()
    q_shift[0, align._fk_thigh[1::2]] += 0.20
    q_shift.requires_grad_()
    left, right = align.wheelbase_lr(q_shift)
    torch.testing.assert_close(left, right)

    def alignment(q, frame):
        state = (p_touch, R_id, z3, z3, q, qd0)
        return align.reward(state, state, frame, a0, a0, terms=True)[2]["wheel_align_pen"]

    assert alignment(q_def, f0).item() == 0.0 and alignment(q_shift, turn).item() == 0.0
    dx = align.wheel_body_positions(q_shift)[0, 0, 0] - align.wheel_body_positions(q_shift)[0, 1, 0]
    cost = alignment(q_shift, f0)
    torch.testing.assert_close(cost[0], -60.0 * align.dt * 2.0 * dx.square())
    assert cost.item() < 0.0
    grad = torch.autograd.grad(cost.sum(), q_shift)[0]
    assert (grad[0, align._fk_thigh[1::2]] < 0).all() and (grad[0, align._fk_thigh[::2]] > 0).all()

    def pair_reward(lift, phase, frame=turn):
        q = q_def.clone()
        q[0, lift] -= 0.20
        state = (p_touch, R_id, z3, z3, q, qd0)
        _, _, terms = pivot.reward(state, state, frame, a0, a0, phi=torch.tensor([phase]), terms=True)
        return float(terms["pivot_step"])

    for phase, swing, support in [(math.pi / 2, [8, 11], 9), (-math.pi / 2, [9, 10], 8)]:
        assert pair_reward(swing, phase) > pair_reward(swing[:1], phase)
        assert pair_reward(swing, phase) > pair_reward(swing + [support], phase)
        assert pair_reward(swing, phase, f0) == 0.0
    print(f"[PASS] spec_and_wheel_fk (z_touch={z_touch_exact:.4f} m, bottom_err={float(bottoms.abs().max()):.2e} m)")


def test_terrain_b2w_and_scan_noise() -> None:
    """Verify exact barycentric height vs trimesh, smooth_height, relief, and relief_noisy across all B2-W presets."""
    from supermimic_b2w.rotations import so3_exp
    from supermimic_b2w.terrain import SCAN_CLIP, SCAN_X_OFFSETS, SCAN_Y_OFFSETS, TERRAIN_DIM, ScanNoiseCfg, build_terrain

    assert build_terrain("flat", device="cpu") is None
    has_trimesh = True
    try:
        import trimesh  # noqa: F401
    except ImportError:
        has_trimesh = False

    max_mesh_err = 0.0
    for preset in ("eval_b2w", "playground_diversity", "mixed_b2w"):
        t = build_terrain(preset, device="cpu", scale=1.0, seed=0)
        assert t is not None and t.terrain_dim == TERRAIN_DIM
        if has_trimesh:
            mesh = t.to_trimesh()
            verts = torch.from_numpy(mesh.vertices.copy()).float()
            faces = torch.from_numpy(mesh.faces.copy()).long()
            sample_f = faces[:: max(len(faces) // 256, 1)]
            bary = torch.tensor([0.25, 0.35, 0.40], dtype=torch.float32)
            tri_pts = bary[0] * verts[sample_f[:, 0]] + bary[1] * verts[sample_f[:, 1]] + bary[2] * verts[sample_f[:, 2]]
            err = float((t.height(tri_pts[:, :2]) - tri_pts[:, 2]).abs().max())
            max_mesh_err = max(max_mesh_err, err)
            assert err < 1e-5, f"{preset}: heightfield/trimesh mismatch {err:.2e}"

    t_eval = build_terrain("eval_b2w", device="cpu", scale=1.0)
    assert t_eval is not None and len(t_eval.eval_lanes) == 5

    # smooth_height attenuates sharp 14 cm threshold on lane 2 (y=0.0)
    xs = torch.linspace(1.0, 9.0, 200)
    lane2_xy = torch.stack((xs, torch.full_like(xs, 0.0)), dim=-1)
    h_raw = t_eval.height(lane2_xy)
    h_sm = t_eval.smooth_height(lane2_xy)
    assert float(h_raw.max()) > 0.135
    assert float(h_sm.max()) < 0.075, f"smooth_height should attenuate 0.30m-wide 14cm threshold, got {float(h_sm.max()):.4f}"

    # Clean relief vs zero-noise relief_noisy exact identity
    p = torch.tensor([[1.16, -6.0, 0.56], [3.5, 0.0, 0.56]])
    R = so3_exp(torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.35]]))
    rel_clean = t_eval.relief(p, R)
    rel_zero = t_eval.relief_noisy(p, R)
    assert rel_clean.shape == (2, TERRAIN_DIM)
    assert torch.allclose(rel_clean, rel_zero, atol=1e-6)

    # Threshold detection at x_off=+1.04 m -> x=2.20 m (on top of 5 cm low_threshold @ x=2.2 m, y=-6.0 m)
    rel_grid = rel_clean[0].view(len(SCAN_X_OFFSETS), len(SCAN_Y_OFFSETS))
    h_ahead = float(rel_grid[SCAN_X_OFFSETS.index(1.04), SCAN_Y_OFFSETS.index(0.0)])
    assert 0.040 <= h_ahead <= 0.060, f"Expected ~5 cm threshold at +1.04 m, got {h_ahead:.4f} m"

    # Realistic noisy scan bounded & different from clean
    cfg_r = ScanNoiseCfg.realistic()
    rel_noisy = t_eval.relief_noisy(
        p,
        R,
        xy_drift=torch.tensor([[0.03, -0.02], [-0.02, 0.03]]),
        yaw_drift=torch.tensor([0.025, -0.02]),
        z_bias=torch.tensor([0.02, -0.015]),
        noise_std=cfg_r.noise_std,
        dropout_prob=cfg_r.dropout_prob,
        outlier_prob=cfg_r.outlier_prob,
        outlier_amp=cfg_r.outlier_amp,
        blur_alpha=cfg_r.blur_alpha,
    )
    assert torch.isfinite(rel_noisy).all()
    assert float(rel_noisy.abs().max()) <= SCAN_CLIP + 1e-6
    assert float((rel_noisy - rel_clean).abs().mean()) > 1e-3

    print(
        f"[PASS] terrain_b2w_and_scan_noise (trimesh={'on' if has_trimesh else 'skip'}, "
        f"mesh_err={max_mesh_err:.2e}, thr@+0.96m={h_ahead*100:.2f}cm)"
    )


def test_command_lib_b2w() -> None:
    from supermimic_b2w.command import CMD_DIM, CommandLib

    cmd = CommandLib.random("cpu", num_clips=8, clip_frames=400, seed=42)
    assert cmd.cmd.shape == (8 * 400, CMD_DIM)
    assert cmd.acc_ref.shape == (8 * 400, 3)
    assert float(cmd.cmd[:, 0].min()) >= -1.01 and float(cmd.cmd[:, 0].max()) <= 1.21
    assert float(cmd.cmd[:, 2].min()) >= -1.21 and float(cmd.cmd[:, 2].max()) <= 1.21
    assert float(cmd.cmd[:, 3].min()) >= 0.519 and float(cmd.cmd[:, 3].max()) <= 0.581
    assert cmd.pivot_bins.numel() > 0 and cmd.cruise_bins.numel() > 0

    ev_b2w = CommandLib.eval_suite_b2w(device="cpu", z_stand=0.55)
    ev_flat = CommandLib.eval_suite_flat(device="cpu", z_stand=0.55)
    ev_pg = CommandLib.eval_suite_playground(device="cpu", z_stand=0.55)
    assert len(ev_b2w.names) == 5 and len(ev_flat.names) == 5 and len(ev_pg.names) == 5

    # Arm-mount reference acceleration check on slalom_turn (clip 2 of flat suite)
    from supermimic_b2w.spec import CONTROL_DT, DEFAULT_BACK_OFFSET

    s = int(ev_flat.clip_start[2]) + 100
    vx, _, wz, _ = ev_flat.cmd[s]
    dwz = float(torch.clamp((ev_flat.cmd[s, 2] - ev_flat.cmd[s - 1, 2]) / CONTROL_DT, -4.0, 4.0))
    r_x = float(DEFAULT_BACK_OFFSET[0])
    assert abs(float(ev_flat.acc_ref[s, 0]) - float(-(wz**2) * r_x)) < 1e-3
    assert abs(float(ev_flat.acc_ref[s, 1]) - float(vx * wz + dwz * r_x)) < 1e-4

    g = ev_b2w.goal(torch.tensor([0, 10, 649]), K=10)
    assert g.shape == (3, 40)
    print("[PASS] command_lib_b2w")


def test_mdp_wm_policy_bptt_and_buffer() -> None:
    """Verify 10-dim xi, asymmetric WM/Policy(scan_dim=77) BPTT gradient flow, and dual-scan buffers."""
    from supermimic_b2w.buffer import RareWindowArchive, ReplayBuffer
    from supermimic_b2w.command import CMD_DIM, CommandLib
    from supermimic_b2w.mdp import MDP, XI_DIM, RewardCfg, normalize_xi
    from supermimic_b2w.networks import Critic, Policy, WorldModel
    from supermimic_b2w.spec import CANONICAL_JOINTS, Z_STAND_DEFAULT, build_spec, default_joint_pos_for_names
    from supermimic_b2w.terrain import TERRAIN_DIM, ScanNoiseCfg, build_terrain

    torch.manual_seed(11)
    assert XI_DIM == 10
    # normalize_xi handles 4, 8, and 10 dims cleanly and maps midpoints to 0
    assert normalize_xi(torch.tensor([[0.75, 0.0, 0.0, 0.0]])).abs().max().item() < 1e-6
    assert normalize_xi(torch.tensor([[0.75, 0.0, 0.0, 0.0, 2.0, 0.5, 1.0, 1.0]])).abs().max().item() < 1e-6
    assert normalize_xi(torch.tensor([[0.75, 0.075, 0.0, 0.0, 0.0, 2.0, 0.5, 1.0, 1.0, 1.25]])).abs().max().item() < 1e-6

    t_eval = build_terrain("eval_b2w", device="cpu", scale=1.0)
    assert t_eval is not None
    spec = build_spec(CANONICAL_JOINTS)
    default_q = default_joint_pos_for_names(CANONICAL_JOINTS, "cpu")
    cmd = CommandLib.eval_suite_b2w(device="cpu", z_stand=Z_STAND_DEFAULT)
    mdp = MDP(spec, cmd, default_q=default_q, cfg=RewardCfg(), terrain=t_eval)
    assert mdp.state_dim == 41 and mdp.wm_out_dim == 40 and mdp.obs_dim == 52 and mdp.xi_dim == 10
    assert mdp.critic_extra == 9 + XI_DIM

    K, Hh, HZ, B = 10, 8, 6, 8
    G = CMD_DIM * K
    wm = WorldModel(
        mdp.inv_dim, spec.na, mdp.xi_dim, mdp.wm_out_dim,
        hidden=(128, 128), terrain_dim=TERRAIN_DIM, use_prev_action=True,
    )
    pi = Policy(
        mdp.obs_dim, spec.na, G, hist=Hh,
        enc_hidden=(64,), scan_dim=TERRAIN_DIM, scan_z_dim=64, scan_hidden=(64, 32), dec_hidden=(128, 64),
    )
    critic = Critic(mdp.inv_dim + mdp.critic_extra + G + TERRAIN_DIM, hidden=(64, 64))
    with torch.no_grad():
        wm.net[-1].weight.normal_(0.0, 0.04)

    p = torch.stack((torch.linspace(1.0, 5.0, B), torch.full((B,), -12.0), torch.full((B,), Z_STAND_DEFAULT)), dim=-1)
    p[:, 2] += t_eval.height(p[:, :2])
    R = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)
    v = torch.randn(B, 3) * 0.2
    w = torch.randn(B, 3) * 0.05
    q = mdp.default_q_leg.unsqueeze(0).repeat(B, 1) + 0.03 * torch.randn(B, 12)
    qd = torch.randn(B, 16) * 0.4
    S0 = (p, R, v, w, q, qd)
    xi = torch.tensor([[0.75, 0.05, 0.0, 0.0, 0.0, 2.0, 0.25, 1.0, 1.0, 1.0]]).repeat(B, 1)
    xi_n = normalize_xi(xi)

    # Sensor bias preserves unit gravity vector; obs_dim == 52 with 2-dim gait phase
    assert mdp.obs_dim == 52
    o0 = mdp.obs(S0, torch.zeros(B, 16), gait_phase=torch.zeros(B, 2))
    assert o0.shape == (B, 52)
    o_b = mdp.add_obs_bias(
        o0.unsqueeze(1).repeat(1, Hh, 1),
        q_bias=torch.full((B, 12), 0.02),
        g_bias=torch.tensor([[0.02, -0.02, 0.0]]).repeat(B, 1),
        w_bias=torch.tensor([[0.03, 0.0, -0.02]]).repeat(B, 1),
    )
    assert torch.allclose(o_b[..., 31:34].norm(dim=-1), torch.ones(B, Hh), atol=1e-5)

    # Wheelbase lower-bound guard gradient flow when front+rear legs tuck under belly (wb < 0.54 m)
    q_tuck = mdp.default_q_leg.unsqueeze(0).clone().requires_grad_(True)
    # Tuck front legs backward (+thigh) and rear legs forward (-thigh) -> shrinks wheelbase below 0.54 m
    q_mod = q_tuck + torch.tensor([[0.0, 0.45, -0.25, 0.0, 0.45, -0.25, 0.0, -0.45, 0.25, 0.0, -0.45, 0.25]])
    wb_l, wb_r = mdp.wheelbase_lr(q_mod)
    assert float(wb_l[0]) < 0.54 and float(wb_r[0]) < 0.54
    S_tuck = (p[:1], R[:1], v[:1], w[:1], q_mod, qd[:1])
    r_tuck, _, t_tuck = mdp.reward(
        S_tuck, S_tuck, torch.zeros(1, dtype=torch.long), torch.zeros(1, 16), torch.zeros(1, 16),
        phi=torch.tensor([1.0]), terms=True,
    )
    assert float(t_tuck["wheelbase_pen"][0]) < -0.05
    r_tuck.sum().backward()
    assert q_tuck.grad is not None and float(q_tuck.grad.norm()) > 1e-3

    # Only the side approaching an obstacle may relax its ordinary wheelbase cost.
    from unittest.mock import patch

    def wheelbase_cost(q_leg, gates):
        state = (p[:1], R[:1], v[:1], w[:1], q_leg, qd[:1])
        gate = torch.tensor([gates], dtype=q_leg.dtype)
        with patch.object(mdp, "compute_high_obs_gate", return_value=(gate * 0.14, gate)):
            _, _, terms = mdp.reward(state, state, torch.zeros(1, dtype=torch.long),
                                     torch.zeros(1, 16), torch.zeros(1, 16), terms=True)
        return terms["wheelbase_pen"] / (mdp.dt * mdp.cfg.w_wheelbase)

    left = q_tuck.clone()
    left[:, mdp._fk_thigh[0]] += 0.32
    left_wb = mdp.wheelbase_lr(left)[0]
    assert 0.48 < left_wb.item() < 0.54
    ordinary = (mdp.cfg.wb_min - left_wb).square()
    for gate in ([0, 1, 0, 0], [0, 0, 0, 1]):
        torch.testing.assert_close(wheelbase_cost(left, gate), ordinary)
    for gate in ([1, 0, 0, 0], [0, 0, 1, 0]):
        torch.testing.assert_close(wheelbase_cost(left, gate), 0.15 * ordinary)
    assert wheelbase_cost(q_tuck, [1, 1, 1, 1]).item() == 0.0
    # Both deeper tiers must stay active even with all four gates fully open.
    deep = wheelbase_cost(q_mod, [1, 1, 1, 1])
    assert wb_l.item() < 0.42
    expected = 0.15 * (0.54 - wb_l).square() + 4 * (0.48 - wb_l).square() + 12 * (0.42 - wb_l).square()
    torch.testing.assert_close(deep, 2 * expected)
    grad = torch.autograd.grad(deep.sum(), q_tuck)[0]
    assert (grad[:, mdp._fk_thigh[:2]] > 0).all() and (grad[:, mdp._fk_thigh[2:]] < 0).all()

    # The same offset must be free on uneven terrain and when one side approaches an obstacle.
    aligned = MDP(spec, cmd, default_q=default_q, cfg=RewardCfg(w_wheel_align=-60.0), terrain=t_eval)
    def terrain_alignment(relief, obstacle):
        state = (p[:1], R[:1], v[:1], w[:1], left, qd[:1])
        scan = torch.zeros(1, TERRAIN_DIM)
        scan[:, 0] = relief
        gate = torch.tensor([[obstacle, 0.0, 0.0, 0.0]])
        with patch.object(aligned, "compute_high_obs_gate", return_value=(gate * 0.14, gate)):
            _, _, terms = aligned.reward(state, state, torch.tensor([100]), torch.zeros(1, 16),
                                         torch.zeros(1, 16), relief_true=scan, terms=True)
        return terms["wheel_align_pen"].item()

    assert terrain_alignment(0.0, 0.0) < 0
    assert terrain_alignment(0.06, 0.0) == terrain_alignment(0.0, 1.0) == 0.0

    # Feedforward high-threshold step-over gate: 0 on 5cm low_threshold (y=-6), >0.9 approaching 14cm high_threshold (y=0)
    p_low = torch.tensor([[1.60, -6.0, Z_STAND_DEFAULT]])
    p_hi = torch.tensor([[1.60, 0.0, Z_STAND_DEFAULT]])
    _, g_low = mdp.compute_high_obs_gate(p_low, R[:1], mdp.default_q_leg.unsqueeze(0), torch.tensor([0.5]))
    _, g_hi = mdp.compute_high_obs_gate(p_hi, R[:1], mdp.default_q_leg.unsqueeze(0), torch.tensor([0.5]))
    assert float(g_low.max()) == 0.0 and float(g_hi[:, :2].max()) > 0.9

    # 2nd-order action acceleration penalty (zig-zag >> linear ramp)
    f0 = torch.zeros(B, dtype=torch.long)
    _, _, t_zig = mdp.reward(S0, S0, f0, torch.full((B, 16), 0.2), torch.full((B, 16), -0.2), a_prev2=torch.full((B, 16), 0.2), terms=True)
    _, _, t_lin = mdp.reward(S0, S0, f0, torch.full((B, 16), 0.2), torch.full((B, 16), 0.1), a_prev2=torch.zeros(B, 16), terms=True)
    assert float(t_lin["act_acc_pen"].abs().max()) < 1e-6 and float(t_zig["act_acc_pen"].mean()) < -0.003

    # Asymmetric BPTT rollout: clean relief -> WM/Critic, noisy scan -> Policy
    f = torch.zeros(B, dtype=torch.long)
    o_hist = o0.unsqueeze(1).repeat(1, Hh, 1)
    g = cmd.goal(f, K)
    S = S0
    a_prev = torch.zeros(B, 16)
    a_prev2 = torch.zeros(B, 16)
    a_back_0 = torch.zeros(B, 3)
    scan_cfg = ScanNoiseCfg.realistic()

    S_prevs, S_nexts, As, Aps, Ap2s, Fs = [], [], [], [], [], []
    for _ in range(HZ):
        S_prevs.append(S)
        Aps.append(a_prev)
        Ap2s.append(a_prev2)
        rel_true = t_eval.relief(S[0], S[1])
        hg = t_eval.height(S[0][:, :2])
        scan_noisy = mdp.policy_scan_noise(S[0], S[1], scan_cfg=scan_cfg)
        a_cur = torch.clamp(pi(o_hist, g, scan=scan_noisy), -spec.action_clip, spec.action_clip)
        S = mdp.sanitize(wm.step(S, a_cur, xi_n, relief=rel_true, h_ground=hg, a_prev=a_prev))
        o1 = mdp.obs(S, a_cur)
        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), dim=1)
        f = f + 1
        g = cmd.goal(f, K)
        S_nexts.append(S)
        As.append(a_cur)
        Fs.append(f)
        a_prev2, a_prev = a_prev, a_cur

    S_prev_seq = tuple(torch.stack([St[i] for St in S_prevs], dim=0) for i in range(6))
    S_next_seq = tuple(torch.stack([St[i] for St in S_nexts], dim=0) for i in range(6))
    a_back_seq, _, _ = mdp.back_accel(S_prev_seq, S_next_seq)
    a_back_prev_seq = torch.cat((a_back_0.unsqueeze(0), a_back_seq[:-1]), dim=0)
    r, _ = mdp.reward(
        tuple(t.flatten(0, 1) for t in S_prev_seq),
        tuple(t.flatten(0, 1) for t in S_next_seq),
        torch.stack(Fs).flatten(0, 1),
        torch.stack(As).flatten(0, 1),
        torch.stack(Aps).flatten(0, 1),
        a_back_prev=a_back_prev_seq.flatten(0, 1),
        a_prev2=torch.stack(Ap2s).flatten(0, 1),
        terms=False,
    )
    d = mdp.soft_termination(tuple(t.flatten(0, 1) for t in S_next_seq))
    rel_end = t_eval.relief(S[0], S[1])
    v_end = critic(torch.cat((mdp.critic_features(S, f, xi_n, a_back_seq[-1]), g, rel_end), dim=-1))
    loss = -(r.view(HZ, B).sum(0) + v_end).mean() + 0.0 * d.mean()
    loss.backward()

    enc_grad = sum(p_.grad.abs().sum().item() for p_ in pi.enc.parameters() if p_.grad is not None)
    scan_grad = sum(p_.grad.abs().sum().item() for p_ in pi.scan_enc.parameters() if p_.grad is not None)
    dec_grad = sum(p_.grad.abs().sum().item() for p_ in pi.dec.parameters() if p_.grad is not None)
    assert math.isfinite(enc_grad) and enc_grad > 0.0, f"bad enc_grad={enc_grad}"
    assert math.isfinite(scan_grad) and scan_grad > 0.0, f"bad scan_grad={scan_grad}"
    assert math.isfinite(dec_grad) and dec_grad > 0.0, f"bad dec_grad={dec_grad}"

    # Verify WorldModel prev-action gradient propagation
    a0_req = torch.randn(1, 16, requires_grad=True)
    S_one = tuple(t[:1].detach() for t in S0)
    S1_p = wm.step(S_one, a0_req, xi_n[:1], relief=t_eval.relief(S_one[0], S_one[1]), h_ground=t_eval.height(S_one[0][:, :2]), a_prev=torch.zeros_like(a0_req))
    S2_p = wm.step(tuple(t.detach() for t in S1_p), torch.zeros_like(a0_req), xi_n[:1], relief=t_eval.relief(S1_p[0].detach(), S1_p[1].detach()), h_ground=t_eval.height(S1_p[0].detach()[:, :2]), a_prev=a0_req)
    S2_p[0].sum().backward()
    assert a0_req.grad is not None and float(a0_req.grad.abs().sum()) > 1e-6

    # ReplayBuffer + RareWindowArchive with both relief & scan_obs
    buf = ReplayBuffer(
        T=32, N=4, device="cpu", state_dim=mdp.state_dim, act_dim=spec.na, xi_dim=mdp.xi_dim,
        terrain_dim=TERRAIN_DIM, scan_dim=TERRAIN_DIM,
    )
    arch = RareWindowArchive(
        capacity=64, k=8, state_dim=mdp.state_dim, act_dim=spec.na, xi_dim=mdp.xi_dim,
        device="cpu", terrain_dim=TERRAIN_DIM,
    )
    for step_i in range(20):
        buf.add(
            {
                "s": torch.randn(4, mdp.state_dim),
                "s1": torch.randn(4, mdp.state_dim),
                "a": torch.randn(4, spec.na),
                "a_prev": torch.randn(4, spec.na),
                "a_prev2": torch.randn(4, spec.na),
                "a_back": torch.full((4, 3), (step_i + 1) * mdp.dt),
                "a_back_prev": torch.full((4, 3), step_i * mdp.dt),
                "xi": torch.ones(4, mdp.xi_dim),
                "r": torch.zeros(4),
                "f": torch.full((4,), step_i, dtype=torch.long),
                "ep_step": torch.full((4,), step_i, dtype=torch.int32),
                "done": torch.tensor([step_i == 10, False, False, False]),
                "term": torch.tensor([step_i == 10, False, False, False]),
                "relief": torch.randn(4, TERRAIN_DIM),
                "scan_obs": torch.randn(4, TERRAIN_DIM),
            }
        )
    w = buf.sample_windows(16, 8)
    assert w["relief"].shape == (16, 8, TERRAIN_DIM) and w["scan_obs"].shape == (16, 8, TERRAIN_DIM)
    arch.add(w)
    aw = arch.sample(8)
    assert aw["relief"].shape == (8, 8, TERRAIN_DIM)
    st_s, st_h = buf.sample_starts(8, Hh)
    # Linear acceleration ramp: the next measured transition has unit first-step jerk.
    first_acc = buf.data["a_back"][st_s["f"], 0]
    first_jerk = (first_acc - st_s["a_back_prev"]) / mdp.dt
    torch.testing.assert_close(first_jerk, torch.ones_like(first_jerk))
    assert st_s["relief"].shape == (8, TERRAIN_DIM) and st_h["scan_obs"].shape == (8, Hh, TERRAIN_DIM)
    print(f"[PASS] mdp_wm_policy_bptt_and_buffer (enc={enc_grad:.2e}, scan={scan_grad:.2e}, dec={dec_grad:.2e})")


def test_warmstart_blind_to_scan() -> None:
    """Verify load_warmstart preserves exact behavior when expanding blind flat ckpt -> 77-pt scan rough ckpt."""
    from supermimic_b2w.command import CMD_DIM, CommandLib
    from supermimic_b2w.mdp import MDP, RewardCfg, normalize_xi
    from supermimic_b2w.networks import Critic, Policy, WorldModel, load_warmstart
    from supermimic_b2w.rotations import so3_exp
    from supermimic_b2w.spec import CANONICAL_JOINTS, Z_STAND_DEFAULT, build_spec, default_joint_pos_for_names
    from supermimic_b2w.terrain import TERRAIN_DIM, build_terrain

    torch.manual_seed(7)
    t_eval = build_terrain("eval_b2w", device="cpu", scale=1.0)
    assert t_eval is not None
    spec = build_spec(CANONICAL_JOINTS)
    default_q = default_joint_pos_for_names(CANONICAL_JOINTS, "cpu")
    cmd = CommandLib.eval_suite_b2w(device="cpu", z_stand=Z_STAND_DEFAULT)
    mdp1 = MDP(spec, cmd, default_q=default_q, cfg=RewardCfg())
    mdp2 = MDP(spec, cmd, default_q=default_q, cfg=RewardCfg(), terrain=t_eval)
    K, Hh, B = 10, 8, 6
    G = CMD_DIM * K

    wm1 = WorldModel(mdp1.inv_dim, spec.na, mdp1.xi_dim, mdp1.wm_out_dim, hidden=(128, 128), terrain_dim=0, use_prev_action=True)
    pi1 = Policy(mdp1.obs_dim, spec.na, G, hist=Hh, enc_hidden=(64,), dec_hidden=(128, 64), scan_dim=0)
    cr1 = Critic(mdp1.inv_dim + mdp1.critic_extra + G, hidden=(64, 64))
    with torch.no_grad():
        wm1.net[-1].weight.normal_(0.0, 0.05)
        wm1.in_norm.mean.normal_(0.0, 0.2)
        wm1.in_norm.var.uniform_(0.5, 2.0)
        cr1.norm.mean.normal_(0.0, 0.2)
    ck1 = {"wm": wm1.state_dict(), "pi": pi1.state_dict(), "critic": cr1.state_dict()}

    wm2 = WorldModel(mdp2.inv_dim, spec.na, mdp2.xi_dim, mdp2.wm_out_dim, hidden=(128, 128), terrain_dim=TERRAIN_DIM, use_prev_action=True)
    pi2 = Policy(mdp2.obs_dim, spec.na, G, hist=Hh, enc_hidden=(64,), scan_dim=TERRAIN_DIM, scan_z_dim=64, scan_hidden=(64, 32), dec_hidden=(128, 64))
    cr2 = Critic(mdp2.inv_dim + mdp2.critic_extra + G + TERRAIN_DIM, hidden=(64, 64))
    info = load_warmstart(ck1, wm2, pi2, cr2)

    p = torch.stack((torch.linspace(1.5, 6.0, B), torch.full((B,), -12.0), torch.full((B,), Z_STAND_DEFAULT)), dim=-1)
    hg = t_eval.height(p[:, :2])
    p_world = torch.stack((p[:, 0], p[:, 1], hg + Z_STAND_DEFAULT), dim=-1)
    R = so3_exp(torch.randn(B, 3) * 0.08)
    v = torch.randn(B, 3) * 0.3
    w = torch.randn(B, 3) * 0.1
    q = mdp2.default_q_leg.unsqueeze(0).repeat(B, 1) + 0.03 * torch.randn(B, 12)
    qd = torch.randn(B, 16) * 0.4
    S1_flat = (p, R, v, w, q, qd)
    S2_world = (p_world, R, v, w, q, qd)
    a = torch.randn(B, 16) * 0.2
    a_prev = torch.randn(B, 16) * 0.2
    xi_n = normalize_xi(torch.ones(B, mdp2.xi_dim))
    rel = t_eval.relief(p_world, R)

    S1_out = wm1.step(S1_flat, a, xi_n, a_prev=a_prev)
    S2_out = wm2.step(S2_world, a, xi_n, relief=rel, h_ground=hg, a_prev=a_prev)
    assert torch.allclose(S1_out[0][:, 2], S2_out[0][:, 2] - hg, atol=1e-5)
    assert torch.allclose(S1_out[4], S2_out[4], atol=1e-5)

    o_hist = mdp2.obs(S2_world, torch.zeros(B, 16)).unsqueeze(1).repeat(1, Hh, 1)
    f = torch.zeros(B, dtype=torch.long)
    g = cmd.goal(f, K)
    assert torch.allclose(pi1(o_hist, g), pi2(o_hist, g, scan=rel), atol=1e-6)

    ab = torch.randn(B, 3) * 0.4
    c1 = cr1(torch.cat((mdp1.critic_features(S1_flat, f, xi_n, ab), g), dim=-1))
    c2 = cr2(torch.cat((mdp2.critic_features(S2_world, f, xi_n, ab, h_ground=hg, h_smooth=hg), g, rel), dim=-1))
    assert torch.allclose(c1, c2, atol=1e-5)
    print(f"[PASS] warmstart_blind_to_scan ({info})")


def test_onnx_export_smoke() -> None:
    """End-to-end smoke test of tools/export_onnx.py on a synthetic 77-pt LiDAR-scan B2-W checkpoint."""
    from supermimic_b2w.command import CMD_DIM
    from supermimic_b2w.networks import Policy
    from supermimic_b2w.spec import CANONICAL_JOINTS, Z_RESET_DEFAULT, Z_STAND_DEFAULT, build_spec, default_joint_pos_for_names
    from supermimic_b2w.terrain import SCAN_CLIP, SCAN_X_OFFSETS, SCAN_Y_OFFSETS, TERRAIN_DIM

    try:
        import onnx  # noqa: F401
        has_onnx = True
    except ImportError:
        has_onnx = False
    if not has_onnx:
        print("[SKIP] onnx_export_smoke (onnx package not installed)")
        return

    export_mod = importlib.import_module("tools.export_onnx")

    spec = build_spec(CANONICAL_JOINTS)
    default_q = default_joint_pos_for_names(CANONICAL_JOINTS, "cpu")
    K, Hh, obs_dim = 10, 8, 52
    pi = Policy(
        obs_dim, spec.na, CMD_DIM * K, hist=Hh,
        z_dim=32, enc_hidden=(64, 32), scan_dim=TERRAIN_DIM, scan_z_dim=64, scan_hidden=(64, 32), dec_hidden=(128, 64),
    )

    with tempfile.TemporaryDirectory(prefix="b2w_onnx_test_") as td:
        ckpt_path = os.path.join(td, "test_b2w_scan.pt")
        out_onnx = os.path.join(td, "test_b2w_scan.onnx")
        ck = {
            "pi": pi.state_dict(),
            "iteration": 123,
            "z_stand": Z_STAND_DEFAULT,
            "z_reset": Z_RESET_DEFAULT,
            "scan_dim": TERRAIN_DIM,
            "scan_x_offsets": list(SCAN_X_OFFSETS),
            "scan_y_offsets": list(SCAN_Y_OFFSETS),
            "scan_clip": float(SCAN_CLIP),
            "scan_z_dim": 64,
            "scan_hidden": [64, 32],
            "use_armature": True,
            "default_q": default_q,
            "spec": spec.to_meta(),
            "args": {"goal_frames": K, "hist": Hh, "policy_scan": 1, "z_reset": Z_RESET_DEFAULT},
        }
        torch.save(ck, ckpt_path)
        onnx_path, json_path = export_mod.export_checkpoint(ckpt_path, out_onnx=out_onnx, opset=17)
        assert os.path.isfile(onnx_path) and os.path.getsize(onnx_path) > 1024
        assert os.path.isfile(json_path)

        meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
        assert meta["obs_dim"] == 52 and "gait_phase(2)" in meta["obs_layout"]
        assert meta["scan_dim"] == 91
        assert meta["scan_x_offsets"] == list(SCAN_X_OFFSETS)
        assert meta["scan_y_offsets"] == list(SCAN_Y_OFFSETS)
        assert abs(meta["scan_clip"] - SCAN_CLIP) < 1e-6
        assert meta["z_stand"] == Z_STAND_DEFAULT
        assert len(meta["default_q"]) == 16
        assert len(meta["spec"]["leg_vel_limit"]) == 12
        assert meta["spec"]["back_offset"] == [0.1635, 0.0, 0.1198]
        assert "lidar" in meta["spec"]["sensor_extrinsics"]

        import onnx as _onnx

        model = _onnx.load(onnx_path)
        _onnx.checker.check_model(model)
        in_names = [i.name for i in model.graph.input]
        assert in_names == ["obs_hist", "goal", "scan"], f"Unexpected ONNX inputs: {in_names}"

    print(f"[PASS] onnx_export_smoke (inputs={in_names}, meta_keys={len(meta)})")


def main() -> None:
    mode = "FULL PyTorch CPU" if HAS_TORCH else "Pure-Stdlib + NumPy/SciPy (no PyTorch)"
    print(f"=== supermimic-b2w CPU Self-Test [{mode}] ===", flush=True)

    # Always-on pure-stdlib + NumPy/SciPy audits
    test_py_compile_all()
    test_urdf_mjcf_physics_audit()
    test_spec_terrain_command_numpy()
    test_cross_module_parity()
    test_git_no_large_meshes()
    test_pivot_control()
    test_motion_metrics()
    test_mujoco_optional_smoke()

    if HAS_TORCH:
        test_rotations()
        test_back_acceleration_physics()
        test_spec_and_wheel_fk()
        test_terrain_b2w_and_scan_noise()
        test_command_lib_b2w()
        test_mdp_wm_policy_bptt_and_buffer()
        test_warmstart_blind_to_scan()
        test_onnx_export_smoke()
        print("ALL B2-W FULL PYTORCH + PHYSICS + PARITY SELFTESTS PASSED.", flush=True)
    else:
        print(
            "[INFO] PyTorch not installed in this local environment; skipped GPU/torch numerical tests "
            "(run inside remote env_isaaclab for full PyTorch CPU suite).",
            flush=True,
        )
        print("ALL B2-W LOCAL PURE-NUMPY + XML + PARITY SELFTESTS PASSED.", flush=True)


if __name__ == "__main__":
    main()
