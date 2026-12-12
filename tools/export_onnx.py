# SPDX-License-Identifier: MIT
"""Export a trained SuperMimic B2-W Policy checkpoint (.pt) to standalone ONNX + deployment JSON metadata."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from supermimic_b2w.command import CMD_DIM  # noqa: E402
from supermimic_b2w.networks import Policy  # noqa: E402
from supermimic_b2w.spec import (  # noqa: E402
    DEFAULT_BACK_OFFSET,
    PIVOT_STEP_FREQ,
    PIVOT_STEP_HEIGHT,
    VEL_LIMIT_CALF,
    VEL_LIMIT_HIP,
    VEL_LIMIT_THIGH,
    Z_RESET_DEFAULT,
    Z_STAND_DEFAULT,
    default_sensor_extrinsics,
)
from supermimic_b2w.terrain import SCAN_CLIP, SCAN_X_OFFSETS, SCAN_Y_OFFSETS, TERRAIN_DIM  # noqa: E402


class _ExportWrapper(torch.nn.Module):
    def __init__(self, pi: Policy, action_clip: float):
        super().__init__()
        self.pi = pi
        self.action_clip = float(action_clip)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor, scan: torch.Tensor | None = None) -> torch.Tensor:
        return torch.clamp(self.pi(obs_hist, goal, scan=scan), -self.action_clip, self.action_clip)


def _infer_mlp_dims(state_dict: dict[str, torch.Tensor], prefix: str) -> tuple[list[int], int | None]:
    """Infer `(hidden_dims, out_dim)` from sequential Linear weights under `prefix.`."""
    linear_keys: list[tuple[int, str]] = []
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


def _ensure_deploy_spec_fields(spec: dict) -> dict:
    """Guarantee B2-W deployment fields (`leg_vel_limit`, `back_offset`, `sensor_extrinsics`) exist in `spec`."""
    out = dict(spec)
    if "back_offset" not in out:
        out["back_offset"] = list(DEFAULT_BACK_OFFSET)
    if "sensor_extrinsics" not in out:
        back_off = tuple(float(x) for x in out["back_offset"])
        out["sensor_extrinsics"] = default_sensor_extrinsics(back_off)
    if "leg_vel_limit" not in out and "joint_names" in out and "leg_idx" in out:
        names = out["joint_names"]
        leg_vels = []
        for j_i in out["leg_idx"]:
            jn = str(names[j_i])
            if "_calf_" in jn:
                leg_vels.append(float(VEL_LIMIT_CALF))
            elif "_hip_" in jn:
                leg_vels.append(float(VEL_LIMIT_HIP))
            else:
                leg_vels.append(float(VEL_LIMIT_THIGH))
        out["leg_vel_limit"] = leg_vels
    return out


def export_checkpoint(ckpt_path: str, out_onnx: str | None = None, opset: int = 17) -> tuple[str, str]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ck.get("args", {})
    spec = _ensure_deploy_spec_fields(ck.get("spec", {}))
    pi_sd = ck["pi"]

    K = int(meta.get("goal_frames", 10))
    Hh = int(meta.get("hist", 8))
    scan_dim = int(ck.get("scan_dim", TERRAIN_DIM if int(meta.get("policy_scan", 1)) else 0))
    obs_dim = int(pi_sd["obs_norm.mean"].shape[0])
    goal_dim = int(pi_sd["goal_norm.mean"].shape[0])

    enc_hidden_inf, z_dim_inf = _infer_mlp_dims(pi_sd, "enc.")
    dec_hidden_inf, act_dim_inf = _infer_mlp_dims(pi_sd, "dec.")
    scan_hidden_inf, scan_z_inf = _infer_mlp_dims(pi_sd, "scan_enc.")

    z_dim = int(z_dim_inf if z_dim_inf is not None else meta.get("z_dim", 32))
    enc_hidden = enc_hidden_inf if enc_hidden_inf else list(meta.get("enc_hidden", [512, 256]))
    dec_hidden = dec_hidden_inf if dec_hidden_inf else list(meta.get("dec_hidden", [1024, 512, 256]))
    if act_dim_inf is not None:
        act_dim = int(act_dim_inf)
    elif "leg_idx" in spec and "wheel_idx" in spec:
        act_dim = len(spec["leg_idx"]) + len(spec["wheel_idx"])
    else:
        act_dim = 16

    if scan_dim > 0:
        scan_z_dim = int(ck.get("scan_z_dim", scan_z_inf if scan_z_inf is not None else meta.get("scan_z_dim", 64)))
        scan_hidden = [int(h) for h in ck.get("scan_hidden", scan_hidden_inf if scan_hidden_inf else meta.get("scan_hidden", [256, 128]))]
    else:
        scan_z_dim = 0
        scan_hidden = []

    action_clip = float(spec.get("action_clip", 3.0))

    pi_kwargs = dict(
        hist=Hh,
        z_dim=z_dim,
        enc_hidden=enc_hidden,
        dec_hidden=dec_hidden,
        scan_dim=scan_dim,
    )
    if scan_dim > 0:
        pi_kwargs["scan_z_dim"] = scan_z_dim
        pi_kwargs["scan_hidden"] = scan_hidden

    pi = Policy(obs_dim, act_dim, goal_dim, **pi_kwargs)
    pi.load_state_dict(pi_sd)
    pi.eval()

    out_onnx = out_onnx or os.path.splitext(ckpt_path)[0] + ".onnx"
    out_json = os.path.splitext(out_onnx)[0] + ".json"
    os.makedirs(os.path.dirname(os.path.abspath(out_onnx)), exist_ok=True)

    torch.manual_seed(0)
    batch = 8
    obs_dummy = torch.randn(batch, Hh, obs_dim) * 0.25
    goal_dummy = torch.randn(batch, goal_dim) * 0.25
    wrapper = _ExportWrapper(pi, action_clip=action_clip)
    wrapper.eval()

    if scan_dim > 0:
        scan_dummy = torch.randn(batch, scan_dim) * 0.05
        inputs = (obs_dummy, goal_dummy, scan_dummy)
        input_names = ["obs_hist", "goal", "scan"]
        dynamic_axes = {
            "obs_hist": {0: "batch"},
            "goal": {0: "batch"},
            "scan": {0: "batch"},
            "action": {0: "batch"},
        }
    else:
        scan_dummy = None
        inputs = (obs_dummy, goal_dummy)
        input_names = ["obs_hist", "goal"]
        dynamic_axes = {"obs_hist": {0: "batch"}, "goal": {0: "batch"}, "action": {0: "batch"}}

    export_kwargs = dict(
        input_names=input_names,
        output_names=["action"],
        dynamic_axes=dynamic_axes,
        opset_version=int(opset),
    )
    try:
        torch.onnx.export(wrapper, inputs, out_onnx, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, inputs, out_onnx, **export_kwargs)

    scan_x_offsets = [float(x) for x in ck.get("scan_x_offsets", SCAN_X_OFFSETS)]
    scan_y_offsets = [float(y) for y in ck.get("scan_y_offsets", SCAN_Y_OFFSETS)]
    scan_clip = float(ck.get("scan_clip", SCAN_CLIP))

    obs_layout = ["q_leg_rel(12)", "qd_leg(12)", "qd_wheel(4)", "w_b(3)", "g_b(3)", "a_prev(16)"]
    if obs_dim == 52:
        obs_layout.append("gait_phase(2)")

    deploy_meta = {
        "robot": "unitree_b2w",
        "source_ckpt": os.path.abspath(ckpt_path),
        "iteration": int(ck.get("iteration", 0)),
        "obs_dim": obs_dim,
        "obs_layout": obs_layout,
        "pivot_step_freq": float(spec.get("pivot_step_freq", PIVOT_STEP_FREQ)),
        "pivot_step_height": float(spec.get("pivot_step_height", PIVOT_STEP_HEIGHT)),
        "goal_dim": goal_dim,
        "goal_frames": K,
        "cmd_dim": CMD_DIM,
        "cmd_layout": ["vx_cmd", "vy_cmd", "wz_cmd", "h_cmd"],
        "hist": Hh,
        "z_dim": z_dim,
        "enc_hidden": [int(h) for h in enc_hidden],
        "dec_hidden": [int(h) for h in dec_hidden],
        "scan_dim": scan_dim,
        "scan_x_offsets": scan_x_offsets,
        "scan_y_offsets": scan_y_offsets,
        "scan_clip": scan_clip,
        "scan_z_dim": scan_z_dim,
        "scan_hidden": scan_hidden,
        "act_dim": act_dim,
        "z_stand": float(ck.get("z_stand", Z_STAND_DEFAULT)),
        "z_reset": float(meta.get("z_reset", Z_RESET_DEFAULT)),
        "use_armature": bool(ck.get("use_armature", True)),
        "default_q": ck["default_q"].tolist() if "default_q" in ck and ck["default_q"] is not None else None,
        "spec": spec,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(deploy_meta, f, indent=2)

    print(
        f"[export] ONNX saved: {out_onnx} ({os.path.getsize(out_onnx) / 1024:.1f} KB) | "
        f"scan_dim={scan_dim} (scan_z={scan_z_dim}, scan_hidden={scan_hidden})",
        flush=True,
    )
    print(f"[export] Meta saved: {out_json}", flush=True)

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(out_onnx, providers=["CPUExecutionProvider"])
        feed = {"obs_hist": obs_dummy.numpy(), "goal": goal_dummy.numpy()}
        if scan_dim > 0 and scan_dummy is not None:
            feed["scan"] = scan_dummy.numpy()
        ort_out = sess.run(["action"], feed)[0]
        with torch.no_grad():
            pt_out = wrapper(*inputs).numpy()
        diff = float(abs(ort_out - pt_out).max())
        print(f"[export] ONNXRuntime parity max_diff = {diff:.2e}", flush=True)
        if not diff < 1e-4:
            raise ValueError(f"ONNX parity mismatch: {diff}")
    except ImportError:
        print("[export] onnxruntime not installed; skipped runtime parity check.", flush=True)

    return out_onnx, out_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SuperMimic B2-W policy to ONNX + deployment JSON")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (.pt)")
    parser.add_argument("--out", type=str, default=None, help="Output .onnx path (default: replace .pt with .onnx)")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    export_checkpoint(args.ckpt, out_onnx=args.out, opset=args.opset)


if __name__ == "__main__":
    main()
