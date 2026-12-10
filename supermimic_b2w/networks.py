# SPDX-License-Identifier: MIT
"""World model, LiDAR-scan goal-conditioned history policy, and critic networks for Unitree B2-W."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .rotations import so3_exp, so3_log, yaw_mat
from .terrain import TERRAIN_DIM


def mlp(inp: int, hidden: Sequence[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = int(inp)
    for h in hidden:
        layers.append(nn.Linear(d, int(h)))
        if layer_norm:
            layers.append(nn.LayerNorm(int(h)))
        layers.append(act())
        d = int(h)
    layers.append(nn.Linear(d, int(out)))
    return nn.Sequential(*layers)


def _scan_encoder_mlp(
    scan_dim: int,
    hidden: Sequence[int],
    out_dim: int,
    act=nn.ELU,
) -> nn.Sequential:
    """LayerNorm + ELU scan encoder compressing 77-pt height scan -> bounded latent `scan_z_dim`.

    Uses only standard Linear / LayerNorm / ELU ops for clean ONNX opset-17 export.
    """
    layers: list[nn.Module] = []
    d = int(scan_dim)
    for h in hidden:
        layers.append(nn.Linear(d, int(h)))
        layers.append(nn.LayerNorm(int(h)))
        layers.append(act())
        d = int(h)
    layers.append(nn.Linear(d, int(out_dim)))
    layers.append(nn.LayerNorm(int(out_dim)))
    layers.append(act())
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Streaming mean/variance normalizer (frozen after `max_count`)."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count = float(max_count)
        self.eps = float(eps)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        if x.shape[0] == 0 or self.count >= self.max_count:
            return
        n = x.shape[0]
        m = x.mean(0)
        v = x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        self.mean += delta * n / tot
        self.var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps**2)


AMP_DTYPE: torch.dtype | None = None


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None or not x.is_cuda:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


class WorldModel(nn.Module):
    """Deterministic dynamics model s_{t+1} = f(s_t, a_t [, a_{t-1}], xi [, relief]) predicting local deltas."""

    def __init__(
        self,
        inv_dim: int,
        act_dim: int,
        xi_dim: int,
        out_dim: int,
        hidden: Sequence[int] = (1024, 1024, 1024),
        terrain_dim: int = TERRAIN_DIM,
        use_prev_action: bool = True,
    ):
        super().__init__()
        self.inv_dim = int(inv_dim)
        self.act_dim = int(act_dim)
        self.xi_dim = int(xi_dim)
        self.terrain_dim = int(terrain_dim)
        self.use_prev_action = bool(use_prev_action)
        self.prev_act_dim = self.act_dim if self.use_prev_action else 0
        self.in_dim = self.inv_dim + self.act_dim + self.prev_act_dim + self.xi_dim + self.terrain_dim
        self.out_dim = int(out_dim)
        self.net = mlp(self.in_dim, hidden, self.out_dim, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)

    def inputs(
        self,
        S,
        a: torch.Tensor,
        xi_n: torch.Tensor,
        relief: torch.Tensor | None = None,
        h_ground: torch.Tensor | None = None,
        a_prev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from .mdp import invariant_features

        parts = [invariant_features(S, h_ground=h_ground), a]
        if self.use_prev_action:
            parts.append(a_prev if a_prev is not None else torch.zeros_like(a))
        parts.append(xi_n)
        if self.terrain_dim > 0:
            if relief is None:
                relief = torch.zeros(*a.shape[:-1], self.terrain_dim, device=a.device, dtype=a.dtype)
            parts.append(relief)
        return torch.cat(parts, dim=-1)

    @staticmethod
    def targets(S, S1) -> torch.Tensor:
        """Local state deltas from S to S1."""
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (p1 - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ R1),
                (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1),
                q1 - q,
                qd1 - qd,
            ),
            dim=-1,
        )

    def step(
        self,
        S,
        a: torch.Tensor,
        xi_n: torch.Tensor,
        relief: torch.Tensor | None = None,
        h_ground: torch.Tensor | None = None,
        a_prev: torch.Tensor | None = None,
    ):
        p, R, v, w, q, qd = S
        y = run_mlp(
            self.net,
            self.in_norm(self.inputs(S, a, xi_n, relief=relief, h_ground=h_ground, a_prev=a_prev)),
        )
        d = y * self.out_norm.std() + self.out_norm.mean
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, q.shape[-1], qd.shape[-1]), dim=-1)
        p1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1)
        R1 = R @ so3_exp(dth)
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        return (p1, R1, v1, w1, q + dq, qd + dqd)

    @staticmethod
    def state_error(S_hat, S) -> torch.Tensor:
        """Local state error matching `targets` layout."""
        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (ph - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ Rh),
                (Rt @ (vh - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (wh - w).unsqueeze(-1)).squeeze(-1),
                qh - q,
                qdh - qd,
            ),
            dim=-1,
        )


class Policy(nn.Module):
    """Deterministic goal-encoder + observation-history + dedicated LiDAR scan-encoder policy.

    When `scan_dim > 0`, normalizes the 77-pt height scan via `scan_norm` and compresses it
    through a LayerNorm+ELU `scan_enc` MLP into a bounded `scan_z_dim`-dim latent before
    concatenating with goal embedding `z` and flattened observation history `o`.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        goal_dim: int,
        hist: int = 8,
        z_dim: int = 32,
        enc_hidden: Sequence[int] = (512, 256),
        scan_dim: int = TERRAIN_DIM,
        scan_z_dim: int = 64,
        scan_hidden: Sequence[int] = (256, 128),
        dec_hidden: Sequence[int] = (1024, 512, 256),
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.goal_dim = int(goal_dim)
        self.hist = int(hist)
        self.z_dim = int(z_dim)
        self.scan_dim = int(scan_dim)
        self.scan_z_dim = int(scan_z_dim) if self.scan_dim > 0 else 0
        self.scan_hidden = tuple(int(h) for h in scan_hidden)

        self.enc = mlp(self.goal_dim, enc_hidden, self.z_dim)
        if self.scan_dim > 0:
            self.scan_norm: RunningNorm | None = RunningNorm(self.scan_dim)
            self.scan_enc: nn.Sequential | None = _scan_encoder_mlp(
                self.scan_dim, self.scan_hidden, self.scan_z_dim, act=nn.ELU
            )
        else:
            self.scan_norm = None
            self.scan_enc = None

        self.dec = mlp(self.z_dim + self.obs_dim * self.hist + self.scan_z_dim, dec_hidden, self.act_dim)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(self.obs_dim)
        self.goal_norm = RunningNorm(self.goal_dim)

    def forward(
        self,
        obs_hist: torch.Tensor,
        goal: torch.Tensor,
        scan: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))
        o = self.obs_norm(obs_hist).flatten(-2)
        if self.scan_dim > 0:
            if scan is None:
                scan = torch.zeros(*o.shape[:-1], self.scan_dim, device=o.device, dtype=o.dtype)
            assert self.scan_norm is not None and self.scan_enc is not None
            z_scan = run_mlp(self.scan_enc, self.scan_norm(scan))
            return run_mlp(self.dec, torch.cat((z, o, z_scan), dim=-1))
        return run_mlp(self.dec, torch.cat((z, o), dim=-1))


class Critic(nn.Module):
    """Value network over privileged world-model state + command error + arm-mount accel + sim context [+ relief]."""

    def __init__(self, in_dim: int, hidden: Sequence[int] = (512, 256, 128)):
        super().__init__()
        self.net = mlp(in_dim, hidden, 1)
        self.norm = RunningNorm(in_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.net, self.norm(x)).squeeze(-1)


def _expand_linear_state_dict(
    old_sd: dict[str, torch.Tensor],
    new_sd: dict[str, torch.Tensor],
    weight_key: str,
    norm_prefix: str | None = None,
) -> dict[str, torch.Tensor]:
    """Copy a checkpoint state dict into a module whose first Linear (+ optional RunningNorm) grew in width.

    New input columns are zero-initialized so warm-starting from a blind/flat checkpoint preserves
    exact initial behavior before gradually engaging newly added terrain/scan encoders.
    """
    out = {}
    for k, v_new in new_sd.items():
        if k not in old_sd:
            out[k] = v_new.clone()
            continue
        v_old = old_sd[k]
        if v_old.shape == v_new.shape:
            out[k] = v_old.clone()
        elif k == weight_key and v_old.ndim == 2 and v_old.shape[0] == v_new.shape[0] and v_new.shape[1] > v_old.shape[1]:
            w = torch.zeros_like(v_new)
            w[:, : v_old.shape[1]] = v_old
            out[k] = w
        elif (
            norm_prefix is not None
            and k in (f"{norm_prefix}.mean", f"{norm_prefix}.var")
            and v_old.ndim == 1
            and v_new.shape[0] > v_old.shape[0]
        ):
            buf = torch.ones_like(v_new) if k.endswith(".var") else torch.zeros_like(v_new)
            buf[: v_old.shape[0]] = v_old
            out[k] = buf
        else:
            raise ValueError(f"Incompatible shape for key '{k}': ckpt={tuple(v_old.shape)} vs model={tuple(v_new.shape)}")
    return out


def load_warmstart(ck: dict, wm: WorldModel, pi: Policy, critic: Critic) -> dict[str, str]:
    """Warm-start (wm, pi, critic) from an earlier checkpoint via zero-weight input expansion."""
    info = {}
    wm_sd = _expand_linear_state_dict(ck["wm"], wm.state_dict(), weight_key="net.0.weight", norm_prefix="in_norm")
    wm.load_state_dict(wm_sd)
    info["wm"] = f"{ck['wm']['net.0.weight'].shape[1]}->{wm.net[0].weight.shape[1]}"

    pi_sd = _expand_linear_state_dict(ck["pi"], pi.state_dict(), weight_key="dec.0.weight", norm_prefix=None)
    pi.load_state_dict(pi_sd)
    info["pi"] = f"{ck['pi']['dec.0.weight'].shape[1]}->{pi.dec[0].weight.shape[1]}"

    cr_sd = _expand_linear_state_dict(ck["critic"], critic.state_dict(), weight_key="net.0.weight", norm_prefix="norm")
    critic.load_state_dict(cr_sd)
    info["critic"] = f"{ck['critic']['net.0.weight'].shape[1]}->{critic.net[0].weight.shape[1]}"
    return info
