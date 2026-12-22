"""SuperMimic B2-W v8PRO Unified Stateful Policy Graph (PyTorch -> single ONNX opset 17).

Preserves 100% identical ONNX I/O contract with V5 RC6:
  Inputs : history [B,20,57], context [B,95], memory [B,25], delay_ms [B,1]
  Outputs: action  [B,16],    next_memory [B,25]

Key v8PRO upgrades inside the graph:
  1. Bidirectional low-speed active mount PredictV8 & HeightV8 heads (active from |vx|>=0.08 m/s in fwd & rev).
  2. Low-speed & reverse stateful yaw drift compensator (active from |vx|>=0.06 or |wz|>=0.08, vs >0.28 in RC6).
  3. Slip-guarded stateful longitudinal stiction compensator in memory[:,4:5] (auto-resets on stop, zero ideal overshoot).
  4. Widened quiet-stand yaw gyro zero-bias estimator (+/-0.010 rad/s) for thermal IMU drift.
  5. 500 Hz Real2Sim kd=10 calibrated Forecast transition predictor for delay_ms in (10, 20] ms.
"""
from __future__ import annotations

import json
from pathlib import Path
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent


class Student(nn.Module):
    """Causal TCN + 91-pt LiDAR elevation-scan MLP backbone (architecture-compatible with v5/d3.pt)."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "center",
            torch.tensor([0.0] * 4 + [0.88] * 4 + [-1.66] * 4 + [0.0] * 21 + [-1.0, 0.0, 0.0, 9.81] + [0.0] * 19 + [0.55]),
        )
        self.register_buffer(
            "scale",
            torch.tensor(
                [0.1] * 4 + [0.16] * 4 + [0.25] * 4 + [2.0] * 12 + [8.0] * 4
                + [0.6, 0.6, 0.7, 0.12, 0.12, 0.1, 4.0, 4.0, 6.0]
                + [1.0] * 16 + [0.8, 0.5, 0.7, 0.1]
            ),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(57, 96, 4, 2, 1), nn.SiLU(),
            nn.Conv1d(96, 96, 4, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(480, 128), nn.SiLU(),
        )
        self.scan = nn.Sequential(nn.Linear(91, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU())
        self.policy = nn.Sequential(
            nn.Linear(128 + 57 + 4 + 32, 512), nn.SiLU(),
            nn.Linear(512, 256), nn.SiLU(),
            nn.Linear(256, 128), nn.SiLU(),
            nn.Linear(128, 16),
        )

    def forward(self, history: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = ((history - self.center) / self.scale).clamp(-8.0, 8.0)
        h = self.temporal(x.transpose(1, 2))
        scan = self.scan((context[:, 4:] * 10.0).clamp(-5.0, 5.0))
        return self.policy(torch.cat([h, x[:, -1], context[:, :4], scan], dim=1)).clamp(-3.0, 3.0)


class PredictV8(Student):
    """Short-horizon back-mount vertical acceleration disturbance compensator (fwd & rev low-speed active)."""

    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        self.head = nn.Sequential(
            nn.Linear(8 * 57 + 6, 192), nn.SiLU(),
            nn.Linear(192, 96), nn.SiLU(),
            nn.Linear(96, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.register_buffer("gain", torch.tensor(1.0))

    def pred(self, history: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = ((history[:, -8:] - self.center) / self.scale).clamp(-6.0, 6.0)
        s, c = context[:, 0], context[:, 1]
        phase = torch.stack([s, c, 2 * s * c, c * c - s * s, 3 * s - 4 * s ** 3, 4 * c ** 3 - 3 * c], 1)
        return self.head(torch.cat([x.flatten(1), phase], 1))

    def forward(self, history: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        a = super().forward(history, context)
        u = (-self.pred(history, context) / 90.0).clamp(-0.022, 0.022) * self.gain
        gate = ((history[:, -1, 53:54].abs() - 0.08) / 0.18).clamp(0.0, 1.0)
        u = u * (1.0 - context[:, 2:4].sum(1, keepdim=True)) * gate
        return torch.cat([a[:, :8], (a[:, 8:12] + u).clamp(-3.0, 3.0), a[:, 12:]], 1)


class HeightV8(PredictV8):
    """Proprioceptive back-mount height estimator & regulator (fwd & rev low-speed active)."""

    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        self.height = nn.Sequential(nn.Linear(15, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        self.register_buffer("k", torch.tensor(0.004))

    def estimate(self, h: torch.Tensor) -> torch.Tensor:
        x = (h - self.center) / self.scale
        return self.height(torch.cat([x[:, :, :12], x[:, :, 31:34]], 2)).squeeze(2)

    def forward(self, history: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        a = super().forward(history, context)
        err = self.estimate(history)[:, -10:].mean(1, keepdim=True)
        u = (-self.k * err).clamp(-0.018, 0.018)
        gate = ((history[:, -1, 53:54].abs() - 0.10) / 0.25).clamp(0.0, 1.0)
        u = u * (1.0 - context[:, 2:4].sum(1, keepdim=True)) * gate
        return torch.cat([a[:, :8], (a[:, 8:12] + u).clamp(-3.0, 3.0), a[:, 12:]], 1)


class StationaryV8(HeightV8):
    """Deterministic zero-command static balance head initialized from calibrated V4.3/V4.4 equilibrium."""

    def __init__(self):
        super().__init__()
        k = json.loads((REPO_ROOT / "b2w_v43/turn43.json").read_text())["bank"][0]
        p = json.loads((REPO_ROOT / "b2w_v44/mixed.json").read_text())["x"]
        self.stand = nn.Linear(34, 16)
        with torch.no_grad():
            W = self.stand.weight.zero_()
            b = self.stand.bias.zero_()
            for i in range(4):
                side = 1 if i % 2 == 0 else -1
                end = 1 if i < 2 else -1
                b[i] = side * k[1] / 0.12
                W[i, i] = -k[28] / 0.12
                W[i, 32] = -k[29] / 0.12
                b[i + 4] = (k[2] + end * k[4] + 0.05 * k[27]) / 0.38
                W[i + 4, i + 4] = -k[27] / 0.38
                W[i + 4, i + 8] = -0.5 * k[27] / 0.38
                b[i + 8] = (k[3] + end * k[5]) / 0.38
                W[i + 8, 32] = k[26] * side / 0.38
                W[i + 8, 31] = k[25] * end / 0.38
                W[i + 8, 28] = -k[32] * p[10] * side / 0.38
                W[i + 8, 29] = k[33] * end / 0.38
                W[i + 12, i + 24] = -0.075


class PolicyV8(StationaryV8):
    """Stateful rolling yaw + longitudinal stiction compensator & stationary dwell blend (24-dim inner state)."""

    def forward(self, history: torch.Tensor, context: torch.Tensor, memory: torch.Tensor):
        x = history[:, -1]
        active = 1.0 - context[:, 2:4].sum(1, keepdim=True)

        # 1. Closed-loop yaw compensator (Fix M1b: active across low-speed teleop |vx|>=0.06 & skid turns |wz|>=0.08)
        wz = -(x[:, 28:31] * x[:, 31:34]).sum(1, keepdim=True)
        rate = x[:, 55:56]
        error = (memory[:, :1] + 0.02 * (memory[:, 1:2] - wz)).clamp(-0.20, 0.20)
        mean = 0.8 * memory[:, 2:3] + 0.2 * rate
        z = error + 0.080 * mean
        delta = 0.75 * memory[:, 3:4] + 0.25 * z.sign() * (z.abs() - 0.022).clamp(min=0.0)
        yaw_gate = torch.maximum(
            ((x[:, 53:54].abs() - 0.06) / 0.18).clamp(0.0, 1.0),
            ((rate.abs() - 0.08) / 0.18).clamp(0.0, 1.0),
        )
        change = (5.0 * delta).clamp(-0.18, 0.18) * yaw_gate

        # 2. Slip-guarded longitudinal stiction compensator in memory[:, 4:5] (Fix M2)
        vx_cmd = x[:, 53:54]
        qd_w = x[:, 24:28]
        v_whl = 0.1129 * qd_w.mean(1, keepdim=True)
        w_spread = 0.1129 * (qd_w.amax(1, keepdim=True) - qd_w.amin(1, keepdim=True))
        slip_ok = (w_spread < (0.22 + 0.65 * rate.abs())).float()
        low_med_spd = ((0.52 - vx_cmd.abs()) / 0.12).clamp(0.0, 1.0)
        v_gate = ((vx_cmd.abs() - 0.05) / 0.10).clamp(0.0, 1.0) * low_med_spd * ((0.55 - rate.abs()) / 0.20).clamp(0.0, 1.0) * slip_ok * active
        v_err = (vx_cmd - v_whl).clamp(-0.15, 0.15)
        moving_cmd = (vx_cmd.abs() > 0.03).float() * active
        v_int = (0.988 * memory[:, 4:5] + 0.022 * v_err * v_gate) * moving_cmd
        v_int = v_int.clamp(-0.055, 0.055)
        vx_boost = (0.85 * v_int).clamp(-0.045, 0.045) * v_gate

        # 3. 18-slot yaw command FIFO in memory[:, 5:23] -> 20-step history window adjustment
        buf18 = torch.cat((memory[:, 6:23], change), 1) * active
        buf20 = torch.cat((memory[:, 5:6] * active, memory[:, 5:6] * active, buf18), 1)

        h = torch.cat(
            (
                history[:, :, :53],
                history[:, :, 53:54] + vx_boost.unsqueeze(2),
                history[:, :, 54:55],
                history[:, :, 55:56] + buf20.unsqueeze(2),
                history[:, :, 56:],
            ),
            2,
        )

        # 4. Stationary dwell timer -> smooth static posture lock
        idle = (x[:, 53:56].abs().sum(1, keepdim=True) < 0.025).float()
        timer = (memory[:, 23:24] + 0.02 * idle - 0.10 * (1.0 - idle)).clamp(0.0, 0.9) * active
        state = torch.cat((error, rate, mean, delta, v_int, buf18, timer), 1) * active

        a = HeightV8.forward(self, h, context)
        b = (timer - 0.5).clamp(0.0, 0.4) * 2.5
        weight = b * b * (3.0 - 2.0 * b)
        return a + weight * (self.stand(x[:, :34]).clamp(-3.0, 3.0) - a), state


class ForecastV8(nn.Module):
    """500 Hz Real2Sim kd=10 one-tick proprioceptive state transition predictor."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(53, 192), nn.SiLU(), nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 37))
        p = Student()
        self.register_buffer("mu", p.center[:37])
        self.register_buffer("sigma", p.scale[:37])

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        z = ((s - self.mu) / self.sigma).clamp(-7.0, 7.0)
        return (z + self.layers(torch.cat((z, a), -1))) * self.sigma + self.mu


class CalibratedV8Pro(nn.Module):
    """Single-graph exported v8PRO policy with quiet-stand yaw gyro calibration & explicit delay_ms."""

    def __init__(self, policy_ckpt: Path | None = None, forecast_ckpt: Path | None = None):
        super().__init__()
        self.policy = PolicyV8()
        if policy_ckpt is not None:
            missing, extra = self.policy.load_state_dict(
                torch.load(policy_ckpt, map_location="cpu", weights_only=True)["model"],
                strict=False,
            )
            assert set(missing) == {"stand.weight", "stand.bias"} and not extra, (missing, extra)
        self.forecast = ForecastV8()
        if forecast_ckpt is not None:
            self.forecast.load_state_dict(torch.load(forecast_ckpt, map_location="cpu", weights_only=True))

    def forward(
        self,
        history: torch.Tensor,
        context: torch.Tensor,
        memory: torch.Tensor,
        delay_ms: torch.Tensor,
    ):
        last = history[:, -1]
        bias = memory[:, 24:25]
        quiet = (memory[:, 23:24] > 0.89) & (last[:, 53:56].abs().sum(1, keepdim=True) < 0.005)
        quiet = quiet & (last[:, 24:28].abs().amax(1, keepdim=True) < 0.24) & (last[:, 30:31].abs() < 0.020)
        bias = torch.where(quiet, bias + 0.075 * (last[:, 30:31] - bias), bias).clamp(-0.010, 0.010)
        bias = bias * (1.0 - context[:, 2:4].sum(1, keepdim=True))
        history = torch.cat((history[:, :, :30], history[:, :, 30:31] - bias.unsqueeze(2), history[:, :, 31:]), 2)
        state = history[:, :, :37]
        pred = self.forecast(state, history[:, :, 37:53])
        alpha = 0.8 * ((delay_ms - 10.0) / 10.0).clamp(0.0, 1.0) * (1.0 - context[:, 2:4].sum(1, keepdim=True))
        x = torch.cat([state + alpha.unsqueeze(2) * (pred - state), history[:, :, 37:]], 2)
        y, m = self.policy(x, context, memory[:, :24])
        return y, torch.cat((m, bias), 1)
