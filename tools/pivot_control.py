# SPDX-License-Identifier: MIT
"""Shared left/right symmetry, flat-ground wheel alignment and pivot pose feedback."""

import math

import numpy as np


PIVOTS = ("pivot_360", "pivot_reverse", "pivot_90", "pivot_switch")


def pivot_checks(z_stand, dt):
    """Separate regression clips on the flat pivot lane, with a rest before reversal."""
    def turn(degrees, settle):
        ramp = round(0.6 / dt)
        hold = round(abs(math.radians(degrees)) / (0.75 * dt)) - ramp
        rise = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, ramp + 1))
        wz = np.r_[np.zeros(round(0.4 / dt)), rise, np.ones(hold), rise[-2::-1], np.zeros(round(settle / dt))]
        clip = np.zeros((len(wz), 4), dtype=np.float32)
        clip[:, 2] = wz * math.radians(degrees) / (dt * wz.sum())
        clip[:, 3] = z_stand
        return clip

    return [
        ("pivot_reverse", turn(-360, 3.6)),
        ("pivot_90", turn(90, 3.6)),
        ("pivot_switch", np.concatenate((turn(180, 2.4), turn(-180, 3.6)))),
    ]


class PolicyMirror:
    """Reflect a physical policy history and map its resulting action back."""

    def __init__(self, legs, wheels, scan_ny):
        self.mirrored = True
        names = list(legs) + list(wheels)
        swap = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}
        self.order = [names.index(swap[n[:2]] + n[2:]) for n in names]
        self.hips = [i for i, n in enumerate(legs) if "_hip_" in n]
        self.obs_order = (self.order[:12] + [12 + i for i in self.order] + list(range(28, 34))
                          + [34 + i for i in self.order] + [50, 51])
        # Angular velocity is axial, projected gravity is polar. The clock stays in policy coordinates.
        self.negate = [28, 30, 32] + [start + i for start in (0, 12, 34) for i in self.hips]
        self.scan_ny = scan_ny

    def inputs(self, hist, goal, scan):
        """Transform NumPy or PyTorch inputs, including all frames after a direction change."""
        if not self.mirrored:
            return hist, goal, scan
        h = hist[..., self.obs_order[:hist.shape[-1]]]
        h[..., self.negate] *= -1
        g = (goal.copy() if isinstance(goal, np.ndarray) else goal.clone()).reshape(-1, 4)
        g[..., 1:3] *= -1
        if scan is not None:
            order = np.arange(scan.shape[-1]).reshape(-1, self.scan_ny)[:, ::-1].ravel().tolist()
            scan = scan[..., order]
        return h, g.reshape(goal.shape), scan

    def action(self, action):
        if not self.mirrored:
            return action
        physical = action[..., self.order]
        physical[..., self.hips] *= -1
        return physical


class WheelAlignment(PolicyMirror):
    """Blend a reflected policy evaluation into the original on level, straight travel at 50 Hz."""

    def __init__(self, legs, wheels, scan_ny):
        super().__init__(legs, wheels, scan_ny)
        self.reset()

    def reset(self):
        self.blend = None

    def weight(self, scan, goal):
        grid = scan.reshape(-1, self.scan_ny)
        # Row/column medians detect narrow thresholds and split levels despite isolated scan noise.
        relief = max(np.ptp(np.median(grid, axis=1)), np.ptp(np.median(grid, axis=0)))
        flat = np.clip(min((0.047 - relief) / 0.010, (0.030 - np.std(grid)) / 0.011), 0.0, 1.0)
        yaw_rate = np.max(np.abs(goal.reshape(-1, 4)[:, 2]))
        target = float(flat) * max(0.0, 1.0 - float(yaw_rate) / 0.5)
        # Free the legs faster at high steps. Restore alignment slowly between successive obstacles.
        release = 0.15 if relief > 0.08 else 0.08
        if self.blend is None:
            self.blend = target
        self.blend += max(-release, min(0.015, target - self.blend))
        return 0.5 * self.blend


class PivotControl(PolicyMirror):
    """One controller per maneuver. Keep histories and previous actions in physical coordinates."""

    def __init__(self, legs, wheels, scan_ny, dt, freq):
        super().__init__(legs, wheels, scan_ny)
        self.dt = dt
        self.phase_step = math.tau * freq * dt
        self.last_yaw = None
        self.error = self.phi = self.previous_rate = 0.0
        self.mirrored = False

    def update(self, yaw, current_wz, goal, xy):
        """Use measured pose and original command, leaving evaluation targets unchanged."""
        if self.last_yaw is None:
            self.origin = tuple(xy)
        else:
            self.error += current_wz * self.dt - math.remainder(yaw - self.last_yaw, math.tau)
        self.last_yaw = yaw
        # Latch direction through stops. Never switch sides on a feedback correction.
        if current_wz:
            self.mirrored = current_wz > 0
        else:
            upcoming = goal[:, 2]
            nonzero = np.flatnonzero(upcoming)
            if nonzero.size:
                self.mirrored = upcoming[nonzero[0]] > 0
        corrected = goal.copy()
        # Project drift along the rolling direction. Stay inside the full pivot gate (|vx| <= 0.08).
        along = (xy[0] - self.origin[0]) * math.cos(yaw) + (xy[1] - self.origin[1]) * math.sin(yaw)
        corrected[:, 0] = -np.clip(along, -0.075, 0.075)
        delta = np.clip(1.5 * self.error, -0.25, 0.25)
        corrected[:, 2] = np.clip(goal[:, 2] + delta, -0.95, 0.95)
        gate = max(0.0, min(1.0, (abs(self.previous_rate) - 0.15) / 0.20))
        phase = (gate * math.sin(self.phi), gate * math.cos(self.phi))
        self.previous_rate = float(corrected[0, 2])
        self.phi = (self.phi + self.phase_step) % math.tau if abs(self.previous_rate) > 0.152 else 0.0
        return corrected, phase
