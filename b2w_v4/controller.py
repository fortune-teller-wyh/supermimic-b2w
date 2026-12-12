"""B2-W V4. Explicitly scheduled, stationary handover between drive and pivot."""
import json
import math
from pathlib import Path
import numpy as np

from tools.sim2sim_mujoco import OnnxPolicyRunner
from .gait import PARAMS, step

ROOT = Path(__file__).resolve().parent
AXES = np.array([[1, -1, 1, -1], [1, 1, -1, -1]])


class V4(OnnxPolicyRunner):
    def __init__(self):
        super().__init__(ROOT / 'ckpt_000400.onnx', wheel_align=True)
        weights = json.loads((ROOT / 'policy.json').read_text())
        self.weights = np.array([[weights[name] for name in PARAMS]])
        assert self.leg_triplets == [(i, i+4, i+8) for i in range(4)]
        self.reset()

    def reset(self):
        super().reset()
        self.turning = None
        self.previous = np.zeros(16)
        self.blend_left = 0

    def control(self, obs, scan, previous_cmd, goals, turning):
        """Call at 50 Hz. Schedule handovers during zero-command holds only."""
        R, xy = obs['R'], obs['p'][:2]
        heading = math.atan2(R[1, 0], R[0, 0])
        if self.turning != turning:
            if self.turning is not None:
                if np.any(goals[0, :3]):
                    raise ValueError('Switch drive and pivot only during a stop')
                self.blend_left = 12
                self.start_action = self.previous.copy()
            self.turning = turning
            if turning:
                self.origin = xy.copy()
                self.last_heading = heading
                self.angle = 0.
                self.state = (np.zeros(1),) * 3
            else:
                super().reset()
                self.bend_target = None
                self.a_prev = self.previous.astype(np.float32)
        gravity = obs['g_b'] / max(float(np.linalg.norm(obs['g_b'])), 1e-6)
        gyro = obs['w_b'].astype(np.float32)
        if turning:
            self.angle += math.remainder(heading - self.last_heading, math.tau)
            self.last_heading = heading
            c, s = math.cos(heading), math.sin(heading)
            local = (xy - self.origin) @ np.array([[c, -s], [s, c]])
            actions, self.state = step(
                np, self.weights, AXES, self.state, goals[0, 2:3],
                np.array([self.angle]), np.array([-gravity @ gyro]), local[None],
                -gravity[None, :2], obs['q_leg'][None], (obs['v'] @ R)[None], gyro[None])
            action = actions[0]
        else:
            # Keep the integrated yaw reference through consecutive rolling bends.
            if self.bend_target is None and goals[0,0] and goals[0,2]:
                self.bend_target = heading
            if self.bend_target is not None:
                error = math.remainder(self.bend_target - heading, math.tau)
                self.bend_target += .02 * goals[0,2]
                goals = goals.copy()
                goals[:,2] += np.clip(4.0 * error, -.22, .22)
                if not np.any(goals[:, :3]):
                    self.bend_target = None
            action = self.infer(obs['q_leg'], obs['qd_leg'], obs['qd_whl'], gyro, gravity,
                                goals, scan, (previous_cmd, goals[0]))[0]
        if self.blend_left:
            weight = .5 + .5 * math.cos(math.pi * (13 - self.blend_left) / 12)
            action = weight * self.start_action + (1 - weight) * action
            self.blend_left -= 1
            self.a_prev = action.astype(np.float32)
        self.previous = action
        return action
