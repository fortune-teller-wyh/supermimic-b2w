"""500 Hz torque-affine handover & bidirectional smooth wheel ramp (no hardware or transport)."""
import numpy as np

DEFAULT_STEPS = 1500  # 3.0 s @ 500 Hz (2 ms)
DEFAULT_OFFSET_WINDOW = 100  # 0.2 s @ 500 Hz


def is_stationary(vx: float, vy: float, wz: float, eps: float = 1e-4) -> bool:
    """Explicit stationary check; preserves in-place rotation (vx=0, wz!=0)."""
    return bool(abs(float(vx)) < eps and abs(float(vy)) < eps and abs(float(wz)) < eps)


def checked(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.shape != (5, 16) or not np.isfinite(a).all():
        raise ValueError("need a complete finite motor target snapshot")
    if np.any(a[2:4, :12] <= 0) or np.any(a[2, 12:]) or np.any(a[3, 12:] <= 0) or np.any(a[4, 12:]):
        raise ValueError("expected leg PD and velocity-only wheels")
    return a


class Transfer:
    """Quintic torque-affine PD handover with optional smooth wheel fade-in and fade-out."""

    def __init__(
        self,
        standing,
        offset_nm,
        steps: int = DEFAULT_STEPS,
        wheel_ramp_steps: int = 0,
        wheel_ramp_down_steps: int = 0,
    ):
        self.standing = checked(standing).copy()
        if np.any(self.standing[1]):
            raise ValueError("handover must start from stationary targets")
        self.offset = np.asarray(offset_nm, dtype=float).copy()
        if self.offset.shape != (12,) or not np.isfinite(self.offset).all():
            raise ValueError("need 12 finite torque offsets in receiver order")
        for name, val, min_v in (
            ("steps", steps, 1),
            ("wheel_ramp_steps", wheel_ramp_steps, 0),
            ("wheel_ramp_down_steps", wheel_ramp_down_steps, 0),
        ):
            if not isinstance(val, (int, np.integer)) or isinstance(val, bool) or val < min_v:
                raise ValueError(f"{name} must be an integer >= {min_v}")
        self.steps = int(steps)
        self.wheel_ramp_steps = int(wheel_ramp_steps)
        self.wheel_ramp_down_steps = int(wheel_ramp_down_steps)
        self.wheel_gate = 0.0
        self.tick = 0

    def step(self, policy, neutral: bool) -> np.ndarray:
        """One low-level cycle (2.0 ms @ 500 Hz). First cycle preserves standing command exactly."""
        goal = checked(policy).copy()
        goal[0, :12] += self.offset / goal[2, :12]
        if not isinstance(neutral, (bool, np.bool_)):
            raise ValueError("need explicit command state")
        a = self.standing
        t = min(self.tick / float(self.steps), 1.0)
        self.tick += 1
        if t == 0.0:
            self.wheel_gate = 0.0
            return a.copy()
        if t == 1.0:
            out = goal.copy()
        else:
            w = t ** 3 * (10.0 + t * (6.0 * t - 15.0))
            out = (1.0 - w) * a + w * goal
            # Blend Kp*q and Kd*dq so PD torque is affine in w at any fixed state.
            out[:2, :12] = ((1.0 - w) * a[:2, :12] * a[2:4, :12] + w * goal[:2, :12] * goal[2:4, :12]) / out[2:4, :12]

        if t < 1.0:
            self.wheel_gate = 0.0
            out[1, 12:] = 0.0
        elif neutral:
            if self.wheel_ramp_down_steps > 0 and self.wheel_gate > 0.0:
                self.wheel_gate = max(0.0, self.wheel_gate - 1.0 / float(self.wheel_ramp_down_steps))
                out[1, 12:] *= self.wheel_gate
            else:
                self.wheel_gate = 0.0
                out[1, 12:] = 0.0
        else:
            if self.wheel_ramp_steps > 0:
                self.wheel_gate = min(1.0, self.wheel_gate + 1.0 / float(self.wheel_ramp_steps))
                out[1, 12:] *= self.wheel_gate
            else:
                self.wheel_gate = 1.0
        return out


def snapshot(receiver) -> np.ndarray:
    """Capture current mock receiver goals, never infer them from LowState."""
    return np.array([(m.q, m.dq, m.kp, m.kd, m.tau) for m in receiver.lowcmd.motor_cmd[:16]], dtype=float).T


# Unloaded simulated resting torques for the standing fixture, in FR FL RR RL order.
REFERENCE = np.array(
    [16.629, 1.808, 36.866, -17.115, 1.804, 37.938, -11.875, 1.770, 35.884, 11.187, 1.792, 36.916]
)


def estimate_offset(samples, window: int = DEFAULT_OFFSET_WINDOW) -> np.ndarray:
    if not isinstance(window, (int, np.integer)) or isinstance(window, bool) or window < 1:
        raise ValueError("window must be a positive integer")
    values = np.asarray(samples, dtype=float)
    if values.ndim != 2 or values.shape[1] != 12 or len(values) < int(window) or not np.isfinite(values).all():
        raise ValueError("need a stationary 12-channel torque history")
    return np.median(values[-int(window) :], axis=0) - REFERENCE
