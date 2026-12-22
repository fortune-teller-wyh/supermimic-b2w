"""v8PRO 500 Hz codec & safety guards (zero-pickle real-time path + variable-gain handover packets)."""
import pickle
from types import SimpleNamespace
import numpy as np

# For each SDK slot (FR, FL, RR, RL legs 0..11, wheels 12..15), index in the 16-dim policy action vector.
SDK_FROM_POLICY = np.array([1, 5, 9, 0, 4, 8, 3, 7, 11, 2, 6, 10, 13, 12, 15, 14])
LEG = np.array([3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8])
WHEEL = np.array([13, 12, 15, 14])
PREFIX = b"motor_cmd "
FIELDS = ("motor_pos", "motor_vel", "motor_kp", "motor_kd", "motor_tau")

# v8PRO deployment nominal gains (wheel_kd aligned to real B2-W factory stand Kd=10.0)
DEFAULT_WHEEL_KD = 10.0
LEG_KP_SDK = np.array([180.0, 115.0, 115.0] * 4, dtype=float)
LEG_KD_SDK = np.array([4.5, 3.0, 3.0] * 4, dtype=float)
SIM = SimpleNamespace(
    motor_kp=LEG_KP_SDK.tolist() + [0.0] * 4,
    motor_kd=LEG_KD_SDK.tolist() + [DEFAULT_WHEEL_KD] * 4,
)
Q0 = np.repeat(np.array([0.0, 0.88, -1.66], np.float32), 4)
SCALE = np.repeat(np.array([0.12, 0.38, 0.38], np.float32), 4)

# Conservative physical soft bounds in SDK leg order (FR, FL, RR, RL x [hip, thigh, calf]).
LEG_Q_MIN = np.tile(np.array([-0.75, -0.45, -2.75]), 4)
LEG_Q_MAX = np.tile(np.array([+0.75, +2.15, -0.55]), 4)
MAX_LEG_KP = 1050.0
MAX_LEG_KD = 20.0
MIN_WHEEL_KD = 0.5
MAX_WHEEL_KD = 15.0
MAX_LEG_FF_NM = 60.0
MAX_WHEEL_VEL = 36.0


def vector(x, n: int) -> np.ndarray:
    v = np.asarray(x, dtype=float)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError("invalid vector")
    return v


def proprioception(q, dq, lost, allow_static_lost: bool = False) -> np.ndarray:
    lv = vector(lost, 16)
    if not allow_static_lost and np.any(lv != 0):
        raise ValueError("unresolved motor lost status")
    q = vector(q, 16)
    dq = vector(dq, 16)
    return np.concatenate((q[LEG], dq[LEG], dq[WHEEL]))


def action_to_fields(action, wheel_kd: float = DEFAULT_WHEEL_KD) -> np.ndarray:
    """Zero-pickle, real-time construction of validated 5x16 SDK motor target array from 16-dim policy action."""
    a = vector(action, 16)
    if np.max(np.abs(a)) > 3.000001:
        raise ValueError("action out of range")
    wkd = float(wheel_kd)
    if not (MIN_WHEEL_KD <= wkd <= MAX_WHEEL_KD):
        raise ValueError("wheel_kd out of range")
    out = np.zeros((5, 16), dtype=float)
    out[0, :12] = (Q0 + SCALE * a[:12])[SDK_FROM_POLICY[:12]]
    out[1, 12:] = 12.0 * a[SDK_FROM_POLICY[12:]]
    out[2, :12] = LEG_KP_SDK
    out[3, :12] = LEG_KD_SDK
    out[3, 12:] = wkd
    return checked_fields(out)


def checked_fields(
    fields,
    prev_fields=None,
    max_leg_step_rad: float = 0.60,
    max_wheel_step_rad_s: float = 12.0,
) -> np.ndarray:
    """Validate a 5 x 16 variable-gain handover target array before ZMQ publishing."""
    m = np.asarray(fields, dtype=float)
    if m.shape != (5, 16) or not np.isfinite(m).all():
        raise ValueError("invalid 5x16 fields")
    if np.any(m[0, 12:] != 0.0) or np.any(m[1, :12] != 0.0) or np.any(m[4, 12:] != 0.0):
        raise ValueError("unexpected wheel pos/tau or leg vel")
    if np.any(m[2, :12] <= 0.0) or np.any(m[2, :12] > MAX_LEG_KP):
        raise ValueError("leg kp out of range")
    if np.any(m[3, :12] <= 0.0) or np.any(m[3, :12] > MAX_LEG_KD):
        raise ValueError("leg kd out of range")
    if np.any(m[2, 12:] != 0.0) or np.any(m[3, 12:] < MIN_WHEEL_KD) or np.any(m[3, 12:] > MAX_WHEEL_KD):
        raise ValueError("wheel kp/kd out of range")
    if np.any(np.abs(m[4, :12]) > MAX_LEG_FF_NM):
        raise ValueError("leg feedforward torque out of range")
    if np.any(m[0, :12] < LEG_Q_MIN) or np.any(m[0, :12] > LEG_Q_MAX):
        raise ValueError("leg q target outside physical soft limits")
    if np.any(np.abs(m[1, 12:]) > MAX_WHEEL_VEL):
        raise ValueError("wheel velocity target out of range")
    if prev_fields is not None:
        p = np.asarray(prev_fields, dtype=float)
        if np.max(np.abs(m[0, :12] - p[0, :12])) > max_leg_step_rad:
            raise ValueError("per-cycle leg position target jump exceeded guard")
        if np.max(np.abs(m[1, 12:] - p[1, 12:])) > max_wheel_step_rad_s:
            raise ValueError("per-cycle wheel velocity target jump exceeded guard")
    return m


def encode_fields(
    fields,
    prev_fields=None,
    max_leg_step_rad: float = 0.60,
    max_wheel_step_rad_s: float = 12.0,
) -> bytes:
    """Pack a validated 5 x 16 handover matrix into motor.py's single-frame ZMQ wire format."""
    m = checked_fields(
        fields,
        prev_fields=prev_fields,
        max_leg_step_rad=max_leg_step_rad,
        max_wheel_step_rad_s=max_wheel_step_rad_s,
    )
    cmd = {
        "motor_pos": m[0].tolist(),
        "motor_vel": m[1].tolist(),
        "motor_kp": m[2].tolist(),
        "motor_kd": m[3].tolist(),
        "motor_tau": m[4].tolist(),
    }
    return PREFIX + pickle.dumps(cmd)


def offline_roundtrip(action, wheel_kd: float = DEFAULT_WHEEL_KD) -> np.ndarray:
    """Test helper verifying wire roundtrip against codec_ref.decode_motor_targets."""
    from codec_ref import decode_motor_targets

    m = action_to_fields(action, wheel_kd=wheel_kd)
    wire = encode_fields(m)
    return decode_motor_targets(pickle.loads(wire[len(PREFIX) :]))
