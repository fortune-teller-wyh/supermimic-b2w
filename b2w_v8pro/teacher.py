"""500 Hz Real2Sim TurnV8Pro teacher wrapper (auto-compiles roll_v8pro.so if missing)."""
from __future__ import annotations

import ctypes as ct
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from tools import sim2sim_mujoco as sm
from b2w_v42.train import setup as v42_setup
from b2w_v44.train import base as v44_base, root as v44_root

DIR = Path(__file__).resolve().parent
LIB_PATH = DIR / "roll_v8pro.so"
_LIB = None


def ensure_compiled() -> Path:
    if not LIB_PATH.exists() or (DIR / "roll_v8pro.cc").stat().st_mtime > LIB_PATH.stat().st_mtime:
        import mujoco
        m = Path(mujoco.__file__).parent
        libs = glob.glob(f"{m}/libmujoco.so.*")
        cmd = [
            "g++", "-O3", "-std=c++17", "-fPIC", "-shared",
            f"-I{m}/include", str(DIR / "roll_v8pro.cc"),
            *libs, f"-Wl,-rpath,{m}", "-o", str(LIB_PATH),
        ]
        subprocess.run(cmd, check=True)
    return LIB_PATH


def _get_lib():
    global _LIB
    if _LIB is None:
        ensure_compiled()
        lib = ct.CDLL(str(LIB_PATH))
        lib.stride_v8pro.argtypes = (
            [ct.c_void_p] * 2
            + [ct.c_int]
            + [ct.c_void_p] * 4
            + [ct.c_double] * 7
            + [ct.c_void_p]
        )
        lib.stride_v8pro.restype = None
        _LIB = lib
    return _LIB


class TurnV8Pro:
    def __init__(
        self,
        wheel_kd: float = 10.0,
        tau_div: float = 4.0,
        ki_mult: float = 3.0,
        integ_lim: float = 0.60,
        stiction_nm: float = 3.6,
    ):
        data = json.loads((v44_root / "mixed.json").read_text())
        self.x = np.ascontiguousarray(data["x"], dtype=np.float64)
        self.wheel_kd = float(wheel_kd)
        self.tau_div = float(tau_div)
        self.ki_mult = float(ki_mult)
        self.integ_lim = float(integ_lim)
        self.stiction_nm = float(stiction_nm)
        self.state = np.zeros(6, dtype=np.float64)
        self.first = True

        old_dt, old_sub = sm.SIM_DT, sm.SUBSTEPS
        sm.SIM_DT, sm.SUBSTEPS = 0.002, 10
        try:
            self.pred = v42_setup(0.9)
            self.pred.model.opt.timestep = 0.002
        finally:
            sm.SIM_DT, sm.SUBSTEPS = old_dt, old_sub

    def control(self, env, s, cmd):
        if self.first:
            if env.model.nq != 23 or env.model.nv != 22:
                raise ValueError("Expected B2-W")
            self.state[1] = np.arctan2(s["R"][1, 0], s["R"][0, 0])
            self.first = False
        t = np.empty(16, dtype=np.float64)
        _get_lib().stride_v8pro(
            v44_base.ctypes.data,
            self.x.ctypes.data,
            0,
            self.state.ctypes.data,
            env.data._address,
            self.pred.model._address,
            self.pred.data._address,
            float(cmd[0]),
            float(cmd[2]),
            self.wheel_kd,
            self.tau_div,
            self.ki_mult,
            self.integ_lim,
            self.stiction_nm,
            t.ctypes.data,
        )
        r = env.runner
        return np.clip(np.r_[(t[:12] - r.default_q_leg) / r.leg_action_scales, t[12:] / 12.0], -3.0, 3.0)

    def close(self):
        self.pred.close()
