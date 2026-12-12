"""Forward rolling on a flat surface. Create one controller per reset."""
import ctypes as ct
import json
import numpy as np
from .train import root,lib
from .calibrate import weights

lib.turn.argtypes=[ct.c_void_p]*6+[ct.c_double,ct.c_double,ct.c_void_p]
lib.turn.restype=None

class Turn:
    def __init__(self):
        self.weights=weights()+np.array(json.loads((root/'delta.json').read_text()))
        self.fit=np.array(json.loads((root/'fit.json').read_text()))
        assert self.fit.shape==(9,) and self.weights.shape==(3,66)
        self.state=np.zeros(6)
        self.first=True

    def control(self,env,s,cmd):
        speed,rate=float(cmd[0]),float(cmd[2])
        R=np.ascontiguousarray(s['R'],dtype=np.float64)
        if self.first:
            assert env.model.nq==23 and env.model.nv==22 and R.shape==(3,3)
            self.state[1]=np.arctan2(R[1,0],R[0,0])
            self.first=False
        tgt=np.empty(16)
        lib.turn(self.weights.ctypes.data,self.fit.ctypes.data,self.state.ctypes.data,env.data.qpos.ctypes.data,
                   env.data.qvel.ctypes.data,R.ctypes.data,speed,rate,tgt.ctypes.data)
        r=env.runner
        return np.clip(np.r_[(tgt[:12]-r.default_q_leg)/r.leg_action_scales,tgt[12:]/12],-3,3)
