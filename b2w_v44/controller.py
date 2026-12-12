"""Flat-ground simulation controller. Use one instance per episode."""
import ctypes as ct
import json
import numpy as np
from .train import root,base,lib,setup
lib.stride.argtypes=[ct.c_void_p]*2+[ct.c_int]+[ct.c_void_p]*4+[ct.c_double]*2+[ct.c_void_p]
lib.stride.restype=None

class Turn:
    def __init__(self,mode='mixed'):
        if mode not in ('mixed','step','no_stride','equal'):raise ValueError(mode)
        key='mixed' if mode in ('no_stride','equal') else mode
        data=json.loads((root/(key+'.json')).read_text())
        self.x=np.ascontiguousarray(data['x'],dtype=np.float64)
        if self.x.shape!=(12,) or not np.isfinite(self.x).all() or data['mode']!=key:
            raise ValueError('Invalid stride checkpoint')
        if mode=='no_stride':self.x[1]=0.
        if mode=='equal':self.x[2]=0.
        self.pure=mode=='step'
        self.state=np.zeros(6)
        self.first=True
        self.pred=setup(.9)

    def control(self,env,s,cmd):
        if self.first:
            if env.model.nq!=23 or env.model.nv!=22:raise ValueError('Expected B2-W')
            self.state[1]=np.arctan2(s['R'][1,0],s['R'][0,0])
            self.first=False
        t=np.empty(16)
        lib.stride(base.ctypes.data,self.x.ctypes.data,self.pure,self.state.ctypes.data,
                   env.data._address,self.pred.model._address,self.pred.data._address,
                   float(cmd[0]),float(cmd[2]),t.ctypes.data)
        r=env.runner
        return np.clip(np.r_[(t[:12]-r.default_q_leg)/r.leg_action_scales,t[12:]/12],-3,3)

    def close(self):
        self.pred.close()
