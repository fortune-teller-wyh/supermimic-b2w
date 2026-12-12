"""Experimental controller for level-ground rolling turns only. Use a fresh runner per trial."""
import math
import numpy as np
from tools.pivot_control import WheelAlignment

SIDE=np.array([1,-1,1,-1])
END=np.array([1,1,-1,-1])

class TurnMirror(WheelAlignment):
    def weight(self,scan,goal):
        # Use the same preferred turning direction on both sides of a flat course.
        w=self.request
        return .5+np.clip(w/.12,-1,1)*(.33+.16*np.clip((abs(w)-.16)/.24,0,1))

class Rolling:
    def __init__(self,kind):
        self.smooth=kind!='raw'
        self.iv=self.iy=self.beta=0.
        self.gain=.8
        self.prev=self.heading=None

    def control(self,s,goal,old,runner,scan):
        v,_,w,_=goal[0]
        yaw=math.atan2(s['R'][1,0],s['R'][0,0])
        if self.prev is None:
            runner.alignment=TurnMirror(runner.leg_names,runner.wheel_names,runner.scan_ny)
        runner.alignment.request=w
        e=v-s['v']@s['R'][:,0]
        self.iv=np.clip(self.iv+.02*e,-.12,.12)
        goal=goal.copy()
        goal[:,0]+=np.clip(.5*e+1.2*self.iv,-.15,.15)
        if self.heading is None and w:self.heading=yaw
        if self.heading is not None:
            vb=s['v']@s['R']
            self.beta+=.032*(math.atan2(vb[1],max(.3,vb[0]))-self.beta)
            diff=math.remainder(self.heading-yaw-self.gain*self.beta,math.tau)
            goal[:,2]+=np.clip(8*diff,-.125,.125)+np.clip(4*diff,-.22,.22)
            self.heading+=.02*w
        a=runner.infer(s['q_leg'],s['qd_leg'],s['qd_whl'],s['w_b'].astype(np.float32),
                       s['g_b']/np.linalg.norm(s['g_b']),goal,scan,(old,goal[0]))[0]
        # Differential wheel trim and roll compensation without a stepping clock.
        err=w-s['w_w'][2]
        self.iy=np.clip(self.iy+.02*err,-.15,.15)
        gain=.52*min(1.,.25/max(abs(w),.01))
        a[12:]-=SIDE*gain*(.3*w+1.5*err+2*self.iy)
        roll=-s['g_b'][1]
        a[:4]+=roll/.12
        a[8:12]-=SIDE*(roll+.055*s['w_b'][0])/.38
        a[4:8]-=END*.022*np.clip((abs(w)-.35)/.45,0,1)/.38
        height=s['p'][2]+(s['R']@runner.back_offset)[2]
        a[8:12]-=np.clip(1.5*(height-.638)+.07*s['v'][2],-.05,.05)/.38*np.clip(abs(w)/.12,0,1)
        if self.smooth and self.prev is not None:
            # Less lag under high lateral load, stronger smoothing on gentle turns.
            alpha=.57+.13*np.clip((abs(w)-.18)/.22,0,1)
            a=alpha*a+(1-alpha)*self.prev
        self.prev=np.clip(a,-3.,3.)
        runner.a_prev=self.prev.copy()
        return self.prev
