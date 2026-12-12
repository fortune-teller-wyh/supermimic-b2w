"""B2-W flat-ground moving turns, with one continuous phase per episode."""
from pathlib import Path
import json
import numpy as np
from b2w_v42.controller import Turn as Turn42
from b2w_v42.train import setup

class Turn(Turn42):
    def __init__(self, model=Path(__file__).with_name('turn43.json'), suspension=None):
        data=json.loads(Path(model).read_text())
        self.weights=np.ascontiguousarray(data['bank'],dtype=np.float64)
        self.fit=np.ascontiguousarray(data['fit'],dtype=np.float64)
        if self.weights.shape!=(3,66) or self.fit.shape!=(9,) or not (
                np.isfinite(self.weights).all() and np.isfinite(self.fit).all()):
            raise ValueError('Invalid B2-W turn checkpoint')
        self.state=np.zeros(6)
        self.first=True
        self.suspension=np.asarray(data["suspension"] if suspension is None else suspension,dtype=float)
        if self.suspension.shape!=(4,) or not np.isfinite(self.suspension).all():
            raise ValueError('Invalid suspension coefficients')
        self.predictor=setup(.9)

    def control(self, env, s, cmd):
        action=super().control(env,s,cmd)
        # Predict on a separate, nominal plane. No test friction or delay is supplied.
        p=self.predictor
        p.data.qpos[:]=env.data.qpos
        p.data.qvel[:]=env.data.qvel
        p.data.qacc_warmstart[:]=0.
        p.step_control(action,action)
        def vertical(state):
            R=state['R']
            wx,wy,wz=state['w_b']
            return (state['v'][2]+.1198*(R[2,0]*wy-R[2,1]*wx)
                    +.1635*(R[2,1]*wz-R[2,2]*wy))
        future=p.read_state()
        gain,memory,roll,pitch=self.suspension
        common=gain*(memory*vertical(s)-vertical(future))
        wx,wy,_=future['w_b']
        # Small differential knee commands for predicted roll and pitch rates.
        u=common-roll*wx*np.array([1,-1,1,-1])+pitch*wy*np.array([1,1,-1,-1])
        blend=np.clip((float(cmd[0])-.20)/.30,0.,1.)
        action[8:12]+=blend*np.clip(u,-.032,.032)/env.runner.leg_action_scales[8:12]
        return np.clip(action,-3,3)

    def close(self):
        self.predictor.close()
