"""Learn the course-angle lead and support heights on randomized speed/yaw pulses."""
from .train import root,setup,batch,smooth,scores,rms
import sys,numpy as np,json
from pathlib import Path

def weights():
    table=json.loads((root/'turn.json').read_text())
    return np.array([table[k]['weights'] for k in ('gentle','middle','sharp')])

def train(folder):
    rng=np.random.default_rng(3871)
    envs=[setup(mu) for mu in [.69,.84,.9,1.02]]
    bank=weights()
    x=np.array([.05,.08,.06,0.,.08,.01,.015,.018,0.])
    sigma=np.array([.04,.035,.028,.08,.16,.012,.012,.017,.012])
    std=sigma.copy()
    t=np.arange(1,341)*.02
    for i in range(42):
        X=x+sigma*rng.normal(size=(64,9));X[0]=x
        costs=[]
        for j,(lo,hi) in enumerate([(.032,.21),(.22,.56),(.56,1.01)]):
            speed=rng.uniform(.59,.94)
            onset=rng.uniform(1.65,2.3);ramp=rng.uniform(.62,1.22)
            w=(-1)**(i+j)*rng.uniform(lo,hi)*smooth((t-onset)/ramp)*smooth((6.1-t)/ramp)
            if i%3==1:w*=1-2*smooth((t-3.5)/ramp)
            cmd=np.c_[speed*smooth((t-.38)/1.13),w]
            z=batch(envs[(i+j)%4],X,cmd,bank)
            base,stats=scores(z,cmd)
            theta=np.cumsum(w)*.02
            ref=np.cumsum(.02*cmd[:,:1]*np.c_[np.cos(theta),np.sin(theta)],axis=0)
            diff=z[:,79:,10:12]-ref[79:]
            path=rms(diff-diff[:,:1])
            height=np.ptp(z[:,79:,4],axis=1)
            shear=rms(z[:,90:,28::2]+z[:,90:,29::2])
            h,wr,v,l,ro,pi,acc,jerk,skid,neg,hips,stag,wb,lift,move,ang,end,zerr,peak,start=stats.T
            loss=.32*base+32*path+6*end+4*wr+3*acc+.072*jerk+70*height+5*shear+6*stag+5*skid+30*neg+12*lift+1.5*ang
            costs.append(loss)
        loss=np.mean(costs,0)
        elite=X[loss.argsort()[:10]]
        x=.24*x+.76*elite.mean(0)
        sigma=np.maximum(.72*sigma+.28*elite.std(0),std*.11)
        print(i,loss[0].round(3),loss.min().round(3),x.round(5).tolist())
        np.savez(folder/f'g{i:03}.npz',mu=x,elite=elite)
    (root/'fit.json').write_text(json.dumps(x.tolist(),indent=2))
if __name__=='__main__':
    path=Path(sys.argv[1]);path.mkdir(exist_ok=True,parents=True)
    train(path)
