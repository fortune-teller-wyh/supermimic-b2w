import ctypes as ct
import json
from pathlib import Path
import sys
import numpy as np
from b2w_v42.train import setup, rms
from b2w_v43.train import episode
root=Path(__file__).resolve().parent
bank=json.loads((root.parent/'b2w_v43/turn43.json').read_text())
base=np.r_[np.array(bank['bank']).ravel(),bank['fit'],bank['suspension']]
lib=ct.CDLL(str(root/'roll.so'))
lib.simulate.argtypes=[ct.c_void_p]*7+[ct.c_int]*4
lib.simulate.restype=None
def rollout(e,n,X,c,pure,delay=0):
    X=np.ascontiguousarray(X,dtype=np.float64)
    c=np.ascontiguousarray(c,dtype=np.float64)
    assert X.shape==(len(X),12) and c.shape==(len(c),2)
    z=np.empty((len(X),len(c),18))
    lib.simulate(e.model._address,n.model._address,e.data.qpos.ctypes.data,base.ctypes.data,
                 X.ctypes.data,c.ctypes.data,z.ctypes.data,int(pure),len(X),len(c),delay)
    return z

def score(z,c):
    a=z[:,79:]
    yaw=np.cumsum(c[:,1])*.02
    ref=np.cumsum(c[:,:1]*.02*np.c_[np.cos(yaw),np.sin(yaw)],axis=0)
    err=a[:,:,:2]-ref[79:]
    path=rms(err-err[:,:1])*np.sqrt(2)
    az=np.diff(a[:,:,3],axis=1)*50
    track=55*path+19*rms(a[:,:,6])+13*rms(a[:,:,7])+11*rms(a[:,:,8])
    body=(7*rms(az)+.20*rms(np.diff(az,axis=1)*50)+160*np.ptp(a[:,:,2],axis=1)
          +48*abs(a[:,:,4]).max(1)+40*np.ptp(a[:,:,5],axis=1))
    effort=(.42*a[:,:,9].mean(1)+5*a[:,:,10].mean(1)+a[:,:,11].mean(1)
            +10*rms(a[:,:,12:16:2]-a[:,:,13:16:2]))
    bad=(z[:,:,2].min(1)<.40)|(abs(a[:,:,4:6]).max((1,2))>.35)
    return np.nan_to_num(track+body+effort+500*bad,nan=1e6,posinf=1e6)

def train(out):
    out.mkdir(exist_ok=True,parents=True)
    envs=[setup(mu) for mu in [.67,.8,.90,1.01]]
    modes=['step','mixed']
    center=np.array([[2.7,.115,.72,0,1.02,0,0,0,4.,.9,1.,1.],
                     [3.1,.026,.44,0,1.,0,1.,1.,1.,1.,1.,1.]])
    scale=np.array([[.38,.047,.29,1.9,.08,0,0,0,1.6,.12,.18,.15],
                    [.23,.012,.16,1.6,.036,.016,.10,.07,.6,.11,.14,.14]])
    low=np.array([[1.65,.035,.15,-6,.85,0,0,0,0,.5,.55,.45],
                  [2.1,.012,.23,-6,.85,-.07,.6,.75,0,.5,.55,.45]])
    high=np.array([[3.6,.29,1.7,6,1.26,0,0,0,10,1.15,1.6,1.5],
                   [3.65,.085,1.1,6,1.12,.07,1.3,1.2,5,1.15,1.6,1.5]])
    rng=np.random.default_rng(44121)
    sigma=scale.copy()
    history=[center.copy()]
    for i in range(56):
        X=np.clip(center[:,None]+sigma[:,None]*rng.normal(size=(2,42,12)),low[:,None],high[:,None])
        X[:,0]=center
        trials=[]
        for j,(lo,hi) in enumerate([(.044,.35),(.36,.98)]):
            rate=rng.uniform(lo,hi)*(-1)**(i+j)
            c=episode(rng,rate,i%4==2)
            e=envs[(i+j)%4]
            trials.append([score(rollout(e,envs[2],x,c,m==0),c) for m,x in enumerate(X)])
        L=np.mean(trials,0)
        for m in range(2):
            elite=X[m,L[m].argsort()[:7]]
            center[m]=.24*center[m]+.76*elite.mean(0)
            sigma[m]=np.maximum(.7*sigma[m]+.3*elite.std(0),.085*scale[m])
        if i%2==1:history.append(center.copy())
        print(i,L[:,0].round(3),L.min(1).round(3),flush=True)
        if i%8==7:np.save(out/'history.npy',history)
    for m,mode in enumerate(modes):
        X=np.array(history)[:,m]
        val=[]
        rg=np.random.default_rng(4477)
        for i in range(16):
            c=episode(rg,(-1)**i*rg.uniform(.04,.99),i%3==1)
            val.append(score(rollout(envs[i%4],envs[2],X,c,m==0),c))
        val=np.array(val)
        ix=int(np.argmin(val.mean(0)+.13*val.max(0)))
        print(mode,ix,val.mean(0)[[0,ix]],X[ix])
        np.savez(out/(mode+'.npz'),X=X,dev=val)
        (out/(mode+'.json')).write_text(json.dumps(dict(mode=mode,x=X[ix].tolist()),indent=2))
    for e in envs:e.close()
if __name__=='__main__':train(Path(sys.argv[1]))
