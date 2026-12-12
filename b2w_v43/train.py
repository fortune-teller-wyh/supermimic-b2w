"""Refine the V4.2 bank with closed-loop CEM. No test routes are used here."""
from pathlib import Path
import json
import sys
import numpy as np
from b2w_v42.controller import Turn
from b2w_v42.train import setup, batch, smooth, rms

def loss(z, cmd):
    # Position and vertical speed at the mount, expressed in world coordinates.
    a=z[:,79:]
    yaw,wr,dv,lat,h,vz,roll,negpitch,wx,wy,x,y=a[:,:,:12].transpose(2,0,1)
    mount=h+.1635*negpitch+.1198*np.sqrt(np.maximum(0,1-roll**2-negpitch**2))
    theta=.02*np.cumsum(cmd[:,1])
    ref=np.cumsum(.02*cmd[:,:1]*np.c_[np.cos(theta),np.sin(theta)],axis=0)
    err=a[:,:,10:12]-ref[79:]
    path=np.sqrt(2)*rms(err-err[:,:1])
    az=50*np.diff(vz,axis=1)
    jerk=50*np.diff(az,axis=1)
    lift,fore,side,wheel,hip=np.split(a[:,:,12:],5,axis=2)
    mismatch=wheel-(cmd[None,79:,:1]-cmd[None,79:,1:]*side)
    failure=(z[:,:,4].min(1)<.34)|(np.min(fore[:,:,:2]-fore[:,:,2:],axis=(1,2))<.53)
    tracking=44*path+12*rms(wr)+15*rms(dv)+9*abs(yaw[:,-1])+2*rms(lat)
    body=(9*rms(az)+.27*rms(jerk)+125*np.ptp(mount,axis=1)+60*rms(roll)
          +35*np.max(abs(roll),axis=1)+45*np.ptp(negpitch,axis=1)+3*(rms(wx)+rms(wy)))
    wheels=(7*rms(mismatch)+40*rms(np.maximum(.05-wheel,0))+22*rms(fore[:,:,::2]-fore[:,:,1::2])
            +24*rms(lift)+2*rms(hip)+2*rms(np.diff(side,axis=1)*50))
    return np.nan_to_num(tracking+body+wheels+100*failure,nan=1e5,posinf=1e5)

def episode(rng,rate,flip):
    t=np.arange(1,311)*.02
    speed=rng.uniform(.58,.98)*smooth((t-.4)/1.1)
    width=rng.uniform(.67,1.22)
    w=rate*smooth((t-rng.uniform(1.73,2.15))/width)*smooth((5.91-t)/width)
    if flip:
        w*=1-2*smooth((t-3.28)/width)
        speed*=1+rng.uniform(-.15,.09)*smooth((t-2)/1.4)
    return np.c_[speed,w]

def train(out):
    out.mkdir(parents=True,exist_ok=True)
    base=Turn()
    envs=[setup(mu) for mu in (.62,.77,.9,1.02)]
    rng=np.random.default_rng(431206)
    std=np.zeros(66)
    std[[0,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]]=[
        .17,.009,.012,.015,.012,.005,.005,.018,.014,.004,.004,.11,.12,.11,.23,.5]
    std[[22,23,24,25,26,28,29,31,32,33,34,36,37,38,45,46]]=[
        .003,.009,.009,.19,.25,.043,.09,.024,.035,.025,.1,.06,.008,.008,.009,.004]
    std[50:62]=[.007,.007,.003,.003,.004,.004,.005,.005,.006,.006,.004,.004]
    std[62:]=[.17,.16,.1,.1]
    bounds=[(.036,.235),(.235,.59),(.59,1.04)]
    bank=base.weights.copy()
    for phase,(group,n,scale) in enumerate([(None,68,1.),(0,40,.48),(1,40,.48),(2,52,.58)]):
        x=np.zeros(66)
        spread=std*scale
        candidates=[x]
        mask=np.ones((3,1)) if group is None else np.eye(3)[:,group,None]
        def evaluate(X,env,cmd):
            banks=bank+mask*X[:,None,:]
            z=batch(env,np.tile(base.fit,(len(X),1)),cmd,banks)
            return loss(z,cmd)
        for i in range(n):
            X=x+spread*rng.normal(size=(56,66))
            X[0]=x
            X[:,0]=np.clip(X[:,0],1.7-bank[:,0].min(),3.75-bank[:,0].max())
            trials=[]
            for j in (range(3) if group is None else [group,group]):
                rate=rng.choice([-1,1])*rng.uniform(*bounds[j])
                cmd=episode(rng,rate,rng.random()<.29)
                trials.append(evaluate(X,envs[rng.integers(4)],cmd))
            costs=np.mean(trials,axis=0)
            elite=X[costs.argsort()[:8]]
            x=.25*x+.75*elite.mean(0)
            spread=np.maximum(.72*spread+.28*elite.std(0),std*scale*.09)
            if i%3==0 or i==n-1:candidates.append(x)
            print(phase,i,round(costs[0],4),round(costs.min(),4),flush=True)
        X=np.array(candidates)
        val=[]
        for j in range(18):
            rate=(-1)**j*rng.uniform(*bounds[j%3 if group is None else group])
            val.append(evaluate(X,envs[j%4],episode(rng,rate,j%4==2)))
        val=np.array(val)
        score=val.mean(0)+.18*val.max(0)
        best=score.argmin()
        bank+=mask*X[best]
        print('dev',phase,best,score[0],score[best],flush=True)
        np.savez(out/f'phase{phase}.npz',candidates=X,losses=val,bank=bank)
        (out/f'phase{phase}.json').write_text(json.dumps(dict(bank=bank.tolist(),fit=base.fit.tolist()),indent=2))
    for e in envs:e.close()

if __name__=='__main__':train(Path(sys.argv[1]))
