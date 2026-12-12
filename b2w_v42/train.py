"""Elite-distribution policy search on closed-loop MuJoCo rollouts."""
from pathlib import Path
import sys,ctypes as ct,time,json
import numpy as np
from b2w_v4.controller import V4
from b2w_v4.gait import PARAMS
from tools.sim2sim_mujoco import B2WMuJoCoEnv
root=Path(__file__).resolve().parent
lib=ct.CDLL(str(root/'roll.so'))
lib.batch.argtypes=[ct.c_void_p]*6+[ct.c_int]*4
lib.batch.restype=None
def setup(mu=.9):
    env=B2WMuJoCoEnv(V4(),mu=mu)
    env.reset()
    assert [env.model.geom(f'{s}_wheel_collision').id for s in ('FL','FR','RL','RR')]==[24,36,48,60]
    assert env.model.nq==23 and env.info['base_bid']==1 and list(env.info['whl_act'])==[12,13,14,15]
    return env

def batch(env,x,cmd,bank=None):
    x=np.ascontiguousarray(x,dtype=np.float64)
    cmd=np.ascontiguousarray(np.broadcast_to(cmd,(len(x),*cmd.shape[-2:])),dtype=np.float64)
    n,t,_=cmd.shape
    if x.shape==(n,50):x=np.pad(x,((0,0),(0,16)))
    assert x.shape==(n,66 if bank is None else 9)
    if bank is not None:
        bank=np.ascontiguousarray(bank,dtype=np.float64)
        assert bank.shape in [(3,66),(n,3,66)]
    z=np.empty((n,t,32))
    lib.batch(env.model._address,env.data.qpos.ctypes.data,x.ctypes.data,cmd.ctypes.data,z.ctypes.data,None if bank is None else bank.ctypes.data,int(bank is not None and bank.ndim==3),n,t,14)
    return z

def smooth(t):
    x=np.clip(t,0,1)
    return x**3*(10-15*x+6*x*x)
def command(speed,rate,dur=5.4,flip=0):
    t=np.arange(1,round(dur*50)+1)*.02
    w=rate*smooth((t-1.8)/.85)*smooth((dur-.48-t)/.83)
    if flip:w*=1-2*smooth((t-dur*.5-.35)/.95)
    return np.column_stack([speed*smooth((t-.38)/1.13),w])

def rms(x):return np.sqrt(np.mean(x*x,axis=tuple(range(1,x.ndim))))
def scores(z,cmd):
    a=z[:,87:]; c=cmd[None,87:,:]
    y,r,v,lat,ht,vz,roll,pitch,wx,wy,px,py=a[:,:,:12].transpose(2,0,1)
    lift,x,b,wh,hip=np.split(a[:,:,12:],5,axis=2)
    wb=(x[:,:,:2]-x[:,:,2:]).min((1,2))
    az=np.diff(vz,axis=1)*50
    slip=wh-(c[:,:,:1]-c[:,:,1:]*b)
    rev=np.maximum(0.,.04-wh)
    bad=(z[:,:,4].min(1)<.34)
    metrics=np.stack([rms(y),rms(r),rms(v),rms(lat),rms(roll),rms(pitch),rms(az),rms(np.diff(az,axis=1)*50),rms(slip),rms(rev),rms(hip),rms(x[:,:,::2]-x[:,:,1::2]),wb,rms(lift),rms(np.diff(b,axis=1)*50),rms(wx)+rms(wy),abs(y[:,-1]),rms(ht-.55),np.max(abs(y),axis=1),rms(z[:,35:87,2])],1)
    h,w,d,l,ro,pi,acc,jerk,skid,neg,hips,stag,wb,lift,move,ang,end,zerr,peak,start=metrics.T
    score=17*h+5*w+8*d+7*l+13*ro+7*pi+1.1*acc+.014*jerk+3*skid+12*neg+4*hips+7*stag+25*np.maximum(0,.555-wb)+12*lift+.75*move+.75*ang+6*end+5*zerr+4*peak+2.5*start+bad*40
    return score,metrics

def initial():
    x=np.r_[list(json.loads(Path('b2w_v4/policy.json').read_text()).values()),.25,.9,0.,.2,2.3,0.,.035,0.,0.,.5,0.]
    x[21]=12;x[30]=0.;x[35]=5.
    sig=np.r_[np.array(list(PARAMS.values()))[:,1]*.31,.08,.3,.012,.09,.5,.025,.022,.018,.018,.5,.45]
    sig[21]=3.;sig[35]=1.8;sig[31]=.06;sig[20]=1.;sig[0]=.18
    return x,sig
def train(folder,n,p,seed,restart=None):
    folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(seed)
    x,std=initial()
    if restart:x=np.load(restart)['mu'];std*=.48
    sig=std.copy()
    envs={mu:setup(mu) for mu in (.65,.9,1.05)}
    print('metric order: yaw, yaw rate, speed, lateral, roll, pitch, az, jz, wheel error, reverse, hips, stagger, wb, lift, leg speed, body rates, final yaw, height, peak yaw, start')
    for i in range(n):
        tic=time.time()
        X=x+sig*rng.normal(size=(p,len(x)))
        X[0]=x
        X[:,0]=np.clip(X[:,0],1.6,3.6)
        X[:,41]=np.clip(X[:,41],0,.09);X[:,42]=np.clip(X[:,42],.05,.65)
        X[:,48]=np.clip(X[:,48],0,4)
        X[:,20]=np.clip(X[:,20],1.5,10)
        speed=[.8,.68,.87,.75,.8][i%5]
        rate=[.36,.56,.22,.68,.14,.45,.30,.59][i%8]*(-1 if (i//4)%2 else 1)
        dur=4.5 if i<12 else 5.7
        env=envs[.9 if i<12 or i%4<2 else (.65 if i%4==2 else 1.05)]
        cmd=command(speed,rate,dur)
        cost,val=scores(batch(env,X,cmd),cmd)
        if i>=10:
            c2=command(.8,-[.15,.51,.32,.73,.27][i%5],5.1 if i%3 else 6.5,i%3==0)
            other,_=scores(batch(envs[.9],X,c2),c2)
            cost=.5*(cost+other)+.15*np.maximum(cost,other)
        idx=cost.argsort()[:max(6,p//8)]
        elite=X[idx]
        x=.25*x+.75*elite.mean(0)
        sig=np.maximum(.68*sig+.32*elite.std(0),std*.17)
        print(i,round(time.time()-tic,2),round(cost[0],3),round(cost.min(),3),val[idx[0]].round(4).tolist(),flush=True)
        np.savez(folder/f'g{i:03}.npz',mu=x,elite=elite,scores=cost[idx],sig=sig)
if __name__=='__main__':
    train(sys.argv[1],*map(int,sys.argv[2:5]),*sys.argv[5:])
