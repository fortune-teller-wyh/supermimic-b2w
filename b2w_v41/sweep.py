"""Flat ground curvature sweep. Commands and measurements sampled at 50 Hz."""
from pathlib import Path
from multiprocessing import Pool
import sys,json
import numpy as np
from tools import sim2sim_mujoco as sm
from b2w_v4.controller import V4
from b2w_v4.scenes import scenes

DT=.02
K=[0.,.05,.10,.15,.20,.30,.40,.50,.75,1.,1.25]
def smooth(x):
    x=np.clip(x,0.,1.)
    return x**3*(10+x*(6*x-15))

def command(k,speed=.8):
    if k is None:return scenes()['pivot_360'][2]
    t=np.arange(551)*DT
    cmd=np.zeros((len(t),4),np.float32)
    cmd[:,3]=.55
    cmd[:,0]=speed*smooth((t-.4)/1.1)
    cmd[:,2]=speed*k*smooth(t-2)*smooth(10-t)
    return cmd

def run(job):
    out,kind,k,speed,mu=job
    cmd=command(k,speed)
    runner=V4()
    env=sm.B2WMuJoCoEnv(runner,terrain=None,mu=mu,seed=0)
    env.reset(lidar_seed=0)
    if kind!='v4':
        from .rolling import Rolling
        mode=Rolling(kind)
    wheels=np.array([env.model.geom(leg+'_wheel_collision').id for leg in ('FL','FR','RL','RR')])
    site=env.model.site('mount').id
    prev=np.zeros(16)
    rows=[]
    for i in range(1,len(cmd)):
        s=env.read_state()
        goal=cmd[np.minimum(i+np.arange(runner.K),len(cmd)-1)]
        scan=env.sample_scan(s['p'],s['R'])
        if kind=='v4' or k is None:
            act=runner.control(s,scan,cmd[i-1],goal,k is None)
        else:
            act=mode.control(s,goal,cmd[i-1],runner,scan)
        env.step_control(act,prev)
        prev=act
        s=env.read_state()
        p,R=s['p'],s['R']
        m=env.data.site_xpos[site].copy()
        vm=s['v']+np.cross(s['w_w'],m-p)
        xyzw=env.data.geom_xpos[wheels]
        axis=env.data.geom_xmat[wheels,8]
        gap=xyzw[:,2]-.1129*np.sqrt(1-axis**2)-.025*abs(axis)
        fore=(xyzw-p)@R[:,0]
        contact=np.isin(wheels,env.data.contact.geom.ravel())
        rows.append((p,R,m,vm,env.data.qpos.copy(),s['v'],s['w_w'],s['qd_whl'],gap,contact,fore[:2]-fore[2:],act))
    env.close()
    keys='p R m vm qpos v w wheel gap contact wb act'.split()
    data=dict(zip(keys,map(np.asarray,zip(*rows))))
    data['cmd']=cmd[1:]
    name='pivot' if k is None else f'{kind}_{k:+.2f}'
    np.savez_compressed(out/(name+'.npz'),**data)
    a=measure(data,k)
    print(name,' '.join(f'{x}={a[x]:.4f}' for x in ('jrms','az','roll','lift_mm','four','wb_min')),flush=True)
    return dict(name=name,mode=kind,k=k,command_speed=speed if k is not None else 0.,mu=mu,**a)

def reference(d):
    # Integrate commanded speed and yaw rate from the measured turn-entry pose.
    c=d['cmd']; R=d['R'][99]
    psi=np.arctan2(R[1,0],R[0,0])+np.cumsum(c[:,2].astype(float))*DT
    xy=np.cumsum(c[:,0,None]*np.column_stack((np.cos(psi),np.sin(psi)))*DT,axis=0)
    return xy-xy[99]+d['p'][99,:2]

def measure(d,k):
    p,R,m,vm,v,w=d['p'],d['R'],d['m'],d['vm'],d['v'],d['w']
    yaw=np.unwrap(np.arctan2(R[:,1,0],R[:,0,0]))
    roll=np.degrees(np.arctan2(R[:,2,1],R[:,2,2]))
    pitch=np.degrees(-np.arcsin(R[:,2,0]))
    acc=np.diff(vm,axis=0,prepend=vm[:1])/DT
    jerk=np.diff(acc,axis=0,prepend=acc[:1])/DT
    speed=np.linalg.norm(v[:,:2],axis=1)
    j=slice(99,500) if k is not None else slice(24,550)
    c=slice(199,450) if k is not None else slice(99,450)
    def rms(x):return float(np.sqrt(np.mean(x**2)))
    path=np.cumsum(np.linalg.norm(np.diff(p[c,:2],axis=0,prepend=p[c,:2][:1]),axis=1))
    angle=np.unwrap(np.arctan2(v[c,1],v[c,0]))
    curvature=np.polyfit(path,angle,1)[0] if k is not None else 0.
    wheel=d['wheel'][c]*.1129
    ref=reference(d)
    path_err=np.linalg.norm(p[j,:2]-ref[j],axis=1)
    if k is None:
        return dict(yaw_deg=float(np.degrees(yaw[549])),drift=float(np.linalg.norm(p[:550,:2],axis=1).max()),
                    jrms=rms(jerk[j,2]),az=rms(acc[j,2]),roll=float(abs(roll[j]).max()),
                    pitch=float(abs(pitch[j]).max()),height_mm=float(1000*np.ptp(m[j,2])),
                    lift_mm=float(1000*max(0,d['gap'][j].max())),four=float(d['contact'][j].all(1).mean()),
                    wb_min=float(d['wb'][j].min()),min_z=float(p[:,2].min()))
    return dict(max_path_error_m=float(path_err.max()),speed=float(speed[c].mean()),curvature=float(curvature),jrms=rms(jerk[j,2]),j3=rms(np.linalg.norm(jerk[j],axis=1)),az=rms(acc[j,2]),jsteady=rms(jerk[c,2]),j95=float(np.percentile(abs(jerk[j,2]),95)),roll=float(abs(roll[j]).max()),pitch=float(abs(pitch[j]).max()),height_mm=float(1000*np.ptp(m[j,2])),lift_mm=float(1000*max(0,d['gap'][j].max())),four=float(d['contact'][j].all(1).mean()),wb_min=float(d['wb'][j].min()),yawstd=float(w[c,2].std()),slip=rms(np.degrees(np.arctan2((v[c]*R[c,:,1]).sum(1),(v[c]*R[c,:,0]).sum(1)))),right_left=float((wheel[:,1::2]-wheel[:,::2]).mean()),yaw_deg=float(np.degrees(yaw[j][-1]-yaw[j][0])),drift=float(np.linalg.norm(p[j,:2],axis=1).max()),min_z=float(p[:,2].min()))

if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    modes=sys.argv[2].split(',')
    speed,mu=map(float,sys.argv[3:5])
    ks=list(map(float,sys.argv[5:])) or K+[-k for k in K[1:]]
    jobs=[(out,mode,k,speed,mu) for mode in modes for k in ks]
    if 'v4' in modes:jobs.append((out,'v4',None,speed,mu))
    with Pool(8) as pool:result=pool.map(run,jobs)
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
