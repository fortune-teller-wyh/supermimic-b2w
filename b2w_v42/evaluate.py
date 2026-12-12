"""Paired trials on the same model, ground, friction, start and command."""
from multiprocessing import Pool
from pathlib import Path
import sys,json
import numpy as np
import mujoco as mj
from b2w_v41.sweep import K,command,reference,smooth,measure
from b2w_v41.rolling import Rolling
from .controller import Turn
from .train import setup

def routes():
    for k in K+[-v for v in K[1:]]:
        yield f'{k:+.2f}',command(k),.9,k
    t=np.arange(801)*.02
    for name,mu in [('s',.78),('exit',.86),('double',.81),('reverse_s',.98)]:
        cmd=np.zeros((len(t),4),np.float32)
        cmd[:,3]=.55
        cmd[:,0]=.8*smooth((t-.4)/1.1)
        def pulse(a,b):return smooth((t-a)/.8)*smooth((b-t)/.8)
        if name=='exit':
            cmd[:,2]=-np.pi/6*pulse(2,5.8)
        elif name=='double':
            cmd[:,0]*=1-.23*pulse(2,6.8)+.12*pulse(8,12.8)
            cmd[:,2]=np.pi/4*(pulse(2,6.8)-pulse(8,12.8))
        else:
            cmd[:,2]=(.62 if name=='s' else -.47)*np.sin((t-2)*np.pi/3)*pulse(2,14)
        yield name,cmd,mu,None

    # Additional variable-rate courses for the calibrated model.
    for name,mu,v,sign in [('weave',.76,.67,1),('fast_weave',.95,.91,-1),
                           ('hook',.73,.72,-1),('fast_hook',.97,.89,1)]:
        cmd=np.zeros((len(t),4),np.float32)
        cmd[:,3]=.55
        cmd[:,0]=v*smooth((t-.4)/1.1)
        if 'weave' in name:
            cmd[:,2]=sign*(.46*np.sin(2.21*(t-2))+.19*np.sin(.75*(t-2)))*pulse(2,14.4)
        else:
            cmd[:,2]=sign*(.87*pulse(2.34,6.76)-.31*pulse(7.05,10.8)+.15*pulse(11.,14.))
            cmd[:,0]*=1-.14*pulse(2,6.2)
        yield name,cmd,mu,None

    # Held out from all development, including damping selection.
    for name,mu,v,sgn in [('chicane',.74,.69,1),('slalom',.93,.92,-1),
                           ('u_left',.77,.84,1),('u_right',.96,.76,-1)]:
        cmd=np.zeros((len(t),4),np.float32);cmd[:,3]=.55
        cmd[:,0]=v*smooth((t-.4)/1.1)
        if name.startswith('u_'):
            cmd[:,2]=sgn*(np.pi/3.8*pulse(2.6,7.2)-.48*pulse(8.2,10.7)+.24*pulse(11.3,14.6))
            cmd[:,0]*=1-.12*pulse(2.2,7.6)
        else:
            cmd[:,2]=sgn*(.34*np.sin(1.58*(t-2))+.37*np.sin(2.75*(t-2)))*pulse(2,14)
        yield name,cmd,mu,None

def slip(env,wheels):
    model,d=env.model,env.data
    force=np.empty(6);jac=np.empty((3,model.nv))
    weight=energy=0.
    for i,con in enumerate(d.contact):
        g1,g2=con.geom
        if g2==0:g1,g2=g2,g1
        if g1!=0 or g2 not in wheels:continue
        mj.mj_contactForce(model,d,i,force)
        mj.mj_jac(model,d,jac,None,con.pos,model.geom_bodyid[g2])
        vel=jac[:2]@d.qvel
        weight+=force[0];energy+=force[0]*(vel@vel)
    return weight,energy

def run(job,delay_sub=0):
    out,mode,name,cmd,mu,k=job
    e=setup(mu);r=e.runner
    policy=Turn() if mode=='42' else Rolling('roll')
    wheels=np.array([e.model.geom(l+'_wheel_collision').id for l in ('FL','FR','RL','RR')])
    site=e.model.site('mount').id
    prev=np.zeros(16);rows=[]
    for i in range(1,len(cmd)):
        s=e.read_state()
        if mode=='42':a=policy.control(e,s,cmd[i])
        else:
            goal=cmd[np.minimum(i+np.arange(r.K),len(cmd)-1)]
            a=policy.control(s,goal,cmd[i-1],r,e.sample_scan(s['p'],s['R']))
        e.step_control(a,prev,delay_sub=delay_sub)
        prev=a
        s=e.read_state();p,R=s['p'],s['R']
        m=e.data.site_xpos[site].copy()
        vm=s['v']+np.cross(s['w_w'],m-p)
        pos=e.data.geom_xpos[wheels]
        axis=e.data.geom_xmat[wheels,8]
        gap=pos[:,2]-.1129*np.sqrt(1-axis**2)-.025*abs(axis)
        x=(pos-p)@R[:,0]
        rows.append((p,R,m,vm,e.data.qpos.copy(),s['v'],s['w_w'],s['qd_whl'],gap,
            np.isin(wheels,e.data.contact.geom.ravel()),x[:2]-x[2:],x[::2]-x[1::2],slip(e,wheels)))
    e.close()
    d=dict(zip('p R m vm qpos v w wheel gap contact wb stagger slip_data'.split(),map(np.array,zip(*rows))))
    d['cmd']=cmd[1:]
    np.savez_compressed(out/f'{mode}_{name}.npz',**d)
    j=slice(99,500 if k is not None else None)
    c=slice(199,450) if k is not None else j
    p,R=d['p'],d['R']
    def rms(x):return float(np.sqrt(np.mean(x*x)))
    path=np.linalg.norm(p[j,:2]-reference(d)[j],axis=1)
    yaw=np.unwrap(np.arctan2(R[:,1,0],R[:,0,0]))
    f,h=d['slip_data'][c].sum(0)
    rev=d['wheel'][c]*.1129<0
    stats=dict(mode=mode,name=name,mu=mu,delay_ms=2.5*delay_sub,curvature=measure(d,k)['curvature'] if k is not None else None,
        speed=np.linalg.norm(d['v'][c,:2],axis=1).mean(),path_rms_m=rms(path),path_max_m=path.max(),
        yaw_err_deg=np.degrees(yaw[-1]-yaw[99]-.02*d['cmd'][100:,2].astype(float).sum()),
        wz_err=rms(d['w'][j,2]-d['cmd'][j,2]),slip_ms=np.sqrt(h/f),
        reverse_frac=rev.mean(),reverse_by_wheel=rev.mean(0).tolist(),stagger_mm=1000*rms(d['stagger'][c]),
        height_mm=1000*np.ptp(d['m'][j,2]),roll_deg=np.degrees(abs(np.arctan2(R[j,2,1],R[j,2,2])).max()),
        jerk=rms(np.diff(d['vm'][:,2],n=2)[97:j.stop-2 if j.stop else None]*2500),
        min_wb=d['wb'][j].min(),min_z=p[:,2].min(),lift_mm=max(0.,1000*d['gap'][j].max()))
    print(mode,name,*[round(stats[x],4) for x in ['speed','path_rms_m','yaw_err_deg','slip_ms','reverse_frac','stagger_mm','height_mm','jerk','lift_mm']])
    return stats

if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    jobs=[(out,mode,*a) for a in routes() if len(sys.argv)==2 or a[0] in sys.argv[2:] for mode in ('41','42')]
    with Pool(10) as pool:metrics=pool.map(run,jobs,chunksize=1)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
