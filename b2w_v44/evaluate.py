"""Matched 50 Hz command replay with 400 Hz plant measurements."""
import json,sys
from multiprocessing import Pool
from pathlib import Path
from unittest.mock import patch
import mujoco as mj
import numpy as np
from b2w_v41.sweep import reference,measure,command,smooth
from b2w_v42.evaluate import routes,slip
from b2w_v43.evaluate import heldout,blind
from b2w_v43.controller import Turn as Original
from .controller import Turn,setup

def indoor():
    for v in (.42,.55,.72):
        for k in (.125,.36,.7,1.15):
            for sign in (-1,1):
                yield f'v{v:.2f}_{sign*k:+.3f}',command(sign*k,v),.76,sign*k
    t=np.arange(901)*.02
    for sign in (-1,1):
        for v in (.45,.68):
            cmd=np.zeros((len(t),4),np.float32)
            cmd[:,0]=v*smooth((t-.4)/1.1)
            cmd[:,2]=sign*cmd[:,0]*(.8*np.sin(.9*(t-2))+.26*np.sin(1.9*(t-2)))*smooth(t-2)*smooth(17-t)
            cmd[:,3]=.55
            yield f'indoor{sign:+}_{v:.2f}',cmd,.76,None

def run(job):
    folder,mode,name,cmd,mu,k,delay=job
    e=setup(mu)
    controller=Original() if mode=='v43' else Turn(mode)
    wheels=np.array([e.model.geom(l+'_wheel_collision').id for l in ('FL','FR','RL','RR')])
    site=e.model.site('mount').id
    raw=[];rows=[];prev=np.zeros(16)
    step=mj.mj_step
    rot=np.empty(9)
    def record(m,d):
        step(m,d)
        if d is not e.data:return
        mj.mju_quat2Mat(rot,d.qpos[3:7])
        wx,wy,wz=d.qvel[3:6]
        vz=d.qvel[2]+.1198*(rot[6]*wy-rot[7]*wx)+.1635*(rot[7]*wz-rot[8]*wy)
        power=d.actuator_force*d.actuator_velocity
        raw.append((vz,abs(power[:12]).sum(),abs(power[12:]).sum(),np.maximum(power,0).sum()))
    with patch.object(mj,'mj_step',record):
        for c in cmd[1:]:
            phase=controller.state[0]
            act=controller.control(e,e.read_state(),c)
            e.step_control(act,prev,delay_sub=delay)
            prev=act
            s=e.read_state();p,R=s['p'],s['R']
            m=e.data.site_xpos[site].copy()
            vm=s['v']+np.cross(s['w_w'],m-p)
            x=(e.data.geom_xpos[wheels]-p)@R[:,0]
            axis=e.data.geom_xmat[wheels,8]
            gap=e.data.geom_xpos[wheels,2]-.1129*np.sqrt(1-axis**2)-.025*abs(axis)
            rows.append((p,R,m,vm,e.data.qpos.copy(),s['v'],s['w_w'],s['qd_whl'],gap,
                x[:2]-x[2:],x[::2]-x[1::2],x,phase,act,slip(e,wheels),np.isin(wheels,e.data.contact.geom.ravel())))
    e.close();controller.close()
    z=dict(zip('p R m vm qpos v w wheel gap wb stagger x phase act slip contact'.split(),map(np.array,zip(*rows))))
    z['cmd']=cmd[1:];z['raw']=np.array(raw)
    assert len(raw)==len(rows)*8 and all(np.isfinite(x).all() for x in z.values())
    np.testing.assert_allclose(z['raw'][7::8,0],z['vm'][:,2],atol=1e-10)
    if mode=='step':assert np.ptp(z['act'][:,12:],axis=1).max()<1e-12
    if mode!='v43':assert np.ptp(np.diff(z['phase']))<1e-10
    np.savez_compressed(folder/f'{mode}_{name}.npz',**z)
    stop=500 if k is not None else len(rows)
    j=slice(99,stop);c=slice(199,450) if k is not None else j
    p=z['p'];R=z['R'];v=z['v']
    rms=lambda a:float(np.sqrt(np.mean(a*a)))
    path=np.linalg.norm(p[j,:2]-reference(z)[j],axis=1)
    az=np.diff(z['raw'][:,0])[798:stop*8-1]*400
    dist=np.linalg.norm(np.diff(p[j,:2],axis=0),axis=1).sum()
    energy=z['raw'][800:stop*8,1:].sum(0)*.0025/max(dist,1e-8)
    f,h=z['slip'][c].sum(0)
    cycle=np.floor(z['phase'][c]/(2*np.pi))
    stroke=np.mean([np.ptp(z['x'][c][cycle==i],axis=0) for i in np.unique(cycle)[1:-1]],axis=0)*1000
    outer=1 if k and k>0 else 0
    m=dict(mode=mode,name=name,mu=mu,delay_ms=delay*2.5,k=k,
        curv=measure(z,k)['curvature'] if k is not None else None,
        speed=np.linalg.norm(v[c,:2],axis=1).mean(),path_cm=100*rms(path),max_cm=100*path.max(),
        wz_rms=rms(z['w'][j,2]-z['cmd'][j,2]),height_mm=1e3*np.ptp(z['m'][j,2]),
        roll=np.degrees(abs(np.arctan2(R[j,2,1],R[j,2,2])).max()),
        pitch=np.degrees(abs(np.arcsin(R[j,2,0])).max()),az400=rms(az),peak400=abs(az).max(),
        jerk50=rms(np.diff(z['vm'][:,2],n=2)[97:stop-2]*2500),slip=np.sqrt(h/f),
        reverse=(z['wheel'][c]<0).mean(),lift_mm=max(0.,1e3*z['gap'][j].max()),
        abs_Jm=sum(energy[:2]),leg_Jm=energy[0],wheel_Jm=energy[1],positive_Jm=energy[2],
        outer_mm=stroke[outer::2].mean() if k else None,inner_mm=stroke[1-outer::2].mean() if k else None,
        min_z=p[:,2].min(),min_wb=z['wb'][j].min(),contact4=z['contact'][c].all(1).mean())
    print(mode,name,*[round(m[x],4) for x in ('path_cm','wz_rms','az400','abs_Jm')],flush=True)
    return m

if __name__=='__main__':
    out=Path(sys.argv[1]);modes=sys.argv[2].split(',') if len(sys.argv)>2 else ['v43','step','mixed','equal','no_stride']
    for group,cases in [('main',routes()),('additional',heldout()),('stress',routes()),('blind',blind()),('indoor',indoor())]:
        jobs=[]
        for name,cmd,mu,k in cases:
            if len(sys.argv)>3 and name not in sys.argv[3:]:continue
            if group=='stress' and name not in ('+0.10','-0.10','+0.50','-0.50','+1.00','-1.00','s','double'):continue
            for d in ([2,4] if group=='stress' else [0]):
                folder=out/(group+str(d) if d else group)
                folder.mkdir(exist_ok=True,parents=True)
                for mode in modes:jobs.append((folder,mode,name,cmd,.55 if d else mu,k,d))
        if jobs:
            with Pool(10) as pool:metrics=pool.map(run,jobs,chunksize=1)
            (out/(group+'.json')).write_text(json.dumps(metrics,indent=2,allow_nan=False))
