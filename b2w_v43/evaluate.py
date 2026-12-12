"""Compare the release, previous experiment and refitted policy in the Python simulator."""
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import numpy as np
from b2w_v41.sweep import command, measure, reference, smooth
from b2w_v42.train import setup
from b2w_v42.evaluate import routes, slip
from b2w_v42.controller import Turn as Turn42
from .controller import Turn

def heldout():
    for speed in (.60,.94):
        for k in (.08,.26,.64,1.06):
            for sign in (-1,1):
                yield f'v{speed:.2f}_{sign*k:+.2f}',command(sign*k,speed),.83,sign*k
    t=np.arange(1001)*.02
    for sign in (-1,1):
        c=np.zeros((len(t),4),np.float32)
        c[:,3]=.55
        c[:,0]=(.76+.14*np.sin(.86*t))*smooth((t-.4)/1.1)
        c[:,2]=sign*c[:,0]*(.21+.88*smooth((t-2)/12))*np.sin(.34*(t-2)+.074*(t-2)**2)*smooth(t-2)*smooth(19-t)
        yield f'chirp{sign:+}',c,.71,None

def blind():
    # New test set after selecting both the bank and the suspension gains.
    for speed in (.66,.87):
        for k in (.067,.337,.824,1.125):
            for sign in (-1,1):
                yield f'arc{speed:.2f}_{sign*k:+.3f}',command(sign*k,speed),.87,sign*k
    t=np.arange(901)*.02
    for sign in (-1,1):
        for freq in (.85,1.44):
            c=np.zeros((len(t),4),np.float32)
            c[:,3]=.55
            c[:,0]=(.78+.12*np.sin(.8*t))*smooth((t-.4)/1.1)
            c[:,2]=sign*c[:,0]*(.76*np.sin(freq*(t-2))+.32*np.sin(2.3*(t-2)))*smooth(t-2)*smooth(17-t)
            yield f'mixed{sign:+}_{freq:.2f}',c,.70,None

def run(job,delay_sub=0):
    out,mode,name,cmd,mu,k=job
    e=setup(mu);r=e.runner
    policy=Turn() if mode=='43' else Turn42() if mode=='42' else None
    wheels=np.array([e.model.geom(l+'_wheel_collision').id for l in ('FL','FR','RL','RR')])
    site=e.model.site('mount').id
    prev=np.zeros(16);rows=[]
    for i in range(1,len(cmd)):
        s=e.read_state()
        if policy is not None:a=policy.control(e,s,cmd[i])
        else:
            goal=cmd[np.minimum(i+np.arange(r.K),len(cmd)-1)]
            a=r.control(s,e.sample_scan(s['p'],s['R']),cmd[i-1],goal,False)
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
    if mode=="43":policy.close()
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
    az=np.diff(d['vm'][:,2],prepend=d['vm'][0,2])*50
    stats=dict(target_k=k,az_rms=rms(az[j]),az_peak=abs(az[j]).max(),
        pitch_deg=np.degrees(abs(np.arcsin(R[j,2,0])).max()),
        pitch_range_deg=np.degrees(np.ptp(np.arcsin(R[j,2,0]))),
        mode=mode,name=name,mu=mu,delay_ms=2.5*delay_sub,curvature=measure(d,k)['curvature'] if k is not None else None,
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
    out=Path(sys.argv[1])
    modes=sys.argv[2].split(',') if len(sys.argv)>2 else ['40','42','43']
    for group,cases in [('main',routes()),('heldout',heldout()),('delay',routes()),('blind',blind())]:
        jobs=[]
        for name,cmd,mu,k in cases:
            if len(sys.argv)>3 and name not in sys.argv[3:]:continue
            if group=='delay' and name not in ('+0.10','-0.10','+0.50','-0.50','+1.00','-1.00','s','double'):continue
            for sub in ([2,4] if group=='delay' else [0]):
                folder=out/(f'delay{sub}' if sub else group)
                folder.mkdir(exist_ok=True,parents=True)
                for mode in modes:
                    if mode not in ['40','42','43']:raise ValueError(mode)
                    jobs.append(((folder,mode,name,cmd,.55 if sub else mu,k),sub))
        if jobs:
            with Pool(8) as pool:rows=pool.starmap(run,jobs,chunksize=1)
            (out/f'{group}_{"_".join(modes)}.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
