"""Run V4 in closed loop and save actual simulator states for deterministic replay."""
import argparse
import json
import math
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from tools import sim2sim_mujoco as sm
from .controller import V4
from .scenes import scenes


def evaluate(job):
    name,out,mu,noise = job
    suite,lane,cmd,(enter,leave) = scenes()[name]
    terrain = sm.build_terrain_numpy(suite)
    runner = V4()
    origin = dict(terrain.eval_lanes)[lane]
    lidar = sm.LidarSimCfg.realistic() if noise else sm.LidarSimCfg.clean()
    env = sm.B2WMuJoCoEnv(runner,terrain=terrain,mu=mu,lidar_cfg=lidar,seed=0)
    env.reset(*origin,lidar_seed=0)
    wheel = [env.model.geom(f'{leg}_wheel_collision').id for leg in ('FL','FR','RL','RR')]
    prev = np.zeros(16)
    frames = []
    for i in range(1,len(cmd)):
        obs = env.read_state()
        scan = env.sample_scan(obs['p'],obs['R'])
        goals = cmd[np.minimum(i+np.arange(runner.K),len(cmd)-1)]
        action = runner.control(obs,scan,cmd[i-1],goals,enter<=i<leave)
        env.step_control(action,prev)
        prev = action
        s = env.read_state()
        p,R = s['p'],s['R']
        xyz = env.data.geom_xpos[wheel]
        bx = (xyz-p) @ R[:,0]
        axis = env.data.geom_xmat[wheel,8]
        lift = np.maximum(0,xyz[:,2]-.1129*np.sqrt(1-axis**2)-.025*abs(axis)-terrain.height_batch(xyz[:,:2]))
        frames.append((env.data.qpos.copy(),p,R,s['v'],s['w_b'],bx,lift,xyz.copy(),action))
    env.close()
    qpos,p,R,v,w,bx,lift,xyz,actions = map(np.asarray,zip(*frames))
    yaw = np.degrees(np.unwrap(np.arctan2(R[:,1,0],R[:,0,0])))
    tilt = np.degrees(np.arccos(np.clip(R[:,2,2],-1,1)))
    speed = (v*R[:,:,0]).sum(1)
    wb = bx[:,:2]-bx[:,2:]
    error = np.abs(bx[:,::2]-bx[:,1::2])
    height = p[:,2]-terrain.height_batch(p[:,:2])
    drift = np.linalg.norm(p[:,:2]-origin,axis=1)
    path = np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1).sum()
    m = dict(duration_s=len(qpos)*.02,travel_m=path,final_x=p[-1,0],final_y=p[-1,1]-origin[1],
             min_wheelbase_m=wb.min(),tilt_rms_deg=np.sqrt(np.mean(tilt**2)),peak_tilt_deg=tilt.max(),
             min_height_m=height.min(),heading_deg=yaw[-1],max_drift_m=drift.max(),
             mean_alignment_cm=100*error.mean(0),max_alignment_cm=100*error.max(0),
             last_wheel_x_m=xyz[-1,:,0].min()-.1129,peak_lift_cm=100*lift.max(0),
             speed_rmse=np.sqrt(np.mean((speed-cmd[1:,0])**2)),yaw_rate_rmse=np.sqrt(np.mean((w[:,2]-cmd[1:,2])**2)))
    if leave:
        start=max(0,enter-2)
        stop=leave-2
        turn=yaw[stop]-(yaw[start] if enter else 0.)
        ref=np.degrees(.02*cmd[enter:leave,2].sum(dtype=float))
        m.update(turn_deg=turn,turn_error_deg=abs(turn-ref),
                 turn_drift_cm=100*np.linalg.norm(p[start:stop+1,:2]-(p[start,:2] if enter else origin),axis=1).max(),
                 last_second_yaw_range_deg=np.ptp(yaw[stop-49:stop+1]))
        if enter:
            m.update(switch_speed_mps=np.linalg.norm(v[[start,stop],:2],axis=1),
                     departure_m=np.linalg.norm(p[-1,:2]-p[stop,:2]),approach_m=drift[start])
        if name=='pivot_switch':
            m['before_reverse_deg']=yaw[np.flatnonzero(cmd[:,2]<0)[0]-2]
    if name=='double_oblique_curbs':
        m['last_edge_margin_m']=((xyz[-1,:,0]-5.8)*np.cos(np.deg2rad(35))-(xyz[-1,:,1]-6)*np.sin(np.deg2rad(35))).min()-.95-.165-.1129
    end={'low_threshold':6.76,'high_threshold':5.175,'steps_updown':8.26,'gravel_ramp_9deg':8.8,
         'discrete_bumps':8.54,'asym_gravel':8.15,'compound_waves_bumps':7.5}.get(name)
    if end is not None:m['last_edge_margin_m']=m['last_wheel_x_m']-end
    np.savez_compressed(out/(name+'.npz'),qpos=qpos,p=p,v=v,w=w,yaw=yaw,tilt=tilt,speed=speed,
        wb=wb,bx=bx,lift=lift,cmd=cmd[1:],origin=origin,interval=(enter,leave),actions=actions)
    print(name,' '.join(f'{k}={float(m[k]):.3f}' for k in ('final_x','final_y','heading_deg','peak_tilt_deg',
        'min_wheelbase_m','min_height_m','last_edge_margin_m','turn_error_deg','turn_drift_cm') if k in m),flush=True)
    return name,m


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--mu',type=float,default=.9)
    parser.add_argument('--noise',action='store_true')
    parser.add_argument('--only',nargs='+',choices=list(scenes()))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with Pool(6) as pool:
        results=dict(pool.map(evaluate,[(n,args.out,args.mu,args.noise) for n in args.only or scenes()]))
    (args.out/'results.json').write_text(json.dumps(results,default=lambda v:v.tolist(),indent=2,allow_nan=False))
