"""Back stability study. V4 is unchanged. Record the body-fixed mount in world axes."""
from pathlib import Path
from multiprocessing import Pool
import sys
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from tools import sim2sim_mujoco as sm
from .controller import V4
from .scenes import scenes

# Name, caption, design parameters, end of test section (m), target speed (m/s).
CASES = [
    ('cross_wave','双轨反相波浪','左右轮道高低交替，单侧振幅 4 cm',7.4,.65),
    ('high_threshold','连续高门槛','两道 14 cm 门槛，顶宽 30 cm',5.175,.50),
    ('split_blocks','左右错层台阶','单侧台阶高 6–9 cm，左右交替',7.4,.58),
    ('trenches','斜向排水沟','三道凹槽，深度依次为 5、7、9 cm',7.4,.64),
    ('double_oblique_curbs','双向斜交路缘','两组路缘反向倾斜 35°，高度 6.5–8 cm',None,.60),
    ('camber','交替横坡','横坡从左倾切换至右倾，最大坡角 10°',7.4,.65),
    ('stone','高低石板路','不等高铺装，单块高差范围 0–8 cm',7.4,.60),
    ('washboard','变间距减速带','间距逐渐缩短，最高 6 cm',7.4,.63),
    ('compound_waves_bumps','长波叠加凸起','波浪振幅 5 cm，叠加三处局部凸起',7.5,.65),
    ('asym_gravel','错层碎石路','左右轮道高差 8 cm，中途交换高低侧',8.15,.60),
    ('gravel_ramp_9deg','碎石上坡与下坡','9° 坡面，叠加不规则碎石起伏',8.8,.65),
    ('compound','复合障碍路','斜坡、错位凸台、横沟与连续波浪',7.4,.60),
    ('pivot_360','原地旋转一圈','平地左转 360°，观察背部起伏',None,0.),
]
NEW={'cross_wave','split_blocks','trenches','camber','stone','washboard','compound'}
def custom(n):
    res=.025
    x,y=np.meshgrid(np.linspace(-4,13,681),np.linspace(-5,5,401))
    def edge(a):return .5-.5*np.cos(np.pi*np.clip(a,0,1))
    def span(a,b,s):return edge((x-a)/s)*edge((b-x)/s)
    def bump(a,w):return .5+.5*np.cos(np.pi*np.clip(np.abs(a)/w,0,1))
    side=np.tanh(y/.092)
    region=span(1.,7.4,.50)
    z=np.zeros_like(x)
    if n=='cross_wave':
        z=.04*side*np.sin(2*np.pi*(x-1)/1.28)*region
    elif n=='split_blocks':
        for i,h in enumerate([.065,.08,.09,.06,.085,.07,.08]):
            a=1.1+i*.90
            z+=h*span(a,a+.79,.085)*edge(((-1)**i*y+.035)/.07)
    elif n=='trenches':
        for i,h in enumerate([.05,.07,.09]):
            a=x-(1.85+2.23*i)+(-1)**i*.50*y
            z-=h*edge((.36-np.abs(a))/.19)
        z*=region
    elif n=='camber':
        z=np.clip(y,-.85,.85)*np.tan(np.deg2rad(10))*np.sin((x-1)*2*np.pi/3.2)*region
    elif n=='stone':
        rng=np.random.default_rng(405)
        for j in range(-5,5):
            for i in range(10):
                a=.83+.68*i+.34*(j%2)
                h=rng.choice([0,.02,.035,.05,.07,.08])
                z+=h*span(a,a+.665,.055)*edge((y-.48*j)/.04)*edge((.48*(j+1)-y)/.04)
        z*=span(1,7.4,.2)
    elif n=='washboard':
        for i,a in enumerate([1.45,2.45,3.35,4.15,4.85,5.45,5.98,6.46,6.89,7.25]):
            z+=(.04+.01*(i%3))*bump(x-a,.145)
    elif n=='compound':
        z=.16*span(1,5.0,1.25)
        z+=.06*span(2.41,2.96,.09)*(1+side)/2+.07*span(3.02,3.55,.09)*(1-side)/2
        z-=.065*bump(x-5.40,.30)
        z+=.044*np.sin((x-5.8)*2*np.pi/.94)*span(5.8,7.4,.34)
    else:raise KeyError(n)
    z=(z*edge((4.7-np.abs(y))/.8)).astype(np.float32)
    return sm.NumpyTerrain(z,gaussian_filter(z,1.1/res,mode='nearest'),-4.,-5.,res,[(n,(0.,0.))],n,1.1)

def setup(case):
    n,_,_,_,speed=case
    if n in NEW:
        terrain=custom(n)
        cmd=sm._ramp_segment(round((10.3/speed+1.05)*50)+1,.55,[(.3,0,0),(1.1,speed,0),(20,speed,0)])
        return terrain,(0.,0.),cmd
    suite,lane,cmd,_=scenes()[n]
    terrain=sm.build_terrain_numpy(suite)
    return terrain,dict(terrain.eval_lanes)[lane],cmd

def run(job):
    case,out,scale=job
    n,title,_,end,_=case
    terrain,start,cmd=setup(case)
    if n!='pivot_360' and scale!=1.:
        # Keep the start ramp and shorten the cruise to stay on the same track.
        cmd=cmd[:60+round((len(cmd)-60)/scale)].copy()
        cmd[:,0]*=scale
    runner=V4()
    env=sm.B2WMuJoCoEnv(runner,terrain=terrain,mu=.90,lidar_cfg=sm.LidarSimCfg.clean(),seed=0)
    env.reset(*start,lidar_seed=0)
    site=env.model.site('mount').id
    wheel=[env.model.geom(f'{leg}_wheel_collision').id for leg in ('FL','FR','RL','RR')]
    prev=np.zeros(16)
    seq=[]
    for i in range(1,len(cmd)):
        s=env.read_state()
        scan=env.sample_scan(s['p'],s['R'])
        goals=cmd[np.minimum(i+np.arange(runner.K),len(cmd)-1)]
        a=runner.control(s,scan,cmd[i-1],goals,n=='pivot_360')
        env.step_control(a,prev)
        prev=a
        t=env.read_state()
        p,R,w=t['p'],t['R'],t['w_w']
        xyz=env.data.geom_xpos[wheel]
        bx=(xyz-p)@R[:,0]
        wb=min(bx[:2]-bx[2:])
        mount=env.data.site_xpos[site].copy()
        assert np.allclose(mount,p+R@runner.back_offset,atol=1e-7)
        velocity=t['v']+np.cross(w,mount-p)
        seq.append((env.data.qpos.copy(),p,R,mount,velocity,wb,xyz.copy(),t['v']@R[:,0]))
    env.close()
    qpos,p,R,mount,vel,wb,feet,speed=map(np.asarray,zip(*seq))
    roll=np.degrees(np.arctan2(R[:,2,1],R[:,2,2]))
    pitch=np.degrees(np.arcsin(np.clip(-R[:,2,0],-1,1)))
    yaw=np.degrees(np.unwrap(np.arctan2(R[:,1,0],R[:,0,0])))
    az=np.diff(vel[:,2],prepend=0.)/.02
    height=mount[:,2]-(mount[32:48,2].mean() if n!='pivot_360' else mount[15:20,2].mean())
    if n=='double_oblique_curbs':
        margin=((feet[:,:,0]-5.8)*np.cos(np.deg2rad(35))-(feet[:,:,1]-6)*np.sin(np.deg2rad(35))).min(1)-.95-.165-.1129
    elif end is not None:margin=feet[:,:,0].min(1)-.1129-end
    else:margin=None
    if margin is not None:
        finished=np.flatnonzero(margin>0)
        start_i=np.searchsorted(p[:,0],.45)
        stop_i=min(len(p),finished[0]+35) if len(finished) else len(p)
        valid=margin[-1]>0 and abs(p[-1,1]-start[1])<1.1
    else:
        start_i,stop_i=0,550
        valid=abs(yaw[-1]-360)<3 and np.linalg.norm(p[:,:2]-start,axis=1).max()<.15
    j=slice(max(start_i,25),stop_i)
    def rms(v):return float(np.mean(v[j]**2)**.5)
    low=(p[:,2]-terrain.height_batch(p[:,:2])).min()
    valid=bool(valid and low>.3 and np.max(abs(R[:,2,:2]))<.5 and wb.min()>.45)
    result=dict(name=n,title=title,valid=valid,start=int(start_i),stop=int(stop_i),
        roll_peak=float(abs(roll[j]).max()),pitch_peak=float(abs(pitch[j]).max()),
        roll_rms=rms(roll),pitch_rms=rms(pitch),az_rms=rms(az),az_peak=float(abs(az[j]).max()),
        height_range_cm=float(100*np.ptp(height[j])),min_wb=float(wb.min()),min_height=float(low),
        final_x=float(p[-1,0]),dy=float(p[-1,1]-start[1]),final_yaw=float(yaw[-1]),
        margin=float(margin[-1]) if margin is not None else None)
    if n!='pivot_360' and scale!=1.:
        result['speed_scale']=scale
    np.savez_compressed(out/(n+'.npz'),qpos=qpos,p=p,mount=mount,roll=roll,pitch=pitch,yaw=yaw,az=az,
                        dz=height*100,wb=wb,speed=speed,cmd=cmd[1:],start=start)
    print(n,valid,'roll pitch azRMS azpk zrange wb x dy',*(round(result[k],3) for k in ('roll_peak','pitch_peak','az_rms','az_peak','height_range_cm','min_wb','final_x','dy')),flush=True)
    return result
if __name__=='__main__':
    out=Path(sys.argv[1])/'data'
    out.mkdir(exist_ok=True,parents=True)
    scale=float(sys.argv[2]) if len(sys.argv)>2 else 1.
    with Pool(6) as pool: results=pool.map(run,[(case,out,scale) for case in CASES])
    (out/'metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False))
