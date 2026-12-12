"""Single fixed-angle view, horizontal tracking only. No pose stabilization."""
from pathlib import Path
import math
import sys
import json
import subprocess
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
from tools import sim2sim_mujoco as sm
from .controller import V4
from .film import studio
from .backtest import CASES,setup

MAIN=(1920,860)
AQUA='#58FFE1'

def project(point,cam,w,h,fovy):
    diff=point-cam.pos
    scale=.5*h/math.tan(math.radians(fovy)*.5)/np.dot(diff,cam.forward)
    return (round(w*.5+np.dot(diff,np.cross(cam.forward,cam.up))*scale),
            round(h*.5-np.dot(diff,cam.up)*scale))

def shot(renderer,cam,env,point):
    renderer.update_scene(env.data,camera=cam)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=1
    img=Image.fromarray(renderer.render())
    cameras=renderer.scene.camera
    coords=[project(point,c,img.width,img.height,env.model.vis.global_.fovy) for c in cameras]
    x,y=np.mean(coords,axis=0).round().astype(int)
    dr=ImageDraw.Draw(img,'RGBA')
    for u in range(-112,112,20):
        if abs(u+6)>14:
            dr.line((x+u,y,x+u+12,y),fill=(12,27,37,180),width=4)
            dr.line((x+u,y,x+u+12,y),fill=(255,255,255,225),width=2)
    dr.ellipse((x-10,y-10,x+10,y+10),fill='#0F2732',outline='white',width=2)
    dr.ellipse((x-5,y-5,x+5,y+5),fill=AQUA)
    return img

def render(f,j,preview):
    case=CASES[j]
    name=case[0]
    metrics=json.loads((f/'data/metrics.json').read_text())[j]
    assert metrics['name']==name and metrics['valid']
    terrain,start,_=setup(case)
    env=sm.B2WMuJoCoEnv(V4(),terrain=terrain,mu=.9)
    original=env.model.geom_rgba.copy()
    m=studio(env)
    m.geom_rgba[:]=original
    m.vis.global_.offwidth=MAIN[0]
    m.vis.global_.offheight=MAIN[1]
    m.vis.quality.shadowsize=2048
    m.vis.map.shadowclip=.28
    z=np.load(f/'data'/(name+'.npz'))
    q=z['qpos'];p=z['p'];mount=z['mount']
    first,last=metrics['start'],metrics['stop']
    frames=range(first,last,2)
    look=gaussian_filter1d(p[:,:2],6,axis=0,mode='nearest')
    pivot=name=='pivot_360'
    if pivot:look[:]=start
    center=.445+(.5*(p[first:last,2].max()+p[first:last,2].min())-.55)
    a=mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m,a)
    az,el={
        'cross_wave':(114,-21),'high_threshold':(95,-12),'split_blocks':(124,-25),
        'trenches':(111,-20),'double_oblique_curbs':(124,-27),'camber':(106,-17),
        'stone':(118,-24),'washboard':(98,-14),'compound_waves_bumps':(93,-12),
        'asym_gravel':(120,-21),'gravel_ramp_9deg':(92,-11),'compound':(108,-15),
        'pivot_360':(117,-18)}[name]
    a.azimuth,a.elevation=az,el
    a.distance=2.95 if name=='gravel_ramp_9deg' else (2.54 if name=='compound' else 2.12)
    if not preview:
        proc=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x860','-r','25','-i','-','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','14','-pix_fmt','yuv420p',str(f/'side'/(name+'.mp4'))],stdin=subprocess.PIPE)
    with mj.Renderer(m,height=MAIN[1],width=MAIN[0]) as r1:
        for k,i in enumerate(frames):
            if preview and k not in [len(frames)//5,len(frames)//2,4*len(frames)//5]:continue
            a.lookat[:]=[look[i,0]+(.0 if pivot else .08),look[i,1],center]
            env.data.qpos[:]=q[i]
            m.light_pos[0]=a.lookat-m.light_dir[0]*3.8
            mj.mj_forward(m,env.data)
            frame=shot(r1,a,env,mount[i])
            if preview:frame.save(f/'side'/f'preview{j:02}_{k:03}.jpg',quality=95)
            else:proc.stdin.write(frame.tobytes())
    if not preview:
        proc.stdin.close();assert proc.wait()==0
    env.close()
    print(name,len(frames),flush=True)
if __name__=='__main__':
    for j in map(int,sys.argv[3:]):render(Path(sys.argv[1]),j,sys.argv[2]=='preview')
