"""Render stored MuJoCo poses. Scene styling and cameras do not affect simulation."""
import math
from pathlib import Path
import sys
import subprocess
import numpy as np
import mujoco as mj
from scipy.ndimage import gaussian_filter1d
from PIL import Image
from tools import sim2sim_mujoco as sm
from .controller import V4
from .scenes import scenes

W,H=1920,1080
# clip, start and end seconds, camera distance / azimuth / elevation
SHOTS=[
    ('flat_fwd_bwd',.0,12.8,(2.28,121,-19),(2.54,78,-24)),
    ('pivot_360',0,10.8,(2.42,124,-27),(2.42,124,-27)),
    ('slalom',.4,12.9,(3.25,88,-62),(3.25,88,-62)),
    ('route_90',0,13.8,(3.15,116,-49),(3.15,116,-49)),
    ('low_threshold',2.2,11.9,(2.45,126,-18),(2.37,100,-15)),
    ('high_threshold',2.2,12.8,(2.55,114,-16),(2.49,78,-15)),
    ('double_oblique_curbs',2.1,14.6,(3.08,132,-44),(2.76,121,-30)),
    ('discrete_bumps',2.0,14.5,(2.72,149,-29),(2.76,120,-32)),
    ('steps_updown',2.0,16.3,(2.60,111,-16),(2.86,71,-20)),
    ('gravel_ramp_9deg',1.5,17.3,(3.16,104,-15),(3.21,77,-16)),
    ('route_180',0,16.3,(3.08,103,-31),(3.08,103,-31)),
]
def studio(env):
    m=env.model
    m.vis.global_.offwidth=W
    m.vis.global_.offheight=H
    m.vis.global_.fovy=35
    m.vis.quality.offsamples=4
    m.vis.headlight.ambient[:]=[.29,.31,.34]
    m.vis.headlight.diffuse[:]=[.24,.25,.28]
    m.vis.headlight.specular[:]=.06
    m.light_ambient[:]=0
    m.light_diffuse[:]=[[.76,.735,.69],[.28,.34,.40]]
    m.light_dir[0]=np.array([-.48,.42,-.77])
    m.light_dir[1]=np.array([.68,-.42,-.60])
    m.vis.map.znear=.002
    m.vis.map.zfar=3.
    m.vis.map.shadowclip=.23
    m.vis.map.fogstart=.13
    m.vis.map.fogend=.52
    m.vis.rgba.fog[:]=[.125,.175,.218,1.]
    m.vis.rgba.haze[:]=[.125,.175,.218,1.]
    m.tex_data[:m.tex_adr[1]].reshape(-1,3)[:]=[32,45,56]
    t=env.terrain
    x,y=np.meshgrid(t.x_min+np.arange(t.nx)*t.res,t.y_min+np.arange(t.ny)*t.res)
    base=np.array([78,96,108])
    z=t.z
    tone=np.clip(z/.10,-1,1)
    rgb=base+tone.clip(0,1)[...,None]*[104,29,-42]+(-tone).clip(0,1)[...,None]*[-32,8,46]
    grid=np.minimum(abs(x-x.round()),abs(y-y.round()))
    rgb+=np.exp(-(grid/.021)**2)[...,None]*[23,26,28]
    iy,ix=np.gradient(z,t.res)
    rgb+=np.tanh(.9*ix+.42*iy)[...,None]*[18,17,15]
    m.tex_data[m.tex_adr[1]:]=np.flipud(np.clip(rgb,0,255).astype('uint8')).ravel()
    for j in range(m.ngeom):
        if m.geom_group[j]!=2:continue
        mesh=m.mesh(m.geom_dataid[j]).name
        if mesh.endswith('_wheel'):m.geom_rgba[j,:3]=[.075,.09,.11]
        if mesh.endswith('_hip') or mesh.endswith('_calf'):m.geom_rgba[j,:3]=[.32,.38,.43]
        if mesh.endswith('_protect'):m.geom_rgba[j,:3]=[.96,.46,.145]
        if mesh=='base_link':m.geom_rgba[j,:3]=[.48,.55,.60]
    return m

def view(env,d,name):
    pos=d['p'].copy()
    pos[:,:2]=gaussian_filter1d(pos[:,:2],7,axis=0,mode='nearest')
    pos[:,2]=gaussian_filter1d(pos[:,2],22,mode='nearest')-.18
    if name.startswith('pivot'):
        pos[:]=[*d['origin'],.38]
    elif name.startswith('route'):
        pos[:,:2]=gaussian_filter1d(pos[:,:2],18,axis=0,mode='nearest')
    elif name!='flat_fwd_bwd':
        pos[:,0]+=.21
    return pos

def wheel_marks(scene,env):
    # Non-colliding rotation indicators, attached to the measured wheel poses.
    for leg in ('FL','FR','RL','RR'):
        idx=env.model.geom(leg+'_wheel_collision').id
        A=env.data.geom_xmat[idx].reshape(3,3)
        normal=A[:,2]*(-1 if leg[1]=='L' else 1)
        center=env.data.geom_xpos[idx]+.026*normal
        for radius,depth,offset,color in [(.075,.001,0,[.20,.245,.29,1]),(.067,.001,.001,[.105,.135,.155,1]),(.022,.001,.002,[.50,.55,.59,1])]:
            mj.mjv_initGeom(scene.geoms[scene.ngeom],mj.mjtGeom.mjGEOM_CYLINDER,np.array([radius,depth,0.]),center+offset*normal,A.ravel(),np.array(color,np.float32))
            scene.ngeom+=1
        mj.mjv_initGeom(scene.geoms[scene.ngeom],mj.mjtGeom.mjGEOM_BOX,np.array([.016,.005,.001]),center+.051*A[:,0]+.003*normal,A.ravel(),np.array([1,.56,.18,1],np.float32))
        scene.ngeom+=1

def render(folder,j,preview=False):
    name,start,end,ca,cb=SHOTS[j]
    suite=scenes()[name][0]
    z=np.load(folder/'main'/(name+'.npz'))
    d={k:z[k] for k in z.files}
    env=sm.B2WMuJoCoEnv(V4(),terrain=sm.build_terrain_numpy(suite))
    m=studio(env)
    cam=mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m,cam)
    look=view(env,d,name)
    frames=range(round(start*25)*2,min(len(look),round(end*25)*2),2)
    dst=folder/'movie'
    if not preview:
        writer=subprocess.Popen(['ffmpeg','-nostdin','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','25','-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','14','-pix_fmt','yuv420p',str(dst/(name+'.mp4'))],stdin=subprocess.PIPE)
    with mj.Renderer(m,height=H,width=W) as renderer:
        for k,i in enumerate(frames):
            if preview and k not in [len(frames)//5,len(frames)//2,4*len(frames)//5]:continue
            env.data.qpos[:]=d['qpos'][i]
            m.light_pos[0]=look[i]-m.light_dir[0]*4.2
            mj.mj_forward(m,env.data)
            r=.5-.5*math.cos(math.pi*k/len(frames))
            cam.distance,cam.azimuth,cam.elevation=(1-r)*np.array(ca)+r*np.array(cb)
            cam.lookat[:]=look[i]
            renderer.update_scene(env.data,camera=cam)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=1
            wheel_marks(renderer.scene,env)
            rgb=renderer.render()
            if preview:
                Image.fromarray(rgb).resize((800,450)).save(dst/f'{j:02}_{k:03}.jpg',quality=93)
            else:writer.stdin.write(rgb.tobytes())
    env.close()
    if not preview:
        writer.stdin.close()
        assert writer.wait()==0
    print(name,len(frames),flush=True)

if __name__=='__main__':
    for j in map(int,sys.argv[3:]):render(Path(sys.argv[1]),j,sys.argv[2]=='preview')
