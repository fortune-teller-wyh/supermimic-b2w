"""Render the recorded motion at 1x with a plan-view track and synchronized measurements."""
import json,sys,subprocess,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import mujoco as mj
from b2w_v4.backfilm import shot
from b2w_v4.present import txt,writer,finish,WHITE,MUTED,GREEN,GOLD,INK
from b2w_v4.controller import V4
from tools.sim2sim_mujoco import B2WMuJoCoEnv
from .sweep import reference

CASES=[0,.05,.1,-.1,.15,-.2,.3,-.4,.5,-.75,1.,1.25,1.25,None]
BLUE='#86C9FF'
DARK='#0B1B29'
GRID='#263F50'
W,H=1272,724

def title(j):
    k=CASES[j]
    if k is None:return '原地左转 360°'
    if not k:return '直线基准'
    return ('左转' if k>0 else '右转')+f'   R = {1/abs(k):g} m' if 1/abs(k) in (20,10,5,2.5,2,1,.8) else ('左转' if k>0 else '右转')+f'   R ≈ {1/abs(k):.2f} m'

def style(m):
    m.vis.global_.offwidth=W
    m.vis.global_.offheight=H
    m.vis.global_.fovy=35
    m.vis.quality.offsamples=4
    m.vis.quality.shadowsize=2048
    m.vis.map.shadowclip=.26
    m.vis.headlight.ambient[:]=.31
    m.vis.headlight.diffuse[:]=.28
    m.vis.headlight.specular[:]=.06
    m.light_ambient[:]=0
    m.light_diffuse[:]=[[.76,.735,.69],[.28,.34,.40]]
    m.light_dir[0]=[-.48,.42,-.77]
    m.light_dir[1]=[.68,-.42,-.60]
    m.vis.map.znear=.01
    m.mat_reflectance[:]=0
    m.vis.map.zfar=3.
    m.vis.map.fogstart=.13
    m.vis.map.fogend=.52
    m.vis.rgba.fog[:]=[.125,.175,.218,1.]
    m.tex_data[:m.tex_adr[1]].reshape(-1,3)[:]=[32,45,56]
    m.mat_texrepeat[:]=[.5,.5]
    tex=m.tex_data[m.tex_adr[1]:].reshape(512,512,3)
    tex[:]=[76,95,111]
    tex[::256]=[122,147,166];tex[:,::256]=[122,147,166]
    tex[1::256]=[108,130,151];tex[:,1::256]=[108,130,151]
    for r in (0,256):
        for c in (0,256):
            for i in range(-9,10):
                tex[(r+i)%512,c]=[198,215,230];tex[r,(c+i)%512]=[198,215,230]

def render(folder,j,preview):
    k=CASES[j];pivot=k is None
    src=folder/('reduced' if j==12 else 'main')
    name='pivot' if pivot else f'roll_{k:+.2f}'
    meta=next(x for x in json.loads((src/'metrics.json').read_text()) if x['name']==name)
    z=dict(np.load(src/(name+'.npz')))
    p=z['p'];R=z['R'];m=z['m']
    yaw=np.unwrap(np.arctan2(R[:,1,0],R[:,0,0]))
    speed=np.linalg.norm(z['v'][:,:2],axis=1)
    roll=np.degrees(np.arctan2(R[:,2,1],R[:,2,2]))
    acc=np.diff(z['vm'][:,2],prepend=0)*50
    jerk=np.diff(acc,prepend=0)*50
    first=0 if pivot else 99
    end=550 if pivot else 499
    frames=range(first,end,2)
    start=24 if pivot else first
    back=1000*(m[:,2]-m[start,2])
    ref=reference(z)
    base=Image.new('RGB',(1920,1080),INK);d=ImageDraw.Draw(base)
    d.rectangle((0,0,1919,109),fill=DARK)
    txt(d,(42,54),f'{j+1:02} / {len(CASES)}',28,GREEN,True,num=True)
    txt(d,(211,52),title(j),44,WHITE,True)
    tag='对角支撑' if pivot else ('降速复测' if j==12 else ('急弯测试' if j==11 else '差速行驶'))
    txt(d,(1230,55),tag,30,GOLD if j in (11,12) else GREEN,True,'rm')
    if not pivot:
        txt(d,(700,55),"目标曲率",29,MUTED)
        txt(d,(835,55),f"{abs(k):.2f} m⁻¹",29,MUTED,num=True)
    txt(d,(1874,53),'B2-W    /    V4.1      ·      MuJoCo   1×',27,WHITE,True,'rm',True)
    d.rectangle((W,110,1919,833),fill='#102536')
    txt(d,(1312,155),'俯视轨迹' if not pivot else '转动中心偏移',32,WHITE,True)
    if not pivot:
        d.line((1548,157,1585,157),fill=GOLD,width=4);txt(d,(1596,154),'目标',24,GOLD)
        d.line((1704,157,1741,157),fill=GREEN,width=5);txt(d,(1752,154),'实测',24,GREEN)
    else:txt(d,(1875,155),'位移放大显示',23,MUTED,False,'rm')
    a,b,c,e=1310,206,1880,585
    d.rounded_rectangle((a,b,c,e),14,fill=DARK)
    cloud=np.vstack((p[first:end,:2],ref[first:end])) if not pivot else np.array([[-.026,-.02],[.026,.02]])
    center=(cloud.min(0)+cloud.max(0))*.5
    scale=min(500/max(.001,np.ptp(cloud[:,0])),310/max(.001,np.ptp(cloud[:,1])))
    def pix(xy):return ((xy-center)*[scale,-scale]+[(a+c)/2,(b+e)/2]).round().astype(int)
    grid=.01 if pivot else (1 if scale<140 else .5)
    ox,oy=pix(np.zeros(2))
    for side,origin,lo,hi in [(0,ox,a,c),(1,oy,b,e)]:
        for q in range(-30,31):
            t=round(origin+q*grid*scale)
            if lo+6<t<hi-6:d.line((t,b+6,t,e-6) if side==0 else (a+6,t,c-6,t),fill=GRID,width=1)
    track=list(map(tuple,pix(p[:,:2])))
    if not pivot:
        target=list(map(tuple,pix(ref)))
        for t in range(first,end-1,10):d.line(target[t:min(t+7,end)],fill=GOLD,width=6)
    d.ellipse((ox-6,oy-6,ox+6,oy+6),fill=GOLD) if pivot else None
    txt(d,(1320,611),'每格 1 cm' if pivot else f'每格 {grid:g} m',20,MUTED)
    txt(d,(1878,612),'机身中心' if pivot else '入弯点对齐',21,MUTED,False,'rm')
    d.line((1311,642,1878,642),fill='#365365',width=2)
    if pivot:
        names=['累计转角','最大偏移']
        summary=f"{meta['drift']*100:.2f} cm"
    else:
        names=['当前速度','稳态曲率']
        summary=f"{abs(meta['curvature']):.3f} m⁻¹"
    for x,t in zip((1312,1616),names):txt(d,(x,691),t,26,MUTED)
    txt(d,(1616,761),summary,37,GOLD if j==11 else GREEN,True,num=True)
    d.line((0,834,1919,834),fill='#345063',width=2)
    charts=[]
    for col,(label,data,metric,unit,color,lim) in enumerate([
        ('背部升降 · 峰峰值',back,'height_mm','mm',GREEN,40),
        ('横滚角 · 绝对峰值',roll,'roll','°',BLUE,1.2),
        ('垂直 jerk · 均方根',jerk,'jrms','m/s³',GOLD,120 if pivot else 60)]):
        x=640*col
        if col:d.line((x,863,x,1040),fill='#314C5F',width=2)
        txt(d,(x+36,888),label,26,WHITE,True)
        txt(d,(x+602,887),f"{meta[metric]:.2f} {unit}",33,color,True,'rm',True)
        bound=max(lim,math.ceil(abs(data[start:end]).max()))
        if col==2:
            bound=next(b for b in (1,5,10,20,40,60,80,120,200) if b>=abs(data[start:end]).max())
        left,right=x+91,x+602
        for val,y in [(bound,937),(0,986),(-bound,1035)]:
            d.line((left,y,right,y),fill='#476073' if not val else GRID,width=1)
            txt(d,(x+76,y),f'{val:g}',18,MUTED,False,'rm',True)
        pts=list(map(tuple,np.column_stack((np.linspace(left,right,end-first),986-49*data[first:end]/bound)).round().astype(int)))
        pts[:start-first]=[pts[start-first]]*(start-first)
        d.line(pts[start-first:],fill='#40596A',width=3)
        charts.append((pts,color))
    env=B2WMuJoCoEnv(V4());model=env.model;style(model)
    cam=mj.MjvCamera();mj.mjv_defaultFreeCamera(model,cam)
    cam.distance=2.35;cam.elevation=-19
    if not preview:w=writer(folder/f'part{j:02}.mp4')
    with mj.Renderer(model,height=H,width=W) as renderer:
        for count,i in enumerate(frames):
            if preview and count!=len(frames)//2:continue
            cam.azimuth=115 if pivot else 110+math.degrees(yaw[i])
            cam.lookat[:]=[0,0,.44] if pivot else [*p[i,:2],.44]
            model.light_pos[0]=cam.lookat-model.light_dir[0]*3.8
            env.data.qpos[:]=z['qpos'][i]
            mj.mj_forward(model,env.data)
            im=base.copy()
            im.paste(shot(renderer,cam,env,m[i]),(0,110))
            d=ImageDraw.Draw(im)
            if i>first:d.line(track[first:i+1],fill=GREEN,width=4)
            x,y=track[i]
            d.ellipse((x-8,y-8,x+8,y+8),fill=GREEN,outline=WHITE,width=2)
            d.line((x,y,x+21*np.cos(yaw[i]),y-21*np.sin(yaw[i])),fill=WHITE,width=3)
            live=f'{math.degrees(yaw[i]):.1f}°' if pivot else f'{speed[i]:.2f} m/s'
            txt(d,(1312,761),live,37,WHITE,True,num=True)
            if i>=start:
                for pts,col in charts:
                    d.line(pts[start-first:i-first+1],fill=col,width=3)
                    x,y=pts[i-first];d.ellipse((x-5,y-5,x+5,y+5),fill=col)
            for n in range(len(CASES)):
                lo=int(n*1920/len(CASES)); hi=int((n+1)*1920/len(CASES))-4
                d.rectangle((lo,1073,hi,1079),fill=GREEN if n<j else '#2A4152')
                if n==j:d.rectangle((lo,1073,lo+int((hi-lo)*(count+1)/len(frames)),1079),fill=GOLD)
            if preview:im.resize((1280,720)).save(folder/f'preview{j:02}.jpg',quality=94)
            else:w.stdin.write(im.tobytes())
    if not preview:finish(w)
    env.close()
    print(j,name,len(frames),flush=True)

if __name__=='__main__':
    for j in map(int,sys.argv[3:]):render(Path(sys.argv[1]),j,sys.argv[2]=='preview')
