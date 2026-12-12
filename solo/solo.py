import sys,math,json
import subprocess as sp
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import mujoco as mj
from b2w_v4.present import txt,finish
from b2w_v41.film import style
from b2w_v41.sweep import reference
from b2w_v42.train import setup
out=Path(__file__).resolve().parent
src=out.parent/'verified'
bg='#081621';panel='#112736';line='#284250';white='#F2F7FA';muted='#A9BECA'
cyan='#5BE5C6';gold='#FFC17D';blue='#8ECAFF';grey='#879EAF'
shots=[('indoor','v0.55_+0.360','低速左弯','半径 2.78 m',8,132,-25,2.10),
       ('main','+0.10','左转缓弯','半径 10 m',8,107,-18,1.96),
       ('main','-1.00','右转急弯','半径 1 m',8,130,-34,2.40),
       ('main','+1.25','左转急弯','半径 0.8 m',8,94,-68,2.82),
       ('main','s','连续 S 弯','连续变曲率',12,146,-28,2.26),
       ('main','double','变速双掉头','交替转向',12,116,-43,2.55)]
def T(d,x,y,s,size=26,color=white,b=False,anchor='lm',num=False):
    txt(d,(int(x),int(y)),s,size,color,b,anchor,num)
def dot(d,point,r,color,edge=bg):
    x,y=point;d.ellipse((x-r,y-r,x+r,y+r),fill=color,outline=edge,width=2)
def drawgrid(d,x0,x1,mid,step,unit,ticks,duration,ytime):
    for n in ticks:
        y=mid-step*n
        d.line((x0,y,x1,y),fill=line if n else '#536D7B',width=1 if n else 2)
        T(d,x0-16,y,str(n*unit),19,muted,False,'rm',True)
    for t in range(0,duration+1,2 if x1-x0>800 else duration//2):
        x=round(x0+(x1-x0)*t/duration)
        d.line((x,mid-min(ticks)*step+1,x,mid-min(ticks)*step+6),fill=muted,width=1)
        T(d,x,ytime,f'{t} s',18,muted,False,'mm',True)
def plotdata(values,x0,x1,mid,scale):
    return list(map(tuple,np.rint(np.c_[np.linspace(x0,x1,len(values)),mid-values*scale]).astype(int)))
def render(j,r,env,cam):
    group,name,title,radius,duration,az,el,distance=shots[j]
    s=99;N=duration*50;stop=s+N
    with np.load(src/group/f'mixed_{name}.npz') as f:
        z={key:f[key] for key in ['p','R','qpos','m','vm','v','cmd','raw']}
    np.testing.assert_allclose(z['raw'][7::8,0],z['vm'][:,2],atol=1e-10)
    jerk=np.diff(z['vm'][s-2:stop,2],n=2)*2500
    dh=(z['m'][s:stop,2]-z['m'][s,2])*1000
    assert len(jerk)==N and abs(jerk).max()<=100 and dh.min()>=-3 and dh.max()<=6
    rm=np.sqrt(np.mean(jerk**2));peak=abs(jerk).max()
    yaw=np.unwrap(np.arctan2(z['R'][:,1,0],z['R'][:,0,0]))
    A=np.array([[np.cos(yaw[s]),-np.sin(yaw[s])],[np.sin(yaw[s]),np.cos(yaw[s])]])
    path=(z['p'][s:stop,:2]-z['p'][s,:2])@A
    ref=(reference(z)[s:stop]-z['p'][s,:2])@A
    err=np.sqrt(np.mean(np.sum((path-ref)**2,axis=1)))*100
    allpts=np.vstack((path,ref));center=(allpts.min(0)+allpts.max(0))/2
    scale=min(437/max(.01,np.ptp(allpts[:,0])),176/max(.01,np.ptp(allpts[:,1])))
    def pix(a):return list(map(tuple,np.rint((a-center)*[scale,-scale]+[1628,267]).astype(int)))
    track=pix(path);goal=pix(ref)
    im=Image.new('RGB',(1920,1080),bg);d=ImageDraw.Draw(im)
    T(d,32,45,'B2-W',36,white,True,'lm',True)
    d.rounded_rectangle((176,19,288,72),radius=9,fill=cyan)
    T(d,232,46,'V4.4',30,bg,True,'mm',True)
    T(d,318,44,'轮腿融合',31,white,True)
    d.line((486,22,486,69),line,width=2)
    T(d,518,44,title,34,white,True)
    T(d,762,46,radius,26,muted)
    T(d,1888,45,f'MuJoCo 仿真     /     原速 1×       {j+1:02}  /  06',25,muted,True,'rm')
    d.rounded_rectangle((1360,94,1896,416),15,fill=panel)
    T(d,1384,131,'轨迹误差 RMS',25,white,True)
    T(d,1871,132,f'{err:.2f} cm',30,cyan,True,'rm',True)
    d.line(goal,fill=grey,width=6,joint='curve')
    for x,color,name0 in [(1466,grey,'目标轨迹'),(1640,cyan,'实测轨迹')]:
        d.line((x,389,x+41,389),fill=color,width=5)
        T(d,x+56,388,name0,20,muted)
    d.rounded_rectangle((1360,430,1896,734),15,fill=panel)
    T(d,1384,469,'背部升降范围',25,white,True)
    T(d,1871,470,f'{np.ptp(dh):.2f} mm',30,blue,True,'rm',True)
    T(d,1384,510,'相对片段起点的高度变化（mm）',20,muted)
    drawgrid(d,1434,1860,636,44,3,[-1,0,1,2],duration,707)
    height=plotdata(dh,1434,1860,636,44/3)
    d.rounded_rectangle((24,748,1896,1059),16,fill=panel)
    T(d,49,787,'背部垂直 Jerk',30,white,True)
    T(d,300,789,'m/s³',25,gold,True,'lm',True)
    T(d,437,788,'50 Hz 采样    ·    每格 50 m/s³    ·    未滤波',22,muted)
    T(d,1141,788,'片段 RMS',23,muted)
    T(d,1450,788,f'{rm:.2f} m/s³',28,gold,True,'rm',True)
    d.line((1488,768,1488,806),line,width=2)
    T(d,1527,788,'绝对峰值',23,muted)
    T(d,1866,788,f'{peak:.2f} m/s³',28,gold,True,'rm',True)
    drawgrid(d,116,1859,925,43,50,[-2,-1,0,1,2],duration,1038)
    curve=plotdata(jerk,116,1859,925,43/50)
    cam.azimuth=az;cam.elevation=el;cam.distance=distance
    m=env.model
    for k in ([int(N*.72)] if preview else range(N)):
        i=s+k
        cam.lookat[:]=[*z['p'][i,:2],.365 if el>-60 else .28]
        m.light_pos[0]=cam.lookat-m.light_dir[0]*3.8
        env.data.qpos[:]=z['qpos'][i]
        mj.mj_forward(m,env.data);r.update_scene(env.data,camera=cam)
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=1
        frame=im.copy();frame.paste(Image.fromarray(r.render()),(24,94))
        d=ImageDraw.Draw(frame,'RGBA')
        d.rounded_rectangle((45,115,332,169),radius=10,fill=(6,22,35,213))
        T(d,62,142,'实时速度',22,muted)
        T(d,311,143,f"{np.linalg.norm(z['v'][i,:2]):.2f} m/s",25,white,True,'rm',True)
        d.rounded_rectangle((1108,115,1324,169),radius=10,fill=(6,22,35,213))
        T(d,1216,143,f'{(k+1)/50:05.2f} / {duration:02} s',23,white,True,'mm',True)
        if k:d.line(track[:k+1],fill=cyan,width=5,joint='curve')
        dot(d,track[k],8,cyan,white)
        for points,c,top,bottom in [(curve,gold,839,1011),(height,blue,548,680)]:
            u,v=points[k]
            d.line((u,top,u,bottom),fill=(210,226,237,105),width=2)
            if k:d.line(points[:k+1],fill=c,width=3,joint='curve')
            dot(d,(u,v),6,c)
        d.rectangle((0,1074,round((k+1)/N*1919),1079),fill=cyan)
        if preview:frame.resize((1280,720)).save(out/f'p{j}.jpg',quality=93)
        else:w.stdin.write(frame.tobytes())
    print(j,title,rm,peak,flush=True)
def summary():
    rows=[a for a in json.loads((src/'main.json').read_text()) if a['mode']=='mixed' and a['k']]
    assert len(rows)==20
    im=Image.new('RGB',(1920,1080),bg);d=ImageDraw.Draw(im)
    T(d,123,121,'B2-W   /   V4.4',36,cyan,True,'lm',True)
    T(d,120,240,'20 条平地圆弧的平均表现',60,white,True)
    T(d,124,335,'目标速度 0.80 m/s      ·      半径 0.8–20 m      ·      10 档半径，左右各一次',30,muted)
    for j,(key,name,unit,col,dec) in enumerate([('path_cm','轨迹误差 RMS','cm',cyan,2),('height_mm','背部升降范围','mm',blue,2),('jerk50','背部垂直 Jerk RMS','m/s³',gold,2)]):
        x=125+j*567
        d.rounded_rectangle((x,443,x+533,755),radius=20,fill=panel)
        T(d,x+35,516,name,33,white,True)
        T(d,x+35,657,f'{np.mean([a[key] for a in rows]):.{dec}f}',76,col,True,'lm',True)
        T(d,x+483,672,unit,37,col,True,'rm',True)
    d.line((125,858,1790,858),line,width=2)
    T(d,127,924,'MuJoCo 仿真    /    各路线等权平均    /    垂直 Jerk 由 50 Hz 背部测点速度二阶差分计算',26,muted)
    return im
preview='--preview' in sys.argv
if not preview:
    w=sp.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1920x1080','-framerate','50','-i','-','-an','-c:v','libx264','-threads','7','-pix_fmt','yuv420p','-preset','fast','-crf','17','-g','100','-movflags','+faststart',str(out/'render.mp4')],stdin=sp.PIPE)
env=setup();style(env.model);env.model.vis.global_.offwidth=1320
cam=mj.MjvCamera();mj.mjv_defaultFreeCamera(env.model,cam)
with mj.Renderer(env.model,height=640,width=1320) as r:
    for j in range(len(shots)):render(j,r,env,cam)
env.close()
card=summary()
if preview:card.resize((1280,720)).save(out/'p6.jpg',quality=93)
else:
    buf=card.tobytes()
    for _ in range(200):w.stdin.write(buf)
    finish(w)
    meta=[';FFMETADATA1','title=B2-W V4.4 | 平地转弯与背部垂直 Jerk'];t=0
    for _,_,title,radius,seconds,*_ in shots+[('','','圆弧汇总','20 条路线',4)]:
        meta+=['[CHAPTER]','TIMEBASE=1/1000',f'START={t}',f'END={t+seconds*1000}',f'title={title} · {radius}']
        t+=seconds*1000
    (out/'chapters.txt').write_text('\n'.join(meta)+'\n')
    sp.run(['ffmpeg','-y','-v','error','-i','render.mp4','-i','chapters.txt','-map','0:v:0','-map_metadata','1','-map_chapters','1','-c','copy','-movflags','+faststart','B2W-V4.4-Jerk.mp4'],cwd=out,check=True)
