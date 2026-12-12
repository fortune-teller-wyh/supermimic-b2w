"""Chinese meeting film. Plot samples are aligned to the actual 50 Hz physics trace."""
import functools
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .film import SHOTS,W,H
from .verify import verify

WHITE='#F5FAFC'; MUTED='#B2C4D0'; GREEN='#64E4CD'; INK='#0D1D2B'; GOLD='#FFAA55'
LABELS=[
 ('平地往返','前进、制动与倒车，观察左右轮对齐'),
 ('原地旋转','左转一圈，观察转动中心是否稳定'),
 ('连续 S 弯','行驶中左右转向，再回正车身'),
 ('直角转弯','前进、停车、左转 90°，再向前行驶'),
 ('连续低门槛','三道门槛高度依次为 5、5.5 和 6 cm'),
 ('双高门槛','两道门槛均高 14 cm，顶宽 30 cm'),
 ('斜交路缘','两组路缘交替倾斜 35°'),
 ('交错凸包','左右轮交替越过最高 8.5 cm 的凸包'),
 ('多级平台','依次通过 6、9 和 7.5 cm 高的平台'),
 ('碎石坡道','沿 9° 坡面驶上平台，再下坡回到平地'),
 ('掉头返回','原地转过 180°，沿来路返回起点')]
@functools.lru_cache(None)
def font(size,b=False,num=False):
    if num:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if b else '')+'.ttf',size)
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',size,index=2)
def txt(d,xy,s,size,col=WHITE,b=False,anchor='lm',num=False):
    d.text(xy,s,font=font(size,b,num),fill=col,anchor=anchor)
def fade(img,alpha):
    over=Image.new('RGB',img.size,INK)
    mask=Image.fromarray(np.broadcast_to(np.uint8(255*np.clip(alpha,0,1)),(img.height,img.width)))
    img.paste(over,mask=mask)
def intro(f,k):
    im=Image.open(f/'movie'/f'cover{k:02}.jpg').convert('RGB')
    fade(im,np.interp(np.arange(W),[0,570,1180,1919],[.98,.90,.09,0]))
    d=ImageDraw.Draw(im)
    d.rectangle((102,194,176,202),fill=GREEN)
    txt(d,(103,250),'WHEELED QUADRUPED   /   SIMULATION',27,GREEN,True,num=True)
    txt(d,(93,418),'B2-W',154,WHITE,True,num=True)
    txt(d,(608,433),'V4',96,GOLD,True,num=True)
    txt(d,(102,584),'轮腿协同运动测试',74,WHITE,True)
    txt(d,(106,699),'平地行驶    /    原地转向    /    复杂地形',35,MUTED)
    txt(d,(105,914),'MuJoCo    ·    闭环仿真    ·    原速回放',29,WHITE)
    return im
def summary(f,main,stress):
    im=Image.open(f/'movie'/'cover35.jpg').convert('RGB')
    fade(im,np.interp(np.arange(W),[0,900,1920],[.995,.94,.72]))
    d=ImageDraw.Draw(im)
    txt(d,(100,110),'B2-W   /   V4                                      MUJOCO',29,GREEN,True,num=True)
    txt(d,(95,237),'仿真测试结果',74,WHITE,True)
    txt(d,(100,341),'16 个场景分别测试常规地面和低摩擦地面，低摩擦组同时加入扫描噪声。',35,MUTED)
    rows=list(main.values())+list(stress.values())
    items=[('{0} / {0}'.format(len(rows)),'通过场景检查','两档工况合计'),
           (f"{min(m['min_wheelbase_m'] for m in rows)*100:.1f} cm",'最小单侧轴距','全部场景'),
           (f"{max(m.get('turn_error_deg',0) for m in rows):.2f}°",'最大转向终点误差','原地转向段')]
    for i,(s,label,sub) in enumerate(items):
        x=100+i*590
        d.rectangle((x,470,x+506,473),fill=GREEN if i==0 else '#526979')
        txt(d,(x,578),s,78,WHITE,True,num=True)
        txt(d,(x,694),label,40,GREEN,True)
        txt(d,(x,771),sub,30,MUTED)
    txt(d,(100,955),'仅覆盖上述仿真工况，尚未进行实机验证。',30,MUTED)
    return im

class Hud:
    def __init__(self,f,j):
        name,start,end,*_=SHOTS[j]
        self.j=j
        self.name=name
        with np.load(f/'main'/(name+'.npz')) as z:
            self.z={k:z[k] for k in z.files}
        self.first=round(start*25)*2
        self.count=len(range(self.first,min(len(self.z['p']),round(end*25)*2),2))
        self.title=Image.new('RGBA',(W,205),(0,0,0,0))
        a=np.interp(np.arange(205),[0,55,137,204],[208,191,116,0])
        self.title.paste((9,22,35,255),(0,0,W,205))
        self.title.putalpha(Image.fromarray(np.tile(a.astype('uint8')[:,None],(1,W))))
        d=ImageDraw.Draw(self.title)
        d.rectangle((70,52,76,148),fill=GREEN)
        txt(d,(100,74),LABELS[j][0],50,WHITE,True)
        txt(d,(101,132),LABELS[j][1],29,WHITE)
        txt(d,(1848,65),'B2-W   /   V4',33,WHITE,True,'rm',True)
        txt(d,(1848,119),'MuJoCo    ·    1×',26,GREEN,True,'rm')
        self.path=self.z['p'][:,:2]-self.z['origin']
        self.yaw=self.z['yaw']
        self.ref=np.degrees(np.cumsum(self.z['cmd'][:,2],dtype=float)*.02)
        self.pathlen=np.cumsum(np.linalg.norm(np.diff(self.path,axis=0,prepend=[[0.,0.]]),axis=1))
        self.drift=np.linalg.norm(self.path,axis=1)*100
        self.phase=self.z['interval']
        self.base=Image.new('RGB',(W,151),INK)
        d=ImageDraw.Draw(self.base)
        for x in (368,700,1027):
            d.line((x,30,x,113),fill='#354956',width=2)
        if j in (2,3,10):
            self.text='运动轨迹'
            x,y=self.path.T
            scale=min(510/max(np.ptp(x),.01),94/max(np.ptp(y),.01))
            self.points=np.stack([1549+(x-(x.min()+x.max())/2)*scale,72-(y-(y.min()+y.max())/2)*scale],1)
        else:
            if j==1:self.text='累计转角';signal=self.yaw
            elif j==0:self.text='前向速度';signal=self.z['speed']
            else:self.text='机身高度';signal=self.z['p'][:,2]
            signal=signal[self.first:self.first+2*self.count]
            self.points=np.stack([np.linspace(1265,1839,len(signal)),115-(signal-signal.min())/max(np.ptp(signal),.01)*85],1)
        self.points=[tuple(x) for x in self.points.round().astype(int)]
        txt(d,(1085,70),self.text,29,MUTED)
        d.line(self.points,fill='#405765',width=4,joint='curve')
        for k in range(len(SHOTS)):
            x=round(k*W/len(SHOTS))
            d.rectangle((x,143,round((k+1)*W/len(SHOTS))-5,150),fill=GREEN if k<j else '#374E5E')

    def overlay(self,im,k):
        i=self.first+2*k
        z=self.z
        im.paste(self.title,(0,0),self.title)
        bar=self.base.copy()
        d=ImageDraw.Draw(bar)
        if self.j==0:
            err=1000*abs(z['bx'][i,::2]-z['bx'][i,1::2])
            metrics=[('前向速度',f"{z['speed'][i]:+.2f} m/s"),('前轮错位',f'{err[0]:.1f} mm'),('后轮错位',f'{err[1]:.1f} mm')]
        elif self.j==1:
            metrics=[('目标转角',f'{self.ref[i]:.1f}°'),('实际转角',f'{self.yaw[i]:.1f}°'),('中心偏移',f'{self.drift[i]:.1f} cm')]
        elif self.j in (2,3,10):
            metrics=[('前向速度',f"{z['speed'][i]:+.2f} m/s"),('相对航向',f'{self.yaw[i]:+.1f}°'),('行程',f'{self.pathlen[i]:.2f} m')]
        else:
            metrics=[('前向速度',f"{z['speed'][i]:.2f} m/s"),('较短侧轴距',f"{100*z['wb'][i].min():.1f} cm"),('机身倾角',f"{z['tilt'][i]:.1f}°")]
        for x,(label,value) in zip((74,424,755),metrics):
            txt(d,(x,40),label,26,MUTED)
            txt(d,(x-2,93),value,42,WHITE,True,num=True)
        idx=i if self.j in (2,3,10) else 2*k
        if idx:d.line(self.points[:idx+1],fill=GREEN,width=5,joint='curve')
        x,y=self.points[idx]
        d.ellipse((x-8,y-8,x+8,y+8),fill=GOLD)
        begin=round(self.j*W/len(SHOTS))
        d.rectangle((begin,143,begin+round((W/len(SHOTS)-5)*(k+1)/self.count),150),fill=GOLD)
        im.paste(bar,(0,H-bar.height))
        return im

def writer(path):
    return subprocess.Popen(['ffmpeg','-nostdin','-y','-loglevel','error','-f','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r','25','-i','-','-an','-c:v','libx264','-threads','5','-pix_fmt','yuv420p','-preset','fast','-crf','17','-g','50','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
def finish(w):
    w.stdin.close()
    assert w.wait()==0
def compose(f,j,preview):
    movie=f/'movie'
    if j==-1:
        last=summary(f,verify(f/'main'),verify(f/'stress'))
        if preview:
            intro(f,42).resize((960,540)).save(f/'title.jpg',quality=94)
            last.resize((960,540)).save(f/'end.jpg',quality=94)
            return
        w=writer(movie/'intro.mp4')
        for k in range(90):w.stdin.write(intro(f,k).tobytes())
        finish(w)
        w=writer(movie/'end.mp4')
        pix=last.tobytes()
        for _ in range(150):w.stdin.write(pix)
        finish(w)
        return
    hud=Hud(f,j)
    cmd=['ffmpeg','-nostdin','-loglevel','error','-threads','2']
    if preview:cmd+=['-ss',str((hud.count//2)/25)]
    cmd+=['-i',str(movie/(hud.name+'.mp4'))]
    if preview:cmd+=['-frames:v','1']
    reader=subprocess.Popen(cmd+['-f','rawvideo','-pix_fmt','rgb24','-threads','1','-'],stdout=subprocess.PIPE)
    if not preview:w=writer(movie/f'scene{j:02}.mp4')
    for k in ([hud.count//2] if preview else range(hud.count)):
        frame=reader.stdout.read(W*H*3)
        im=hud.overlay(Image.frombytes('RGB',(W,H),frame),k)
        if preview:im.resize((960,540)).save(f/f's{j}.jpg',quality=93)
        else:w.stdin.write(im.tobytes())
    assert not reader.stdout.read() and reader.wait()==0
    if not preview:finish(w)
    print(j,hud.name,hud.count,flush=True)
if __name__=='__main__':
    for j in map(int,sys.argv[3:]):compose(Path(sys.argv[1]),j,sys.argv[2]=='preview')
