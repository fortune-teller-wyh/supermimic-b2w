"""Screen-space annotations and full-rate synchronized charts for the side-view study."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .backtest import CASES
from .present import txt,writer,finish,WHITE,MUTED,INK,GREEN,GOLD

EXCERPTS={0:55,1:12,2:63,3:125,5:102,7:145,11:64,12:0}

EXCERPTS_130={0:24,1:31,2:39,3:33,5:32,7:77,11:54,12:0}

class Overlay:
    def __init__(self,f,j,short=False):
        self.name,title,subtitle,*_=CASES[j]
        meta=json.loads((f/'data/metrics.json').read_text())[j]
        start,stop=meta['start'],meta['stop']
        with np.load(f/'data'/(self.name+'.npz')) as z:
            self.data={k:z[k][start:stop] for k in ('roll','pitch','dz','az','yaw','speed')}
        scale=meta.get('speed_scale',1.)
        excerpts=EXCERPTS_130 if scale==1.3 else EXCERPTS
        self.frame_offset=excerpts[j] if short else 0
        chapters=len(EXCERPTS) if short else len(CASES)
        self.count=len(range(start,stop,2))
        if short and j!=12:
            assert self.count>=175
            self.frame_offset=min(self.frame_offset,self.count-175)
            self.count=175
        if short:j=list(EXCERPTS).index(j)
        self.chapter_width=1920/chapters
        self.header=Image.new('RGBA',(1920,184),(8,24,38,0))
        alpha=np.interp(np.arange(184),[0,45,107,183],[222,198,150,0])
        self.header.putalpha(Image.fromarray(np.tile(alpha.astype('uint8')[:,None],(1,1920))))
        d=ImageDraw.Draw(self.header)
        txt(d,(53,59),f'{j+1:02d}',43,GREEN,True,num=True)
        txt(d,(114,64),f'/ {chapters:02}',25,MUTED,True,num=True)
        d.line((190,35,190,86),fill='#7492A2',width=2)
        txt(d,(218,57),title,47,WHITE,True)
        txt(d,(55,120),subtitle,29,WHITE)
        txt(d,(1864,48),'B2-W   /   V4      ·      MuJoCo   1×',29,WHITE,True,'rm',True)
        if scale!=1.:
            txt(d,(1285,48),f'目标车速 {(scale-1):+.0%}',28,GREEN,True,'rm')
        d.ellipse((1508,99,1524,115),fill=GREEN)
        txt(d,(1537,105),'背部测点',25,WHITE)
        self.base=Image.new('RGB',(1920,220),INK)
        bar=ImageDraw.Draw(self.base)
        self.charts=[]
        zrange=next(v for v in (10,15,25,50,60) if abs(self.data['dz']).max()<=v)
        for col,(key,label,color,bound,unit) in enumerate([
                ('dz','背部升降',GREEN,zrange,'cm'),('roll','横滚角','#85C5FF',6,'°'),
                ('pitch','俯仰角','#D7B1FF',6,'°'),('az','垂直加速度',GOLD,4,'m/s²')]):
            x=480*col
            if col:bar.line((x,27,x,190),fill='#324858',width=2)
            txt(bar,(x+34,41),label,30,WHITE,True)
            y=self.data[key]
            assert abs(y).max()<=bound,(self.name,key,abs(y).max())
            left=x+97; right=x+446
            for v,py in [(bound,82),(0,136),(-bound,190)]:
                bar.line((left,py,right,py),fill='#536C7D' if v==0 else '#283F4E',width=2 if v==0 else 1)
                txt(bar,(x+81,py),str(v),19,MUTED,False,'rm',True)
            pts=np.stack([np.linspace(left,right,len(y)),136-54*y/bound],axis=1).round().astype(int).tolist()
            pts=list(map(tuple,pts))
            bar.line(pts,fill='#475E6F',width=3,joint='curve')
            self.charts.append((x,y,pts,color,unit))
        for k in range(chapters):
            a=round(k*self.chapter_width)
            bar.rectangle((a,215,round((k+1)*self.chapter_width)-4,219),fill=GREEN if k<j else '#334D5E')
        self.begin=round(j*self.chapter_width)

    def compose(self,raw,k):
        im=Image.new('RGB',(1920,1080),INK)
        im.paste(raw)
        im.paste(self.header,(0,0),self.header)
        d=ImageDraw.Draw(im)
        i=(k+self.frame_offset)*2
        tag=f"{self.data['yaw'][i]:.1f}°" if self.name=='pivot_360' else f"{self.data['speed'][i]:.2f} m/s"
        txt(d,(1864,106),tag,29,WHITE,True,'rm',True)
        bar=self.base.copy()
        d=ImageDraw.Draw(bar)
        for x,y,pts,color,unit in self.charts:
            val=f'{y[i]:+.2f}' if unit=='m/s²' else f'{y[i]:+.1f}'
            txt(d,(x+446,42),val+('' if unit=='°' else ' ')+unit,34,color,True,'rm',True)
            if i:d.line(pts[:i+1],fill=color,width=4,joint='curve')
            px,py=pts[i]
            d.line((px,80,px,192),fill='#93A5B2',width=1)
            d.ellipse((px-6,py-6,px+6,py+6),fill=color)
        d.rectangle((self.begin,215,self.begin+round((self.chapter_width-4)*(k+1)/self.count),219),fill=GOLD)
        im.paste(bar,(0,860))
        return im

def compose(f,j,preview,short=False):
    hud=Overlay(f,j,short)
    movie=f/'side'/(hud.name+'.mp4')
    if preview:
        k=hud.count//2
        raw=Image.open(f/'side'/f'preview{j:02}_{k:03}.jpg')
        hud.compose(raw,k).resize((1280,720)).save(f/f'hud{j:02}.jpg',quality=94)
        return
    r=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-threads','2','-ss',str(hud.frame_offset/25),'-i',str(movie),'-frames:v',str(hud.count),'-f','rawvideo','-threads','1','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
    stem='cut' if short else 'out'
    w=writer(f/'side'/f'{stem}{j:02}.mp4')
    for k in range(hud.count):
        frame=Image.frombytes('RGB',(1920,860),r.stdout.read(1920*860*3))
        w.stdin.write(hud.compose(frame,k).tobytes())
    assert not r.stdout.read() and r.wait()==0
    finish(w)
    print(j,hud.name,hud.count,flush=True)

if __name__=='__main__':
    for j in map(int,sys.argv[3:]):compose(Path(sys.argv[1]),j,sys.argv[2]=='preview',sys.argv[2]=='short')
