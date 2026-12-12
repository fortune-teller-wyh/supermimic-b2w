"""Join only recorded motion, with one chapter per test and no title cards."""
import json
import subprocess
import sys
from pathlib import Path
from .backhud import CASES,EXCERPTS
f=Path(sys.argv[1])
d=f/'side'
metrics=json.loads((f/'data/metrics.json').read_text())
short=sys.argv[2]=='short'
ids=list(EXCERPTS) if short else list(range(len(CASES)))
tag='60s' if short else 'full'
stem='cut' if short else 'out'
chapter=[';FFMETADATA1','title=B2-W V4 背部稳定性测试']
playlist=[]
k=0
for j in ids:
    name=f'{stem}{j:02}.mp4'
    n=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames','-of','csv=p=0',str(d/name)]))
    m=metrics[j]
    assert m['valid'] and n==(175 if short and j!=12 else len(range(m['start'],m['stop'],2)))
    playlist.append(f"file '{name}'")
    chapter+=['[CHAPTER]','TIMEBASE=1/1000',f'START={k*40}',f'END={(k+n)*40}',f'title={CASES[j][1]}']
    k+=n
(d/f'{tag}.txt').write_text('\n'.join(playlist)+'\n')
(d/f'{tag}.meta').write_text('\n'.join(chapter)+'\n')
dst=f/f'B2W-V4-back-{tag}.mp4'
subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-f','concat','-safe','0','-i',str(d/f'{tag}.txt'),'-i',str(d/f'{tag}.meta'),'-map','0:v','-map_metadata','1','-map_chapters','1','-c:v','copy','-movflags','+faststart',str(dst)],check=True)
print(dst,k,k/25,flush=True)
