"""Refine the isolated steering mechanism and the combined controller separately."""
from .train import *
def objective(z,c,pure):
    a=z[:,90:]
    yaw=np.cumsum(c[:,1])*.02
    ref=np.cumsum(c[:,:1]*.02*np.c_[np.cos(yaw),np.sin(yaw)],axis=0)
    err=a[:,:,:2]-ref[90:]
    path=rms(err-err[:,:1])*np.sqrt(2)
    az=np.sqrt(a[:,:,16].mean(1))
    bad=(z[:,:,2].min(1)<.47)|(abs(a[:,:,4:6]).max((1,2))>.25)
    if pure:
        # Reward accumulation of the requested yaw, even on tight arcs the model cannot finish.
        w=a[:,:200,6].reshape(len(a),10,20).mean(2)
        angle=np.cumsum(a[:,:,6],axis=1)*.02
        loss=(22*path+26*rms(w)+29*rms(angle)+12*rms(a[:,:,7])
              +5*rms(a[:,:,6])+2*az+12*np.ptp(a[:,:,2],axis=1)+.03*a[:,:,9].mean(1))
    else:
        # Penalize high-rate shocks and verify that the outer wheel centres move further.
        x=z[:,145:223,12:16]
        stroke=np.ptp(x,axis=1)
        delta=np.sign(c[175,1])*(stroke[:,1::2]-stroke[:,::2]).mean(1)
        loss=(.84*score(z,c)+10*az+.25*a[:,:,17].max(1)
              +210*np.maximum(.0007-delta,0)+.18*a[:,:,9].mean(1))
    return np.nan_to_num(loss+500*bad,nan=1e6,posinf=1e6)

def refine(folder):
    folder.mkdir(exist_ok=True,parents=True)
    envs=[setup(m) for m in [.57,.72,.9,1.]]
    for pure,mode in [(True,'step'),(False,'mixed')]:
        rng=np.random.default_rng(4406)
        start=np.array(json.loads((folder.parent/'train'/(mode+'.json')).read_text())['x'])
        if pure:
            x=np.array([2.52,.142,1.36,.65,1.17,0.,0.,0.,1.1,.93,1.,1.])
            scale=np.array([.21,.045,.32,.68,.07,0,0,0,.8,.12,.16,.20])
            lo=[1.75,.055,.25,-2,.97,0,0,0,0,.5,.6,.4]
            hi=[3.25,.39,2.,2.3,1.42,0,0,0,6,1.16,1.65,1.65]
        else:
            x=start.copy()
            scale=np.array([.25,.006,.18,.47,.02,.01,.06,.04,.38,.08,.13,.12])
            lo=[2.5,.012,.24,-2,.91,-.07,.70,.85,0,.63,.55,.44]
            hi=[3.72,.052,1.25,3,1.12,.04,1.15,1.24,5,1.12,1.55,1.55]
        spread=scale.copy();history=[start,x.copy()]
        def evaluate(X,i,j,rg):
            rate=rg.uniform(*[(.06,.39),(.4,.94)][j])*(-1)**(i+j)
            cmd=episode(rg,rate,i%5==3)
            delay=0 if pure or (i+j)%4 else (4 if i%3 else 2)
            env=envs[0 if delay else 1+(i+j)%3]
            return objective(rollout(env,envs[2],X,cmd,pure,delay),cmd,pure)
        for i in range(48):
            X=np.clip(x+spread*rng.normal(size=(42,12)),lo,hi);X[0]=x
            L=np.mean([evaluate(X,i,j,rng) for j in range(2)],0)
            elite=X[L.argsort()[:7]]
            x=.28*x+.72*elite.mean(0)
            spread=np.maximum(.68*spread+.32*elite.std(0),scale*.07)
            if i%2:history.append(x.copy())
            print(mode,i,L[0].round(3),L.min().round(3),flush=True)
        X=np.array(history)
        dev=np.array([evaluate(X,i,(i//2)%2,rng) for i in range(20)])
        best=int(np.argmin(dev.mean(0)+.15*dev.max(0)))
        print(mode,'selected',best,dev.mean(0)[[0,best]],X[best],flush=True)
        np.savez(folder/(mode+'.npz'),X=X,dev=dev)
        (folder/(mode+'.json')).write_text(json.dumps(dict(mode=mode,x=X[best].tolist()),indent=2))
    for e in envs:e.close()
if __name__=='__main__':refine(Path(sys.argv[1]))
