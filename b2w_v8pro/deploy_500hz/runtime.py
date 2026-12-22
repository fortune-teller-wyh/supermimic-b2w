"""ONNX Runtime adapter. Memory belongs to a single stream and is reset each episode."""
import numpy as np
import onnxruntime as ort

class Session:
    def __init__(self,path):
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        self.ort=ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
        self.has_delay=any(x.name=='delay_ms' for x in self.ort.get_inputs())
        self.delay_ms=0.
        self.reset()
    def reset(self):
        self.memory=np.zeros((1,self.ort.get_inputs()[2].shape[1]),np.float32)
    def run(self,_,args):
        feed=dict(args,memory=self.memory)
        if self.has_delay:
            if not 0<=self.delay_ms<=20: raise ValueError('invalid delay calibration')
            feed['delay_ms']=np.array([[self.delay_ms]],np.float32)
        y,m=self.ort.run(None,feed)
        if not np.isfinite(y).all() or not np.isfinite(m).all() or abs(y).max()>3.00001:
            raise ValueError('invalid model output')
        self.memory=m
        return [y]
