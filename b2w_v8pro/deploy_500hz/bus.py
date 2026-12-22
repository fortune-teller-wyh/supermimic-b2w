"""Single-process test bus. Hardware operations are replaced with local objects."""
from types import SimpleNamespace as Obj
import zmq
import numpy as np
import receiver_ref as ref

# Real robot motor.py initializes wheel_kd from UnitreeB2W().motor_kd[12:16] = [10.0] * 4.
REAL_WHEEL_KD = [10.0] * 4

class Bus:
    def __init__(self,timeout,wheel_kd=None):
        ref.COMMAND_TIMEOUT=timeout  # synthetic clock, one bus per worker
        self.ctx=zmq.Context()
        self.tx=self.ctx.socket(zmq.XPUB)
        self.tx.bind('inproc://offline-only')
        r=self.rx=ref.Receiver()
        r.socket=self.ctx.socket(zmq.SUB)
        r.socket.setsockopt(zmq.CONFLATE,1)
        r.socket.setsockopt(zmq.RCVHWM,1)
        r.topic=b'motor_cmd'
        r.socket.setsockopt(zmq.SUBSCRIBE,r.topic)
        r.socket.connect('inproc://offline-only')
        if not self.tx.poll(1000) or self.tx.recv()!=b'\x01motor_cmd':
            raise RuntimeError('in-process handshake failed')
        r.wheels_locked=False
        r.wheel_deadline=None
        r.wheel_kd=list(REAL_WHEEL_KD if wheel_kd is None else wheel_kd)
        r.stop_socket=Obj(poll=lambda *_:False)
        r.lowcmd=Obj(motor_cmd=[Obj() for _ in range(20)])
        r.crc=Obj(Crc=lambda _:0)
        r.lowcmd_pub=Obj(Write=lambda _:True)
        self.t=0.
        ref.time.monotonic=lambda:self.t

    def tick(self,t,data):
        self.t=t
        r=self.rx
        if data is not None:
            self.tx.send(data)
            if not r.socket.poll(1000): raise RuntimeError('missing in-process command')
        r._receive_and_update_cmd()
        r.send_cmd()
        return np.array([(v.q,v.dq,v.kp,v.kd,v.tau) for v in r.lowcmd.motor_cmd[:16]],dtype=np.float32).T.astype(float)

    def close(self):
        self.ctx.destroy(linger=0)
