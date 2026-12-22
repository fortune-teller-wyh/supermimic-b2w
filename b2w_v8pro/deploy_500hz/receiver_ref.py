# Reviewed motor.py methods. Test doubles only. No DDS imports.
import pickle, zmq
from codec_ref import decode_motor_targets
from types import SimpleNamespace
time=SimpleNamespace(monotonic=lambda:0.)
COMMAND_TIMEOUT=0.1  # synthetic, not the unknown site setting
class Receiver:
    def _receive_and_update_cmd(self):
        try:
            msg = self.socket.recv(flags=zmq.NOBLOCK)
            received_at = time.monotonic()
            if not msg.startswith(self.topic + b" "):
                return
            targets = decode_motor_targets(pickle.loads(msg[len(self.topic) + 1 :]))
            for joint, values in zip(self.lowcmd.motor_cmd[:16], targets.T, strict=True):
                joint.q, joint.dq, joint.kp, joint.kd, joint.tau = values
            self.wheel_deadline = received_at + COMMAND_TIMEOUT
        except zmq.Again:
            pass
        except zmq.ZMQError as e:
            print(f"ZMQ error: {e}")
        except Exception as e:
            self._reject_command()
            print(f"Error processing received message: {e}")

    def _reject_command(self):
        self.wheel_deadline = 0.0

    def stop(self):
        """Hold zero wheel speed with the configured damping and current leg targets."""
        for wheel, kd in zip(self.lowcmd.motor_cmd[12:16], self.wheel_kd):
            wheel.kp = 0.0
            wheel.kd = kd
            wheel.dq = 0.0
            wheel.tau = 0.0

    def _wheel_lock_request(self):
        if not self.stop_socket.poll(0, zmq.POLLIN):
            return None
        request = self.stop_socket.recv()
        if request == b"stop":
            self.wheels_locked = True
            return b"locked"
        if request == b"release":
            return self._release_wheels()
        return b"unknown request"

    def _release_wheels(self):
        if self.wheels_locked and self.wheel_deadline is not None:
            return b"busy"
        self.wheels_locked = False
        return b"released"

    def _on_command_timeout(self):
        self.stop()

    def send_cmd(self):
        expired = (
            self.wheel_deadline is not None
            and not time.monotonic() < self.wheel_deadline
        )
        if expired:
            self.wheel_deadline = None
            self._on_command_timeout()
        reply = self._wheel_lock_request()
        if self.wheels_locked and not expired:
            self.stop()
        self.lowcmd.crc = self.crc.Crc(self.lowcmd)
        written = self.lowcmd_pub.Write(self.lowcmd)
        if reply is not None:
            self.stop_socket.send(
                b"write failed" if reply == b"locked" and not written else reply
            )
