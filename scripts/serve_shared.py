"""One FAST-WAM model shared by several RoboFollow sim clients (same TCP protocol as robofollow.serve).

Each TCP connection gets its own session object (episode counter, instruction, call log); GPU inference is
serialised with a lock. Results are identical to one-model-per-client serving: inference is a pure function of
(observation, instruction, seed) and the per-episode state lives in the session.
usage: serve_shared.py --port P --kwargs '{"ckpt":..., "dataset_stats":..., "log_dir":...}'
"""
import argparse, json, os, socketserver, sys, threading, time, traceback
from pathlib import Path
import numpy as np

W = Path(os.environ["WAM_ROOT"])
sys.path.insert(0, str(W / "third_party/RoboTwin"))
sys.path.insert(0, str(W / "scripts"))
from robofollow.remote_policy import json_to_numpy, numpy_to_json  # noqa: E402
from robofollow.policies import ValidatedPolicy  # noqa: E402
from fastwam_robofollow_policy import FastWAMRoboFollow  # noqa: E402

LOCK = threading.Lock()


class Session(FastWAMRoboFollow):
    """Per-connection state; shares the loaded model (`inner`) of a base policy."""
    def __init__(self, base, log_dir):
        self.inner = base.inner
        self.replan_steps = base.replan_steps
        self.mode, self.map = "normal", {}
        self.log_dir = Path(log_dir) if log_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self.true_instruction = self.used_instruction = None
        self.episode, self.calls = 0, []

    def predict(self, observation):
        with LOCK:
            return super().predict(observation)


class Handler(socketserver.BaseRequestHandler):
    def receive(self, n):
        data = bytearray()
        while len(data) < n:
            chunk = self.request.recv(n - len(data))
            if not chunk:
                raise EOFError
            data.extend(chunk)
        return bytes(data)

    def handle(self):
        srv = self.server
        with srv.count_lock:
            srv.conn_id += 1; cid = srv.conn_id
        log_dir = os.path.join(srv.log_root, f"conn{cid:03d}") if srv.log_root else None
        policy = ValidatedPolicy(Session(srv.base, log_dir))
        try:
            while True:
                try:
                    size = int.from_bytes(self.receive(4), "big")
                    if not 0 < size <= 128 * 1024 * 1024:
                        return
                    req = json_to_numpy(self.receive(size).decode())
                except EOFError:
                    return
                try:
                    cmd, obs = req["cmd"], req.get("obs")
                    if cmd == "reset":
                        val = policy.reset()
                    elif cmd == "set_instruction":
                        val = policy.set_instruction(obs)
                    elif cmd == "predict":
                        val = policy.predict(obs)
                    else:
                        raise ValueError(cmd)
                    resp = {"res": val}
                except Exception as exc:
                    resp = {"error": str(exc), "traceback": traceback.format_exc()}
                raw = numpy_to_json(resp).encode()
                self.request.sendall(len(raw).to_bytes(4, "big") + raw)
        finally:
            policy.close()


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--kwargs", default="{}")
    a = ap.parse_args()
    kw = json.loads(a.kwargs)
    log_root = kw.pop("log_dir", None)
    base = FastWAMRoboFollow(**kw)
    with Server(("127.0.0.1", a.port), Handler) as s:
        s.base, s.log_root, s.conn_id, s.count_lock = base, log_root, 0, threading.Lock()
        print(f"Policy server (shared): 127.0.0.1:{a.port}", flush=True)
        s.serve_forever()


if __name__ == "__main__":
    main()
