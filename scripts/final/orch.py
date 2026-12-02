"""Small orchestrator for the overnight runs: model servers (fastwam env) + rollout clients (liberopro env).

run_jobs(jobs, tag): each job = dict(name, xattn (path or None), out, conditions (list or None), inits (list), arm,
  table (csv or None), nclients, extra (list of extra CLI args for imag_rollout.py)).
Up to MAX_SERVERS servers at a time (alternating GPU 0 / 1). A job that fails (server not ready, client crash) is
recorded in results/final/STATUS.md and the others continue.
"""
import os
import signal
import subprocess
import time

W = os.environ["WAM_ROOT"]
LOG = f"{W}/logs/final"
STATUS = f"{W}/results/final/STATUS.md"
MAX_SERVERS = 4
os.makedirs(LOG, exist_ok=True)
os.makedirs(os.path.dirname(STATUS), exist_ok=True)


def note(msg):
    line = f"- {time.strftime('%m-%d %H:%M')} {msg}"
    print(line, flush=True)
    with open(STATUS, "a") as f:
        f.write(line + "\n")


def sh(cmd, log, env_script, extra_env=None):
    env = dict(os.environ)
    env.update(extra_env or {})
    return subprocess.Popen(["bash", "-c", f"cd {W} && source {env_script} && {cmd}"], stdout=open(log, "w"),
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True)


def kill(p):
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception:
        pass


def train(name, out, args, gpu):
    """rwr_train.py in the fastwam env; returns the Popen."""
    cmd = (f"export PYTHONPATH=$PYTHONPATH:{W}/scripts/libero_gt && cd scripts/libero_gt && "
           f"$FWPY -u rwr_train.py --out {out} {args}")
    return sh(cmd, f"{LOG}/train_{name}.log", "scripts/fw_env.sh", {"CUDA_VISIBLE_DEVICES": str(gpu)})


def wait_train(procs, timeout=3 * 3600):
    """procs: {name: (Popen, expected ckpt)} -> list of names that produced their checkpoint"""
    t0, ok = time.time(), []
    for name, (p, ckpt) in procs.items():
        try:
            p.wait(timeout=max(60, timeout - (time.time() - t0)))
        except subprocess.TimeoutExpired:
            kill(p)
        if os.path.exists(ckpt):
            ok.append(name)
        else:
            note(f"FAILED training {name}: no checkpoint {ckpt} (see logs/final/train_{name}.log)")
    return ok


def run_jobs(jobs, tag, port0=6600, timeout=6 * 3600):
    done = []
    for b in range(0, len(jobs), MAX_SERVERS):
        batch = jobs[b:b + MAX_SERVERS]
        servers = []
        for i, j in enumerate(batch):
            j["port"] = port0 + b + i
            xa = f"--xattn {j['xattn']}" if j.get("xattn") else ""
            servers.append(sh(f"$FWPY -u scripts/libero_gt/imag_server.py --port {j['port']} {xa}",
                              f"{LOG}/srv_{tag}_{j['name']}.log", "scripts/fw_env.sh", {"CUDA_VISIBLE_DEVICES": str(i % int(os.environ.get("ORCH_NGPU", 2)))}))
        t0, ready = time.time(), set()
        while time.time() - t0 < 900 and len(ready) < len(batch):
            for i, j in enumerate(batch):
                lg = f"{LOG}/srv_{tag}_{j['name']}.log"
                if os.path.exists(lg) and "ready" in open(lg, errors="ignore").read():
                    ready.add(i)
            time.sleep(5)
        clients = []
        for i, j in enumerate(batch):
            if i not in ready:
                note(f"FAILED {tag}/{j['name']}: model server not ready within 15 min (logs/final/srv_{tag}_{j['name']}.log)")
                continue
            n = j.get("nclients", 4)
            for c in range(n):
                cmd = (f"cd scripts/libero_gt && $LPY -u imag_rollout.py --port {j['port']} --shard {c} {n} --arms {j['arm']} "
                       f"--inits {' '.join(str(k) for k in j['inits'])} --imag-until 0 {'--lite ' if j.get('lite', True) else ''}--out {j['out']} "
                       + (f"--conditions {' '.join(j['conditions'])} " if j.get("conditions") else "")
                       + (f"--table {j['table']} " if j.get("table") else "") + " ".join(j.get("extra", [])))
                clients.append((j, sh(cmd, f"{LOG}/cli_{tag}_{j['name']}_{c}.log", "scripts/libero_gt/env.sh")))
        t0 = time.time()
        for j, p in clients:
            try:
                p.wait(timeout=max(60, timeout - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                kill(p)
                note(f"TIMEOUT {tag}/{j['name']}: a rollout client was stopped after {timeout / 3600:.1f} h")
        for i, j in enumerate(batch):
            if i in ready:
                bad = [c for c in range(j.get("nclients", 4))
                       if "Traceback" in open(f"{LOG}/cli_{tag}_{j['name']}_{c}.log", errors="ignore").read().replace("Exception ignored", "")
                       and "[ok]" not in open(f"{LOG}/cli_{tag}_{j['name']}_{c}.log", errors="ignore").read()]
                n_ep = sum(len(fs) for _, _, fs in os.walk(j["out"]))
                if bad:
                    note(f"FAILED {tag}/{j['name']}: clients {bad} crashed with no episode (logs/final/cli_{tag}_{j['name']}_*.log)")
                note(f"done {tag}/{j['name']}: {n_ep} episode files in {os.path.relpath(j['out'], W)}")
                done.append(j["name"])
        for p in servers:
            kill(p)
        time.sleep(8)
    return done
