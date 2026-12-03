"""Run one training script on several GPUs as if they were one (data parallel, see dist.py).

    python splat/launch.py --gpus 0,1 splat/fusion/fit.py <case> --groom ... --out ...

GPU numbers are nvidia-smi's (PCI bus order). Every process sees exactly one GPU. Rank 0 prints and
writes the outputs; the other ranks' output goes to --logdir/rank<k>.log. If one process fails, the
others are stopped and its exit code is returned. With a single GPU the script runs as a plain process.
"""
import argparse
import os
import signal
import socket
import subprocess
import sys
import time


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    ap = argparse.ArgumentParser(usage="launch.py --gpus 0,1 [--logdir DIR] script.py [script args...]")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--logdir", default=".")
    ap.add_argument("script")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    base = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUNBUFFERED="1")
    cmd = [sys.executable, a.script] + a.args
    if len(gpus) == 1:
        return subprocess.call(cmd, env=dict(base, CUDA_VISIBLE_DEVICES=gpus[0]))
    os.makedirs(a.logdir, exist_ok=True)
    port = str(free_port())
    procs, logs = [], []
    for r, g in enumerate(gpus):
        env = dict(base, CUDA_VISIBLE_DEVICES=g, RANK=str(r), LOCAL_RANK="0", WORLD_SIZE=str(len(gpus)),
                   MASTER_ADDR="127.0.0.1", MASTER_PORT=port)
        if r == 0:
            procs.append(subprocess.Popen(cmd, env=env))
        else:
            fh = open(os.path.join(a.logdir, "rank%d.log" % r), "w")
            logs.append(fh)
            procs.append(subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT))

    def stop(*_):
        for p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    rc = 0
    while procs and any(p.poll() is None for p in procs):
        for r, p in enumerate(procs):
            c = p.poll()
            if c not in (None, 0) and rc == 0:
                rc = c
                print("[launch] rank %d (GPU %s) exited with %d; stopping the others%s" % (
                    r, gpus[r], c, "" if r == 0 else ", see %s" % os.path.join(a.logdir, "rank%d.log" % r)), file=sys.stderr, flush=True)
                stop()
        time.sleep(0.5)
    for fh in logs:
        fh.close()
    return rc or max(p.returncode for p in procs)


if __name__ == "__main__":
    sys.exit(main())
