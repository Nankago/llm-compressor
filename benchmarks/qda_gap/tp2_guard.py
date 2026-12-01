"""Guard a pair of GPUs while a local vLLM multi-process engine is active."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pynvml as nv

uuids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
assert len(set(uuids)) == len(uuids) == 2 and all(u.startswith("GPU-") for u in uuids)
nv.nvmlInit()
devices = [nv.nvmlDeviceGetHandleByUUID(u) for u in uuids]


def snapshot():
    return {
        u: dict(
            pids=sorted(p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(h)),
            memory=nv.nvmlDeviceGetMemoryInfo(h).used,
            util=nv.nvmlDeviceGetUtilizationRates(h).gpu,
        )
        for u, h in zip(uuids, devices, strict=True)
    }


before = snapshot()
for _ in range(5):
    if any(r["pids"] for r in before.values()) or not any(
        r["util"] for r in before.values()
    ):
        break
    time.sleep(1)
    before = snapshot()
if any(r["pids"] or r["memory"] > 512 * 1024**2 or r["util"] for r in before.values()):
    raise SystemExit(f"GPU is occupied: {before}")
out, *cmd = sys.argv[1:]
p = subprocess.Popen(cmd)
foreign = []
active = {u: set() for u in uuids}
while p.poll() is None:
    snap = snapshot()
    try:
        owned = {
            p.pid,
            *(c.pid for c in psutil.Process(p.pid).children(recursive=True)),
        }
    except psutil.NoSuchProcess:
        break
    for u, r in snap.items():
        active[u].update(owned.intersection(r["pids"]))
        foreign.extend(set(r["pids"]) - owned)
    if foreign:
        p.terminate()
        break
    time.sleep(0.5)
ret = p.wait()
Path(out).write_text(
    json.dumps(
        dict(
            before=before,
            after=snapshot(),
            foreign=foreign,
            exit=ret,
            worker_pids={u: sorted(v) for u, v in active.items()},
        ),
        indent=2,
    )
    + "\n"
)
if foreign:
    raise SystemExit(f"Foreign GPU PIDs: {foreign}")
sys.exit(ret)
