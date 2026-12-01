"""Run one command on an idle NVIDIA GPU and release it on contention."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pynvml as nv

gpu, log, *cmd = sys.argv[1:]
nv.nvmlInit()
device = nv.nvmlDeviceGetHandleByUUID(gpu)


def snapshot():
    return {
        "pids": sorted(p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(device)),
        "used_bytes": nv.nvmlDeviceGetMemoryInfo(device).used,
        "utilization": nv.nvmlDeviceGetUtilizationRates(device).gpu,
    }


before = snapshot()
# The utilization sample can still describe the preceding, completed process.
for _ in range(5):
    if before["pids"] or not before["utilization"]:
        break
    time.sleep(1)
    before = snapshot()
if before["pids"] or before["used_bytes"] > 512 * 1024**2 or before["utilization"]:
    raise SystemExit(f"Device is occupied: {before}")
env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
start = time.perf_counter()
p = subprocess.Popen(cmd, env=env)
foreign = []
try:
    while p.poll() is None:
        live = snapshot()["pids"]
        if live:
            try:
                ours = {
                    p.pid,
                    *(c.pid for c in psutil.Process(p.pid).children(recursive=True)),
                }
            except psutil.NoSuchProcess:
                break
            foreign = sorted(set(live) - ours)
            if foreign:
                p.terminate()
                break
        time.sleep(0.5)
finally:
    status = p.wait()
    Path(log).write_text(
        json.dumps(
            dict(
                gpu=gpu,
                before=before,
                after=snapshot(),
                foreign=foreign,
                exit=status,
                elapsed_s=time.perf_counter() - start,
                command=cmd,
            ),
            indent=2,
        )
        + "\n"
    )
if foreign:
    raise SystemExit(f"Foreign GPU PIDs: {foreign}")
sys.exit(status)
