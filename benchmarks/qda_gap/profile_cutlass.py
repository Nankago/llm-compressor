"""Correlate each W4AFP8 dispatcher call to its GPU kernel in a short Kineto trace."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path


def summarize(trace):
    data = json.loads(trace.read_text())
    events = data["traceEvents"]
    op = "_C::cutlass_w4a8_mm"
    calls = [e for e in events if e.get("cat") == "cpu_op" and e.get("name") == op]
    launches = []
    counts = Counter()
    for call in calls:
        ext = call["args"]["External id"]
        kernels = [
            e
            for e in events
            if e.get("cat") == "kernel" and e["args"].get("External id") == ext
        ]
        # TorchDispatchMode produces an outer, same-name CPU scope around redispatch.
        if not kernels:
            continue
        names = [e["name"] for e in kernels]
        if not any("cutlass" in n.lower() and "gemm" in n.lower() for n in names):
            raise ValueError(f"No correlated CUTLASS GEMM kernel for external id {ext}")
        counts.update(names)
        launches.append(
            {
                "external_id": ext,
                "cuda_correlations": [e["args"]["correlation"] for e in kernels],
            }
        )
    for layout, launch in zip(("whole", "local"), launches, strict=True):
        launch["layout"] = layout
    return {
        "op": op,
        "calls_with_kernels": len(launches),
        "launches": launches,
        "kernel_counts": counts,
        "gpu": data["deviceProperties"][0]["name"],
        "cupti_version": data["cupti_version"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--read-trace", action="store_true", help="Summarize an existing trace on CPU"
    )
    a = p.parse_args()
    if a.read_trace:
        a.out.write_text(json.dumps(summarize(a.trace), indent=2) + "\n")
        return

    import torch
    from test_cutlass_rounding import regression
    from torch.profiler import ProfilerActivity, profile
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    with tempfile.TemporaryDirectory() as d, set_current_vllm_config(VllmConfig()):
        init_distributed_environment(1, 0, f"file://{d}/init", 0)
        initialize_model_parallel()
        try:
            regression(a.fixture)
            torch.cuda.synchronize()
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as prof:
                regression(a.fixture)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(a.trace))
            result = summarize(a.trace)
            a.out.write_text(json.dumps(result, indent=2) + "\n")
        finally:
            cleanup_dist_env_and_memory()


if __name__ == "__main__":
    main()
