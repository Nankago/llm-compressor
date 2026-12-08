"""Synthetic CPU-offload writeback benchmark at Qwen3-30B-A3B layer shapes."""
import argparse
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from compressed_tensors.offload import disable_offloading, offload_module
from llmcompressor.modifiers.gptq.helpers import update_batch_qparams


def bench(rows, cols, experts, trials):
    names = ("weight", "weight_scale", "weight_zero_point")
    shape = (experts, rows, cols)
    scale_shape = (experts, rows, cols // 128)
    values = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16),
        torch.rand(scale_shape, device="cuda", dtype=torch.bfloat16),
        torch.randint(-8, 8, scale_shape, device="cuda", dtype=torch.int8),
    )
    staging = [
        torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
        for value in values
    ]
    modules = []
    for _ in range(experts):
        layer = torch.nn.Linear(cols, rows, bias=False, dtype=torch.bfloat16)
        layer.register_parameter("weight_scale", torch.nn.Parameter(torch.empty(scale_shape[1:], dtype=torch.bfloat16), False))
        layer.register_parameter("weight_zero_point", torch.nn.Parameter(torch.empty(scale_shape[1:], dtype=torch.int8), False))
        offload_module(layer, "cuda:0", "cpu")
        modules.append(layer)

    with disable_offloading(), torch.no_grad():
        buffers = [
            tuple((module._parameters.offloaded_values[name], getattr(module, name)) for name in names)
            for module in modules
        ]

        def stock():
            update_batch_qparams(modules, *values, None, SimpleNamespace(zp_dtype=torch.int8))

        def staged():
            stream = torch.cuda.current_stream()
            for pinned, device in zip(staging, values):
                pinned.copy_(device, non_blocking=True)
            stream.synchronize()
            for index, destinations in enumerate(buffers):
                for (offloaded, onloaded), pinned, device in zip(destinations, staging, values):
                    offloaded.copy_(pinned[index])
                    onloaded.copy_(device[index])

        def assert_values():
            for parameter, device in enumerate(values):
                expected = device.cpu()
                for index, destinations in enumerate(buffers):
                    offloaded, onloaded = destinations[parameter]
                    assert torch.equal(expected[index], offloaded)
                    assert torch.equal(device[index], onloaded)

        for operation in (stock, staged):
            operation()
            torch.cuda.synchronize()
            assert_values()

        samples = {"stock_A": [], "stock_AA": [], "staged_B": []}
        for trial in range(trials):
            order = (("stock_A", stock), ("staged_B", staged), ("stock_AA", stock))
            if trial % 2:
                order = tuple(reversed(order))
            for name, operation in order:
                torch.cuda.synchronize()
                start = time.perf_counter()
                operation()
                torch.cuda.synchronize()
                samples[name].append(time.perf_counter() - start)

    return {
        "projection_shape": list(shape),
        "payload_bytes": sum(value.numel() * value.element_size() for value in values),
        "times_seconds": samples,
        "medians_seconds": {name: statistics.median(times) for name, times in samples.items()},
        "cpu_and_onloaded_values_identical": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, default=7)
    args = parser.parse_args()
    if args.trials < 1 or torch.cuda.device_count() != 1:
        parser.error("select exactly one GPU and at least one trial")
    torch.manual_seed(0)
    out = {
        "scope": "synthetic projection-shaped tensors; not a 30B checkpoint profile",
        "gpu": str(torch.cuda.get_device_properties(0)),
        "wall_sync": "CUDA synchronized before and after each arm",
        "allocation": "destinations and pinned staging preallocated; setup excluded",
        "results": [bench(768, 2048, 128, args.trials), bench(2048, 768, 128, args.trials)],
    }
    payload = json.dumps(out, indent=2) + "\n"
    args.output.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
