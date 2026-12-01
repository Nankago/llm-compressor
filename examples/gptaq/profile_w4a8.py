"""Separate CUDA-event diagnostic for the same seed-42 build configuration."""

import argparse
import contextlib
import functools
import json
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import build as runner
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "train", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--arm", choices=list("ABC"), required=True)
    a = p.parse_args()
    events = defaultdict(list)

    def measured(name, fn):
        @functools.wraps(fn)
        def call(*args, **kwargs):
            first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            first.record()
            result = fn(*args, **kwargs)
            last.record()
            events[name].append((first, last))
            return result

        return call

    with contextlib.ExitStack() as stack:
        for name in ("run_layer", "stats", "quantize_weight", "refit"):
            if name == "refit" and a.arm != "C":
                continue
            stack.enter_context(
                patch.object(runner, name, measured(name, getattr(runner, name)))
            )
        runner.build(
            argparse.Namespace(
                model=a.model,
                train=a.train,
                out=a.out,
                int8=True,
                device="cuda",
                seed=42,
                samples=128,
                length=256,
                batch=4,
                sweep=False,
                alpha=0.3 if a.arm == "C" else 0,
                float_prefix=a.arm == "B",
            )
        )
    torch.cuda.synchronize()
    spans = {
        name: dict(calls=len(v), seconds=sum(b.elapsed_time(e) for b, e in v) / 1000)
        for name, v in events.items()
    }
    (a.out / "phases.json").write_text(json.dumps(spans, indent=2) + "\n")


if __name__ == "__main__":
    main()
