"""Trace selected QAD blocks while running the existing quality build script."""

import argparse
import inspect
import itertools
import runpy
import sys
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
from llmcompressor.modifiers.qad import QADModifier
from llmcompressor.pipelines.cache import IntermediatesCache
from torch.profiler import ProfilerActivity, profile, record_function


def trace_method(stack, owner, method_name, label):
    original = getattr(owner, method_name)

    @wraps(original)
    def traced(*args, **kwargs):
        with record_function(label):
            return original(*args, **kwargs)

    descriptor = inspect.getattr_static(owner, method_name)
    replacement = (
        staticmethod(traced) if isinstance(descriptor, staticmethod) else traced
    )
    stack.enter_context(patch.object(owner, method_name, replacement))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", required=True, type=Path)
    parser.add_argument(
        "--blocks", default="0,13,27", help="Zero-based QAD block indices"
    )
    parser.add_argument("build", type=Path, help="Path to the published QAD build.py")
    args, build_args = parser.parse_known_args()
    blocks = {int(value) for value in args.blocks.split(",")}
    args.profile_dir.mkdir(parents=True)

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    original = QADModifier._apply_distillation
    block_indices = itertools.count()
    captured = set()

    @wraps(original)
    def profiled(self, seq_targets, train, validation):
        index = next(block_indices)
        if index not in blocks:
            return original(self, seq_targets, train, validation)

        target = self._first_last_name(seq_targets)
        with profile(activities=activities) as trace:
            with record_function(f"QAD/block_{index}/{target}"):
                result = original(self, seq_targets, train, validation)
        basename = args.profile_dir / f"block-{index:02d}"
        trace.export_chrome_trace(str(basename.with_suffix(".json")))
        sort_by = (
            "self_device_time_total"
            if ProfilerActivity.CUDA in activities
            else ("self_cpu_time_total")
        )
        basename.with_suffix(".txt").write_text(
            trace.key_averages().table(sort_by=sort_by, row_limit=40),
            encoding="utf-8",
        )
        captured.add(index)
        return result

    with ExitStack() as stack:
        annotations = {
            "_evaluate": "QAD/evaluate",
            "_train_epoch": "QAD/train_epoch",
            "_accumulate_gradients": "QAD/accumulate_gradients",
            "_batch_loss": "QAD/forward_and_loss",
            "_reobserve_weights": "QAD/reobserve_weights",
            "_snapshot_weights": "QAD/snapshot_weights",
            "_materialize_quantized_weights": "QAD/materialize_weights",
        }
        for method, label in annotations.items():
            trace_method(stack, QADModifier, method, label)
        trace_method(stack, IntermediatesCache, "fetch", "QAD/fetch_cached_batch")
        stack.enter_context(patch.object(QADModifier, "_apply_distillation", profiled))
        stack.enter_context(patch.object(sys, "argv", [str(args.build), *build_args]))
        runpy.run_path(str(args.build), run_name="__main__")

    if not blocks <= captured:
        raise RuntimeError(
            f"Requested QAD block indices not reached: {blocks - captured}"
        )


if __name__ == "__main__":
    main()
