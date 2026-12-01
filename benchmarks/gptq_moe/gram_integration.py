"""Time one fresh OneShot. Select the source checkout via PYTHONPATH.

--diagnose counts real matrix products and hashes TinyMoE's pre-compression
statistics. Use separate processes for diagnostics and timing.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from collections import Counter
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from compressed_tensors.offload import init_dist
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

import llmcompressor
from llmcompressor import oneshot
from llmcompressor.modeling.moe import context
from llmcompressor.modeling.moe.linearize import get_linearized_moes, linearize_moe
from llmcompressor.modifiers.gptq import GPTQModifier, base
from llmcompressor.modifiers.utils.hooks import HooksMixin
from llmcompressor.pipelines.sequential.helpers import Subgraph

SHARDS = {
    "granite": {
        "model-00001-of-00002.safetensors": (
            "6933b6375074dc6cc4c0b98c9e126cd5fc899ef0cd80db0a932a232c6393c9cd"
        ),
        "model-00002-of-00002.safetensors": (
            "271870f88e36f28ca87e86e11fa971b0b3e268fb9ac4495d42c66fdd1bc9d060"
        ),
    },
    "tiny": {
        "model.safetensors": (
            "feb1cc5a5140f3ec7c357ecb9b13f54b17575d76c792459f563ce061a1527c6a"
        )
    },
}
GRANITE_TOKENS = "9784cb0bc0b32cfa39a4714d5e5270f376993cc219cc37ebb258b7977f65cc6d"


def digest(t):
    return hashlib.sha256(
        t.cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    ).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", choices=SHARDS, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--offload", default="cpu")
    p.add_argument("--diagnose", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--export", type=Path)
    a = p.parse_args()
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        init_dist()
    rank = dist.get_rank() if world > 1 else 0
    device = torch.cuda.current_device()
    assert torch.cuda.device_count() == world
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(0.045, device)
    for name, expected in SHARDS[a.checkpoint].items():
        with (a.model / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected
    tokens = np.load(a.tokens, allow_pickle=False)
    assert tokens.dtype == np.dtype("<i8")
    token_hash = hashlib.sha256(tokens.tobytes()).hexdigest()
    if a.checkpoint == "granite":
        assert tokens.shape == (64, 1024) and token_hash == GRANITE_TOKENS
    rows = torch.from_numpy(tokens[rank::world].copy())
    data = DataLoader(
        [{"input_ids": x, "attention_mask": torch.ones_like(x)} for x in rows]
    )
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model, info = AutoModelForCausalLM.from_pretrained(
        a.model,
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ), info
    model.eval()
    model.config.output_router_logits = model.config.use_cache = False
    if a.checkpoint == "granite":
        # Match the reference benchmark's timing boundary.
        linearize_moe(model)
        assert len(get_linearized_moes(model)) == model.config.num_hidden_layers
    recipe = GPTQModifier(
        scheme="W4A16",
        targets="Linear",
        ignore=["lm_head", r"re:.*\.gate$"],
        batched_quantization="auto",
        block_size=128,
        dampening_frac=0.01,
    )
    groups, spans, stats = [], [], {}
    counts = Counter()
    subforward = Subgraph.forward
    epoch_end = GPTQModifier.on_sequential_epoch_end

    second_calls = 0

    def forward(graph, *args, **kwargs):
        nonlocal second_calls
        if HooksMixin._HOOKS_DISABLED:
            second_calls += 1
            return subforward(graph, *args, **kwargs)
        begin, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        begin.record()
        out = subforward(graph, *args, **kwargs)
        end.record()
        spans.append((begin, end))
        return out

    def epoch(mod, state, event, modules, **kwargs):
        groups.append(list(modules))
        if a.diagnose and a.checkpoint == "tiny":
            for layer, hessian in mod._hessians.items():
                stats[mod._module_names[layer]] = [
                    digest(hessian),
                    mod._num_samples[layer].item(),
                ]
        return epoch_end(mod, state, event, modules, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(Subgraph, "forward", forward))
        stack.enter_context(
            patch.object(GPTQModifier, "on_sequential_epoch_end", epoch)
        )
        if a.diagnose:
            install_diagnostics(stack, counts)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        oneshot(
            model=model,
            tokenizer=tokenizer,
            recipe=recipe,
            dataset=data,
            pipeline="sequential",
            sequential_targets_per_subgraph=1,
            sequential_offload_device=a.offload,
            batch_size=1,
            num_calibration_samples=len(rows),
            max_seq_length=tokens.shape[1],
            shuffle_calibration_samples=False,
            moe_calibrate_all_experts=True,
            propagate_error=True,
            log_sequential_error=False,
            tie_word_embeddings=False,
        )
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
    result = {
        "wall_s": wall,
        "first_s": sum(x.elapsed_time(y) for x, y in spans) / 1000,
        "allocated": torch.cuda.max_memory_allocated(),
        "reserved": torch.cuda.max_memory_reserved(),
        "groups": len(groups),
        "groups_sha256": hashlib.sha256(json.dumps(groups).encode()).hexdigest(),
        "first_calls": len(spans),
        "second_calls": second_calls,
        "input_sha256": token_hash,
        "shape": list(tokens.shape),
        "offload": a.offload,
        "rank": rank,
        "world": world,
        "device_uuid": str(torch.cuda.get_device_properties(device).uuid),
        "env": {
            p: version(p)
            for p in (
                "torch",
                "triton",
                "compressed-tensors",
                "transformers",
                "datasets",
                "huggingface-hub",
                "accelerate",
                "safetensors",
                "tokenizers",
                "numpy",
            )
        },
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "source": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(llmcompressor.__file__).parent,
            text=True,
        ).strip(),
        "counts": dict(counts),
        "precompression_stats": stats,
    }
    assert len(spans) == second_calls == len(groups) * len(rows)
    if a.export:
        model.save_pretrained(
            a.export, save_compressed=True, save_original_format=False
        )
        if rank == 0:
            tokenizer.save_pretrained(a.export)
    out = a.output if world == 1 else a.output.with_suffix(f".rank{rank}.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    if world > 1:
        dist.destroy_process_group()


def install_diagnostics(stack, counts):
    # Both source trees call Tensor.matmul for the scaled input product.
    # Only count it during a GPTQ Hessian update, excluding model operations.
    original = base.accumulate_hessian
    matmul = torch.Tensor.matmul
    tracked = False

    def product(x, *args, **kwargs):
        if tracked:
            counts["matmul"] += 1
        return matmul(x, *args, **kwargs)

    stack.enter_context(patch.object(torch.Tensor, "matmul", product))
    active = getattr(context, "_expert_forward", None)

    def update(inp, module, hessian, num_samples, mask=None):
        nonlocal tracked
        before = counts["matmul"]
        scope = active.get() if active is not None else None
        cold = scope is not None and scope.gram is None
        tracked = True
        try:
            out = original(inp, module, hessian, num_samples, mask=mask)
        finally:
            tracked = False
        assert counts["matmul"] - before in (0, 1)
        if active is None:
            assert counts["matmul"] == before + 1
            reason = "stock"
        elif counts["matmul"] == before:
            reason = "hit"
        elif scope is None:
            reason = "outside_eligible_scope"
        elif cold and scope.gram is not None:
            reason = "cold"
        elif mask is not None:
            reason = "loss_mask"
        elif scope.input is not inp:
            reason = "different_input"
        elif inp._version != scope.version:
            reason = "mutated"
        elif (
            scope.gram is not None
            and scope.stream != torch.cuda.current_stream(inp.device).cuda_stream
        ):
            reason = "different_stream"
        else:
            reason = "ineligible"
        counts[reason] += 1
        return out

    stack.enter_context(patch.object(base, "accumulate_hessian", update))


if __name__ == "__main__":
    main()
