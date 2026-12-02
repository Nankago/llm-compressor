"""One GPTQ or GPTQ + QAD arm; use a fresh process and output per arm."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch
from datasets import Dataset
from safetensors import safe_open
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    CompressedTensorsConfig,
    set_seed,
)

import llmcompressor
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.qad import QADModifier
from llmcompressor.utils import load_context
from llmcompressor.utils.dev import get_main_device


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "train", "eval_tools", "output"):
        p.add_argument("--" + key.replace("_", "-"), required=True, type=Path)
    p.add_argument("--arm", choices=["A", "B"], required=True)
    p.add_argument("--control", type=Path, help="A-arm build.json, required for B")
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--length", type=int, default=256)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.eval_tools))
    from inputs import TRAIN, WEIGHTS, digest, windows

    if args.arm == "B" and not args.control:
        p.error("B requires --control path/to/A/build.json")
    device = get_main_device()
    if device.type != args.device:
        raise ValueError(f"OneShot would use {device}, expected {args.device}")
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one GPU with CUDA_VISIBLE_DEVICES")

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if digest(args.model / "model.safetensors") != WEIGHTS:
        raise ValueError("Qwen3-0.6B source weight digest differs")
    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids, train = windows(args.train, TRAIN, tok, args.samples, args.length, args.seed)
    data = Dataset.from_dict(
        {"input_ids": ids.tolist(), "attention_mask": torch.ones_like(ids).tolist()}
    )
    sync()
    start = time.perf_counter()
    with load_context():
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            local_files_only=True,
        )
    sync()
    load_time = time.perf_counter() - start
    scheme = dict(
        targets=["Linear"],
        weights=dict(
            num_bits=4,
            type="int",
            symmetric=True,
            strategy="group",
            group_size=128,
            observer="memoryless_minmax",
        ),
    )
    quantizer = GPTQModifier(
        config_groups={"group_0": scheme},
        ignore=["lm_head"],
        actorder="static",
        block_size=128,
        dampening_frac=0.01,
        batched_quantization=1,
    )
    recipe = [quantizer]
    if args.arm == "B":
        recipe.append(
            QADModifier(num_epochs=1, reobserve_weights=False, lr=2e-6, seed=args.seed)
        )

    # The GPTQ event finishes immediately before QAD sees the subgraph.
    # Both arms execute the same read-only probe inside the measured interval.
    grid = {}
    original = GPTQModifier.on_sequential_epoch_end

    def capture(modifier, state, event, modules, **kw):
        original(modifier, state, event, modules, **kw)
        for module in modules.values():
            if module not in modifier._module_names or not hasattr(
                module, "weight_scale"
            ):
                continue
            name = modifier._module_names[module]
            if name in grid:
                raise RuntimeError(f"Duplicate GPTQ grid capture for {name}")
            manifest = {}
            for field in (
                "weight_scale",
                "weight_zero_point",
                "weight_global_scale",
                "weight_g_idx",
            ):
                tensor = getattr(module, field, None)
                if tensor is not None:
                    raw = (
                        tensor.detach()
                        .cpu()
                        .contiguous()
                        .reshape(-1)
                        .view(torch.uint8)
                        .numpy()
                    )
                    manifest[field] = [
                        str(tensor.dtype),
                        list(tensor.shape),
                        hashlib.sha256(raw).hexdigest(),
                    ]
            grid[name] = manifest

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync()
    start = time.perf_counter()
    with patch.object(GPTQModifier, "on_sequential_epoch_end", capture):
        oneshot(
            model=model,
            processor=tok,
            dataset=data,
            recipe=recipe,
            pipeline="sequential",
            sequential_targets=["Qwen3DecoderLayer"],
            sequential_targets_per_subgraph=1,
            propagate_error=False,
            log_sequential_error=False,
            sequential_offload_device="cpu",
            batch_size=1,
            num_calibration_samples=args.samples,
            max_seq_length=args.length,
            shuffle_calibration_samples=False,
        )
    sync()
    oneshot_time = time.perf_counter() - start
    peak_alloc = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    )
    peak_res = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
    if len(grid) != 196 or not all(
        "weight_scale" in fields for fields in grid.values()
    ):
        raise RuntimeError(f"Incomplete pre-QAD grid capture ({len(grid)} projections)")
    grid_hash = hashlib.sha256(json.dumps(grid, sort_keys=True).encode()).hexdigest()
    (args.output / "grid.json").write_text(
        json.dumps(grid, sort_keys=True, indent=1) + "\n"
    )
    checkout = Path(llmcompressor.__file__).resolve().parents[2]
    sha = subprocess.check_output(
        ["git", "-C", checkout, "rev-parse", "HEAD"], text=True
    ).strip()
    controls = dict(
        source_sha=sha,
        seed=args.seed,
        train=train,
        init_grid_sha256=grid_hash,
        teacher_sha256=WEIGHTS,
        scheme=scheme,
        device=str(device),
    )
    if args.control:
        baseline = json.loads(args.control.read_text())
        differences = [k for k, v in controls.items() if baseline.get(k) != v]
        if baseline["arm"] != "A" or differences:
            raise ValueError(f"Unmatched control {args.control}: {differences}")

    checkpoint = args.output / "packed"
    start = time.perf_counter()
    model.save_pretrained(
        checkpoint,
        save_compressed=True,
        max_shard_size="4GB",
        save_original_format=False,
    )
    tok.save_pretrained(checkpoint)
    sync()
    export_time = time.perf_counter() - start
    del model
    with safe_open(checkpoint / "model.safetensors", framework="pt") as weights:
        packed = [
            k.removesuffix(".weight_packed")
            for k in weights.keys()
            if k.endswith(".weight_packed")
        ]
        if set(packed) != set(grid):
            raise ValueError("Exported projection set differs from observed grids")

    start = time.perf_counter()
    loaded, info = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map={"": device},
        output_loading_info=True,
        quantization_config=CompressedTensorsConfig(dequantize=True),
    )
    sync()
    reload_time = time.perf_counter() - start
    if any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise RuntimeError(f"Incomplete reload: {info}")
    with torch.inference_mode():
        logits = loaded.eval()(ids[:1].to(device), use_cache=False).logits
    if (
        logits.shape != (1, args.length, loaded.config.vocab_size)
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("Reloaded checkpoint failed full-vocabulary forward")
    result = dict(
        **controls,
        arm=args.arm,
        snapshot="c1899de289a04d12100db370d81485cdf75e47ca",
        eval_tools_sha=subprocess.check_output(
            ["git", "-C", args.eval_tools, "rev-parse", "HEAD"], text=True
        ).strip(),
        packages={
            k: version(k)
            for k in ("torch", "transformers", "compressed-tensors", "datasets")
        },
        gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        grid_projections=len(grid),
        packed_projections=len(packed),
        reload_logits_shape=list(logits.shape),
        load_s=load_time,
        oneshot_s=oneshot_time,
        export_s=export_time,
        reload_s=reload_time,
        peak_allocated_bytes=peak_alloc,
        peak_reserved_bytes=peak_res,
        checkpoint_sha256=digest(checkpoint / "model.safetensors"),
    )
    (args.output / "build.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(f"{args.arm} {grid_hash=} {oneshot_time=:.2f} {len(packed)=}")


if __name__ == "__main__":
    main()
