"""Run LLMC GPTQ with routed-only Qwen3-MoE calibration."""

import argparse
import hashlib
import inspect
import json
import os
import time
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from compressed_tensors.offload import init_dist
from datasets import Dataset
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier, base as gptq_base
from llmcompressor.utils import load_context


def calibration(model_path, tokens_path, samples, sequence_length):
    rows = np.load(tokens_path, allow_pickle=False, mmap_mode="r")
    if rows.ndim != 2 or rows.dtype != np.int64 or not (
        0 < samples <= rows.shape[0] and 0 < sequence_length <= rows.shape[1]
    ):
        raise ValueError(f"Requested {samples}×{sequence_length} from {rows.shape}, {rows.dtype}")
    values = np.ascontiguousarray(rows[:samples, :sequence_length])
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if int(values.min()) < 0 or int(values.max()) >= config.vocab_size:
        raise ValueError("Calibration token IDs exceed the model vocabulary")
    dataset = Dataset.from_dict(
        {"input_ids": values.tolist(), "attention_mask": np.ones_like(values).tolist()}
    )
    return config, dataset, hashlib.sha256(values.tobytes()).hexdigest()


def validate_checkpoint(model_path):
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(model_path / shard, framework="pt", device="cpu") as handle:
            expected = {key for key, filename in index["weight_map"].items() if filename == shard}
            if set(handle.keys()) != expected:
                raise ValueError(f"Checkpoint index does not match {shard}")


def timed_stages(cuda):
    counters = Counter()
    stages = (
        (GPTQModifier, "_reduce_hessian_to_target_rank", "reduce"),
        (GPTQModifier, "compress_module_list", "solve"),
        (gptq_base, "broadcast_qparams_and_cleanup", "broadcast"),
    )

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def instrument(function, stage):
        @wraps(function)
        def measure(*args, **kwargs):
            sync()
            start = time.perf_counter()
            if stage == "reduce":
                modifier, modules, owners = args
                rank = dist.get_rank()
                for module in modules:
                    if owners[module] != rank:
                        hessian = modifier._hessians[module]
                        count = modifier._num_samples[module]
                        counters["logical_hessian_send_bytes"] += (
                            hessian.numel() * hessian.element_size() + count.numel() * count.element_size()
                        )
            elif stage == "solve":
                counters["solved_modules"] += len(args[1])
            result = function(*args, **kwargs)
            sync()
            counters[f"{stage}_seconds"] += time.perf_counter() - start
            counters[f"{stage}_calls"] += 1
            return result

        return measure

    stack = ExitStack()
    for owner, attribute, stage in stages:
        stack.enter_context(patch.object(owner, attribute, instrument(getattr(owner, attribute), stage)))
    return stack, counters


def run(args, device, rank, world_size, config, dataset, token_sha):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = False

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    started = time.perf_counter()
    if cuda:
        with load_context():
            model = AutoModelForCausalLM.from_pretrained(
                args.model, device_map="auto_offload", dtype=torch.bfloat16,
                attn_implementation="eager", local_files_only=True,
            )
    else:
        config.hidden_size = 128
        config.intermediate_size = 128
        config.num_hidden_layers = 1
        config.num_attention_heads = 4
        config.num_key_value_heads = 2
        config.num_local_experts = 4
        config.num_experts_per_tok = 2
        config.attention_multiplier = (config.hidden_size // config.num_attention_heads) ** -0.5
        model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    load_s = time.perf_counter() - started
    model.eval()
    model.config.output_router_logits = model.config.use_cache = False
    recipe = GPTQModifier(
        scheme="W4A16", targets="Linear", ignore=["lm_head", r"re:.*\.gate$"],
        batched_quantization="auto", block_size=128, dampening_frac=0.01,
        weight_observer="memoryless_minmax",
    )

    if dist.is_initialized():
        dist.barrier()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    timer, counters = timed_stages(cuda) if args.profile else (ExitStack(), Counter())
    start = time.perf_counter()
    with timer:
        oneshot(
            model=model, tokenizer=tokenizer, recipe=recipe, dataset=dataset,
            pipeline="sequential", sequential_targets_per_subgraph=1,
            sequential_offload_device="cpu", batch_size=1,
            num_calibration_samples=args.samples, max_seq_length=args.sequence_length,
            shuffle_calibration_samples=False, moe_calibrate_all_experts=False,
            propagate_error=True, log_sequential_error=False, tie_word_embeddings=False,
        )
        if cuda:
            torch.cuda.synchronize(device)
    oneshot_s = time.perf_counter() - start
    allocated = torch.cuda.max_memory_allocated(device) if cuda else None
    reserved = torch.cuda.max_memory_reserved(device) if cuda else None
    export_started = time.perf_counter()
    model.save_pretrained(args.output / "export", save_compressed=True, save_original_format=False)
    if rank == 0:
        tokenizer.save_pretrained(args.output / "export")
    if dist.is_initialized():
        dist.barrier()
    result = {
        "mode": config.model_type,
        "rank": rank,
        "world_size": world_size,
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "gpu_bytes": torch.cuda.get_device_properties(device).total_memory if cuda else None,
        "model": str(args.model),
        "llmcompressor_source": str(Path(inspect.getfile(GPTQModifier)).resolve()),
        "samples_global": args.samples,
        "sequence_length": args.sequence_length,
        "token_ids_sha256": token_sha,
        "dataset_fingerprint": dataset._fingerprint,
        "load_seconds": load_s,
        "oneshot_seconds": oneshot_s,
        "export_seconds": time.perf_counter() - export_started,
        "peak_allocated_bytes": allocated,
        "peak_reserved_bytes": reserved,
        "synchronized_stages": args.profile,
        "stages": dict(counters),
        "versions": {name: version(name) for name in ("torch", "transformers", "compressed-tensors")},
    }
    (args.output / f"rank-{rank}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--profile", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--tiny-cpu", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config, dataset, token_sha = calibration(args.model, args.tokens, args.samples, args.sequence_length)
    if args.preflight:
        validate_checkpoint(args.model)
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        report = {
            "weight_shards": "index verified",
            "samples": len(dataset),
            "sequence_length": args.sequence_length,
            "token_ids_sha256": token_sha,
            "tokenizer_vocab_size": len(tokenizer),
            "nccl_in_torch_build": dist.is_nccl_available(),
        }
        if args.output is not None:
            (args.output / "preflight.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        return

    if args.output is None:
        parser.error("--output is required for calibration")
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    if world_size not in (1, 2) or args.samples % world_size:
        parser.error("Use one or two ranks with equal calibration partitions")
    if args.tiny_cpu and world_size != 1:
        parser.error("--tiny-cpu runs in a single process")
    device = torch.device("cpu" if args.tiny_cpu else f"cuda:{local_rank}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world_size > 1:
        init_dist()
    try:
        run(args, device, local_rank, world_size, config, dataset, token_sha)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
