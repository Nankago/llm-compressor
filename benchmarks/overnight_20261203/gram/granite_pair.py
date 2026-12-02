"""Run one Granite W4A16 arm from its selected source checkout."""

import argparse
import hashlib
import json
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

import llmcompressor
from llmcompressor import oneshot
from llmcompressor.modeling.moe.linearize import get_linearized_moes, linearize_moe
from llmcompressor.modifiers.gptq import GPTQModifier


SHARDS = {
    "model-00001-of-00002.safetensors":
        "6933b6375074dc6cc4c0b98c9e126cd5fc899ef0cd80db0a932a232c6393c9cd",
    "model-00002-of-00002.safetensors":
        "271870f88e36f28ca87e86e11fa971b0b3e268fb9ac4495d42c66fdd1bc9d060",
}
TOKENS = "9784cb0bc0b32cfa39a4714d5e5270f376993cc219cc37ebb258b7977f65cc6d"
GROUPS = "ff936d8c4d6ecb7e5c13c5f7bcad1cf1dbf996eb5940dbbaca7b5d839861aaa8"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--tokens", required=True, type=Path)
    p.add_argument("--expected-sha", required=True)
    p.add_argument("--device", required=True, choices=("cpu", "cuda"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    src = Path(llmcompressor.__file__).resolve()
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=src.parent,
                                  text=True).strip()
    assert sha == args.expected_sha, (src, sha)
    cuda = args.device == "cuda"
    assert torch.cuda.device_count() == int(cuda)
    if cuda:
        torch.cuda.set_per_process_memory_fraction(0.045, 0)
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    for name, expected in SHARDS.items():
        with (args.model / name).open("rb") as shard:
            assert hashlib.file_digest(shard, "sha256").hexdigest() == expected
    rows = np.load(args.tokens, allow_pickle=False)
    assert rows.shape == (64, 1024) and rows.dtype == np.dtype("<i8")
    assert hashlib.sha256(rows.tobytes()).hexdigest() == TOKENS
    data = DataLoader([{"input_ids": r, "attention_mask": torch.ones_like(r)}
                       for r in torch.from_numpy(rows)])
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model, info = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="eager", output_loading_info=True,
    )
    assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys",
                                        "mismatched_keys", "error_msgs")), info
    model.eval()
    model.config.output_router_logits = model.config.use_cache = False
    linearize_moe(model)
    assert len(get_linearized_moes(model)) == model.config.num_hidden_layers
    load_s = time.perf_counter() - start
    recipe = GPTQModifier(
        scheme="W4A16", targets="Linear", ignore=["lm_head", r"re:.*\.gate$"],
        batched_quantization="auto", block_size=128, dampening_frac=0.01,
        weight_observer="imatrix_mse",
    )
    groups = []
    epoch_end = GPTQModifier.on_sequential_epoch_end

    def record_group(mod, state, event, modules, **kwargs):
        groups.append(list(modules))
        return epoch_end(mod, state, event, modules, **kwargs)

    with patch.object(GPTQModifier, "on_sequential_epoch_end", record_group):
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        oneshot(
            model=model, tokenizer=tokenizer, recipe=recipe, dataset=data,
            pipeline="sequential", sequential_targets_per_subgraph=1,
            sequential_offload_device="cpu", batch_size=1, num_calibration_samples=64,
            max_seq_length=1024, shuffle_calibration_samples=False,
            moe_calibrate_all_experts=True, propagate_error=True,
            log_sequential_error=False, tie_word_embeddings=False,
        )
        if cuda:
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - start
    allocated = torch.cuda.max_memory_allocated() if cuda else None
    reserved = torch.cuda.max_memory_reserved() if cuda else None
    groups_sha = hashlib.sha256(json.dumps(groups).encode()).hexdigest()
    assert len(groups) == 25 and groups_sha == GROUPS, (len(groups), groups_sha)
    start = time.perf_counter()
    model.save_pretrained(args.output / "export", save_compressed=True,
                          save_original_format=False)
    tokenizer.save_pretrained(args.output / "export")
    if cuda:
        torch.cuda.synchronize()
    result = dict(
        source=sha, module=str(src), device=args.device, threads=args.threads,
        gpu=torch.cuda.get_device_name(0) if cuda else None,
        model_sha256=SHARDS, token_sha256=TOKENS, groups_sha256=groups_sha,
        groups=len(groups), model_revision="408b6e90baab8cf24f4aa9f8e19703ffa0a53b29",
        load_and_linearize_s=load_s, oneshot_s=wall_s, allocated_bytes=allocated,
        reserved_bytes=reserved, export_s=time.perf_counter() - start,
        versions={k: version(k) for k in ("torch", "transformers", "compressed-tensors",
                                          "accelerate", "datasets", "safetensors")},
    )
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
