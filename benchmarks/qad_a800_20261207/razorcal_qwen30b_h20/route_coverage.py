"""Count the actual Top-K assignments per domain in Qwen3-30B-A3B."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel


def layer_summary(totals):
    p = np.quantile(totals, [0.05, 0.10, 0.50, 0.95], axis=1)
    return {
        "min": totals.min(axis=1).tolist(),
        "p05": p[0].tolist(),
        "p10": p[1].tolist(),
        "median": p[2].tolist(),
        "p95": p[3].tolist(),
        "zero": (totals == 0).sum(axis=1).tolist(),
        "at_most": {str(cap): (totals <= cap).sum(axis=1).tolist() for cap in [128, 256, 512, 1024]},
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "pack", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    array = np.load(args.pack, allow_pickle=False)
    meta = json.loads(args.pack.with_suffix(".json").read_text())
    assert list(array.shape) == meta["shape"] == [128, 256]
    assert hashlib.sha256(array.tobytes()).hexdigest() == meta["sha256"]
    domains = sorted(meta["tokens"])
    domain_ids = {d: i for i, d in enumerate(domains)}
    token_domains = torch.tensor(
        [domain_ids[domain] for _, domain, count in meta["selected_rows"] for _ in range(count)],
        dtype=torch.int64, device="cuda",
    ).view(*array.shape)
    assert token_domains.numel() == array.size
    config = json.loads((args.model / "config.json").read_text())
    experts, top_k = config["num_experts"], config["num_experts_per_tok"]
    load_start = time.monotonic()
    model = AutoModel.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True,
    ).eval().to("cuda")
    torch.cuda.synchronize()
    load_seconds = time.monotonic() - load_start
    print(f"Loaded {len(model.layers)} layers in {load_seconds:.1f} s", flush=True)
    counts = torch.zeros(
        (len(model.layers), len(domains) * experts), dtype=torch.int64, device="cuda"
    )
    ids = torch.from_numpy(array).cuda()
    offsets = None

    def make_hook(layer_id):
        def hook(_module, _args, output):
            expert_ids = output[2]
            assert expert_ids.shape == (offsets.shape[0], top_k)
            bins = torch.bincount(
                (expert_ids + offsets).reshape(-1), minlength=len(domains) * experts,
            )
            counts[layer_id] += bins
        return hook

    handles = [layer.mlp.gate.register_forward_hook(make_hook(i)) for i, layer in enumerate(model.layers)]
    start = time.monotonic()
    try:
        for i in range(0, len(array), args.batch_size):
            batch = slice(i, i + args.batch_size)
            offsets = token_domains[batch].reshape(-1, 1) * experts
            model(input_ids=ids[batch], use_cache=False)
            if i % 32 == 0:
                torch.cuda.synchronize()
                print(f"Processed {min(i + args.batch_size, len(array))}/{len(array)} rows", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    torch.cuda.synchronize()
    counts = counts.cpu().numpy().reshape(len(model.layers), len(domains), experts)
    domain_totals = [meta["tokens"][d] * top_k for d in domains]
    assert np.all(counts.sum(axis=-1) == np.asarray(domain_totals)[None, :])
    totals = counts.sum(axis=1)
    result = {
        "seed": meta["seed"],
        "mode": meta["mode"],
        "input_sha256": meta["sha256"],
        "model_type": config["model_type"],
        "attention": "sdpa",
        "dtype": "bfloat16",
        "shape": list(array.shape),
        "batch_size": args.batch_size,
        "router_top_k": top_k,
        "domains": domains,
        "tokens_by_domain": meta["tokens"],
        "counts_by_layer_domain_expert": counts.tolist(),
        "counts_by_layer_expert": totals.tolist(),
        "layer_summary": layer_summary(totals),
        "seconds": {
            "load": load_seconds,
            "forward": time.monotonic() - start,
        },
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    args.out.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print("Wrote coverage for all layers", flush=True)


if __name__ == "__main__":
    main()
