"""Calibrate dense Qwen3 blocks sequentially and export packed INT4 weights."""

import argparse
import contextlib
import hashlib
import json
import resource
import time
from pathlib import Path

import torch
from activation import READERS
from build import run_layer
from compressed_tensors.compressors.pack_quantized import (
    PackedQuantizationCompressor as Packed,
)
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationConfig,
    QuantizationScheme,
)
from inputs import TRAIN, WEIGHTS, digest, windows
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from weights import fisher, gram, permutation, tensor_hash

from llmcompressor.modifiers.gptq.gptq_quantize import quantize_weight
from llmcompressor.observers.min_max import MemorylessMinMaxObserver


@contextlib.contextmanager
def stage(log, key, device):
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    yield
    if device == "cuda":
        torch.cuda.synchronize()
    log[key] = {
        "s": time.perf_counter() - t,
        "allocated": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "reserved": torch.cuda.max_memory_reserved() if device == "cuda" else None,
    }


@torch.inference_mode()
def build(args):
    torch.set_float32_matmul_precision("highest")
    log = {}
    if digest(args.model / "model.safetensors") != WEIGHTS:
        raise ValueError("Unexpected source weights")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids, meta = windows(args.train, TRAIN, tok, args.samples, args.length, args.seed)
    model, info = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Incomplete pretrained model: {info}")
    model.eval().to(args.device)
    if model.config.model_type != "qwen3" or model.model.has_sliding_layers:
        raise ValueError("Expected full-attention Qwen3")
    groups = {n for group in READERS for n in group}
    for block in model.model.layers:
        if groups != {
            n for n, m in block.named_modules() if isinstance(m, torch.nn.Linear)
        }:
            raise ValueError("Unexpected decoder projection coverage")
    if args.out.exists():
        raise FileExistsError(args.out)
    qargs = QuantizationArgs(
        num_bits=4,
        type="int",
        symmetric=True,
        strategy="group",
        group_size=128,
        actorder="static",
        observer="memoryless_minmax",
    )
    scheme = QuantizationScheme(
        targets=["Linear"], weights=qargs, format="pack-quantized"
    )

    ids = ids.to(args.device)
    teacher_info = {}
    w = None
    if args.arm in ("B", "C"):
        with stage(log, "teacher", args.device):
            w = fisher(model, ids.split(args.batch))
            if args.arm == "C":
                order = permutation(len(w))
                w = w.index_select(0, order.to(args.device))
                teacher_info["permutation"] = order.tolist()
        teacher_info["hash"] = tensor_hash(w)
        teacher_info["mean"] = w.mean().item()
        teacher_info["quantiles"] = w.quantile(
            torch.tensor(
                [0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0], device=w.device
            )
        ).tolist()
    elif args.arm == "ones":
        w = torch.ones_like(ids, dtype=torch.float32)
    packed = {}
    probe = {}
    with stage(log, "gptq", args.device):
        student = model.model.embed_tokens(ids)
        for index, block in enumerate(model.model.layers):
            _, sf = run_layer(block, student, model, args.batch, True)
            for group in READERS:
                features = sf.pop(group[0])
                h, count = gram(features, block.get_submodule(group[0]), w)
                if index == 0 and group == READERS[0]:
                    probe = {
                        "samples": count.item(),
                        "trace": h.trace().item(),
                        "sha256": tensor_hash(h),
                    }
                for name in group:
                    mod = block.get_submodule(name)
                    fitted = mod.weight
                    qp = MemorylessMinMaxObserver("weight", qargs)(fitted).get_qparams()
                    scale = qp["scale"]
                    q, _, fallback = quantize_weight(
                        fitted.float().unsqueeze(0),
                        h.clone().unsqueeze(0),
                        scale.unsqueeze(0),
                        qp["zero_point"].unsqueeze(0),
                        None,
                        qargs,
                        128,
                        0.01,
                    )
                    if fallback.any():
                        raise ArithmeticError("Unexpected GPTQ RTN fallback")
                    value = q[0].to(mod.weight.dtype)
                    state = Packed.compress(
                        {"weight": value, "weight_scale": scale}, scheme
                    )
                    if not torch.equal(
                        Packed.decompress(state, scheme)["weight"], value
                    ):
                        raise ValueError(
                            "Packed codes/scales do not reproduce the fitted weight"
                        )
                    mod.weight.copy_(value)
                    prefix = f"model.layers.{index}.{name}"
                    for suffix, tensor in state.items():
                        packed[f"{prefix}.{suffix}"] = tensor.cpu().contiguous()
            student, _ = run_layer(block, student, model, args.batch, False)
            del sf, features, h
    with stage(log, "export", args.device):
        ignore = {
            k.removesuffix(".weight_packed") + ".weight"
            for k in packed
            if k.endswith(".weight_packed")
        }
        if len(ignore) != 7 * len(model.model.layers):
            raise AssertionError("Missing quantized projections")
        first_hash = hashlib.sha256()
        for key, value in sorted(packed.items()):
            if key.startswith("model.layers.0."):
                first_hash.update(key.encode())
                first_hash.update(value.view(torch.uint8).numpy().tobytes())
        if (
            model.lm_head.weight.data_ptr()
            != model.model.embed_tokens.weight.data_ptr()
        ):
            raise AssertionError("Expected tied embeddings")
        for key, value in model.state_dict().items():
            if key not in ignore and key != "lm_head.weight":
                packed[key] = value.cpu().contiguous()
        args.out.mkdir(parents=True)
        save_file(
            packed, str(args.out / "model.safetensors"), metadata={"format": "pt"}
        )
        model.config.quantization_config = QuantizationConfig(
            config_groups={"group_0": scheme},
            format="pack-quantized",
            quantization_status="compressed",
            ignore=["lm_head"],
        ).model_dump(mode="json")
        model.config.save_pretrained(args.out)
        tok.save_pretrained(args.out)
    result = dict(
        arm=args.arm,
        device=args.device,
        train=meta,
        teacher=teacher_info,
        probe=probe,
        phases=log,
        total_s=sum(v["s"] for v in log.values()),
        packed_projections=len(ignore),
        alpha=0,
        float_prefix=False,
        sweep=False,
        first_block_sha256=first_hash.hexdigest(),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        checkpoint_sha256=digest(args.out / "model.safetensors"),
    )
    (args.out / "build.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "train", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--arm", choices=("A", "B", "C", "ones"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--length", type=int, default=256)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    build(p.parse_args())
