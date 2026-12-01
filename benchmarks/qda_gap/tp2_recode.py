"""Build a TP2-targeted Qwen3 RTN export using the existing FP8 selector."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from compressed_tensors.compressors.pack_quantized.helpers import (
    pack_to_int32,
    unpack_from_int32,
)
from recode import recode
from safetensors import safe_open
from safetensors.torch import save_file


@torch.inference_mode()
def build(source, stock, whole, output, device):
    # QKV, gate and up split output rows. A row's complete set of scales is
    # local on its rank, including replicated KV heads. Only o/down split K.
    counts = {}
    whole_control_differences = 0
    with (
        safe_open(source / "model.safetensors", framework="pt") as fp,
        safe_open(stock / "model.safetensors", framework="pt") as baseline,
        safe_open(whole / "model.safetensors", framework="pt") as full,
    ):
        assert set(full.keys()) == set(baseline.keys())
        state = {}
        for name in full.keys():
            state[name] = full.get_tensor(name)
            if not name.endswith(".weight_packed"):
                if not torch.equal(state[name], baseline.get_tensor(name)):
                    raise ValueError(
                        f"Stock and whole-layer RTN differ outside codes: {name}"
                    )
                continue
            if not name.endswith((".o_proj.weight_packed", ".down_proj.weight_packed")):
                continue
            prefix = name.removesuffix("weight_packed")
            orig = fp.get_tensor(prefix + "weight").to(device)
            scale = full.get_tensor(prefix + "weight_scale").to(device)
            stock_codes = unpack_from_int32(
                baseline.get_tensor(name).to(device), 4, orig.shape
            )
            full_codes = unpack_from_int32(state[name].to(device), 4, orig.shape)
            assert orig.size(1) % 256 == 0 and scale.size(1) == orig.size(1) // 128
            whole_recomputed, _ = recode(orig, scale, stock_codes, "product")
            whole_control_differences += int((whole_recomputed != full_codes).sum())
            inputs = zip(
                orig.chunk(2, dim=1),
                scale.chunk(2, dim=1),
                stock_codes.chunk(2, dim=1),
                strict=True,
            )
            local = torch.cat(
                [
                    recode(w.contiguous(), s.contiguous(), old.contiguous(), "product")[
                        0
                    ]
                    for w, s, old in inputs
                ],
                dim=1,
            )
            state[name] = pack_to_int32(local, 4).cpu()
            assert torch.equal(
                unpack_from_int32(state[name].to(device), 4, orig.shape), local
            )
            counts[name] = {
                "compared": local.numel(),
                "changed": int((local != full_codes).sum()),
            }
        assert len(counts) == 56 and sum(v["changed"] for v in counts.values()) > 0
        if device == "cuda" and whole_control_differences:
            raise ValueError(
                f"Whole-layer GPU code mismatches: {whole_control_differences}"
            )
        output.mkdir(exist_ok=False)
        save_file(state, output / "model.safetensors", metadata=full.metadata())
    for item in whole.iterdir():
        if item.is_file() and item.suffix != ".safetensors":
            shutil.copyfile(item, output / item.name)
    return dict(
        whole_control_differences=whole_control_differences,
        device=device,
        compared=sum(v["compared"] for v in counts.values()),
        changed=sum(v["changed"] for v in counts.values()),
        modules=counts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "stock", "whole", "output", "audit"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    audit = build(args.source, args.stock, args.whole, args.output, args.device)
    args.audit.write_text(json.dumps(audit, indent=2) + "\n")
