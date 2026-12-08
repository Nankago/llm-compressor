"""Apply explicit RTN to zero-hit expert projections, retaining the raw GPTQ export."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from compressed_tensors.quantization import QuantizationArgs
from compressed_tensors.quantization.lifecycle.forward import quantize
from compressed_tensors.quantization.utils import calculate_qparams

from checkpoint_io import catalog, config, require

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def write_tensor(handle, info, tensor):
    data = tensor.contiguous().view(torch.uint8).numpy().tobytes()
    require(len(data) == info.size and tuple(tensor.shape) == info.shape,
            "replacement and serialized tensor have different dimensions")
    handle.seek(info.start)
    require(handle.write(data) == len(data), "short tensor payload write")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("export", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--finish-existing", action="store_true",
                        help="finish an existing derived copy with an RTN repair manifest")
    args = parser.parse_args()
    torch.set_num_threads(4)
    require(args.output.resolve() != args.export.resolve(), "the raw checkpoint is read-only")
    require(args.output.exists() == args.finish_existing,
            "use a fresh output path or explicitly finish the derived copy")
    source = catalog(args.base)
    target = catalog(args.export)
    profile = json.loads(args.profile.read_text())
    groups = list(config(args.export)["quantization_config"]["config_groups"].values())
    require(len(groups) == 1, "expected a single quantization group")
    weights = QuantizationArgs.model_validate(groups[0]["weights"])
    require(weights.num_bits == 4 and weights.group_size == 128 and weights.symmetric,
            "expected symmetric W4A16 group size 128")
    missing = [
        f"model.layers.{layer['layer']}.mlp.experts.{expert}.{proj}_proj.weight"
        for layer in profile["coverage"]
        for expert, count in layer["expert_rows"].items() if count == 0
        for proj in ("gate", "up", "down")
    ]
    by_shard = defaultdict(list)
    for prefix in missing:
        by_shard[target[prefix + "_packed"].path].append(prefix)
    invalid = []
    with ExitStack() as stack:
        for shard, prefixes in by_shard.items():
            handle = stack.enter_context(safe_open(shard, framework="pt", device="cpu"))
            for prefix in prefixes:
                packed = handle.get_tensor(prefix + "_packed")
                scale = handle.get_tensor(prefix + "_scale")
                zero = packed.flatten()[0].item()
                if ((packed == zero).all() or not torch.isfinite(scale).all() or not (scale > 0).all()):
                    invalid.append(prefix)
    print(f"Detected {len(invalid)} invalid projections among {len(missing)} zero-hit projections", flush=True)
    require(missing, "no zero-hit expert projections")
    if args.finish_existing:
        interim = args.output
        prior = set(json.loads((interim / "rtn_repair.json").read_text())["repaired_projections"])
        require(prior <= set(missing), "derived copy manifest conflicts with current profile")
        require(catalog(interim).keys() == target.keys(), "derived copy tensor catalog differs")
    else:
        interim = args.output.with_name(args.output.name + ".partial")
        shutil.copytree(args.export, interim)
        prior = set()
    with ExitStack() as stack:
        opened_source = {}
        opened_target = {}
        for prefix in (name for name in missing if name not in prior):
            original = source[prefix]
            if original.path not in opened_source:
                opened_source[original.path] = stack.enter_context(
                    safe_open(original.path, framework="pt", device="cpu"),
                )
            weight = opened_source[original.path].get_tensor(prefix)
            ranges = weight.float().reshape(weight.shape[0], -1, weights.group_size)
            scales, zeros = calculate_qparams(ranges.amin(dim=-1), ranges.amax(dim=-1), weights)
            scale_info = target[prefix + "_scale"]
            packed_info = target[prefix + "_packed"]
            scales = scales.to(DTYPES[scale_info.dtype])
            quant = quantize(weight, scales, zeros, weights, dtype=torch.int8)
            packed = pack_to_int32(quant, weights.num_bits)
            for info, value in ((scale_info, scales), (packed_info, packed)):
                if info.path not in opened_target:
                    opened_target[info.path] = stack.enter_context((interim / info.path.name).open("r+b"))
                write_tensor(opened_target[info.path], info, value)
    manifest = interim / "rtn_repair.json.tmp"
    manifest.write_text(json.dumps({
        "method": "symmetric groupwise min-max RTN on original BF16; leave existing GPTQ weights intact",
        "zero_hit_projections": len(missing),
        "invalid_projections_in_raw_export": invalid,
        "repaired_projections": missing,
    }, indent=2) + "\n")
    manifest.replace(interim / "rtn_repair.json")
    if not args.finish_existing:
        interim.rename(args.output)
    print(f"Saved RTN-repaired copy to {args.output}", flush=True)


if __name__ == "__main__":
    main()
