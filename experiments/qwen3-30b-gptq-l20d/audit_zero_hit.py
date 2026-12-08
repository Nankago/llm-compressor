"""Inspect actual decoded weights for the routed baseline's zero-hit experts."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from safetensors import safe_open
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
from compressed_tensors.quantization import QuantizationArgs
from compressed_tensors.quantization.lifecycle.forward import dequantize

from checkpoint_io import catalog, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("profile", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    weights = QuantizationArgs.model_validate(
        next(iter(config(args.export)["quantization_config"]["config_groups"].values()))["weights"]
    )
    coverage = json.loads(args.profile.read_text())["coverage"]
    zero_hit = [
        f"model.layers.{row['layer']}.mlp.experts.{expert}.{part}_proj"
        for row in coverage for expert, count in row["expert_rows"].items() if count == 0
        for part in ("gate", "up", "down")
    ]
    tensors = catalog(args.export)
    audits = {}
    for module in zero_hit:
        packed_key, scale_key, shape_key = (
            f"{module}.weight_{suffix}" for suffix in ("packed", "scale", "shape")
        )
        with safe_open(tensors[packed_key].path, framework="pt", device="cpu") as reader:
            packed = reader.get_tensor(packed_key)
        with safe_open(tensors[scale_key].path, framework="pt", device="cpu") as reader:
            scale = reader.get_tensor(scale_key)
        with safe_open(tensors[shape_key].path, framework="pt", device="cpu") as reader:
            shape = torch.Size(reader.get_tensor(shape_key).tolist())
        integers = unpack_from_int32(packed, weights.num_bits, shape)
        decoded = dequantize(integers, scale, args=weights, dtype=torch.float32)
        finite_scales = scale[torch.isfinite(scale)]
        finite_decoded = decoded[torch.isfinite(decoded)]
        audits[module] = {
            "packed_uniform": bool((packed == packed.flatten()[0]).all()),
            "scale_total": scale.numel(),
            "scale_zero": int((scale == 0).sum()),
            "scale_nonfinite": scale.numel() - finite_scales.numel(),
            "scale_min_finite": float(finite_scales.min()) if finite_scales.numel() else None,
            "scale_max_finite": float(finite_scales.max()) if finite_scales.numel() else None,
            "decoded_total": decoded.numel(),
            "decoded_zero": int((decoded == 0).sum()),
            "decoded_nonfinite": decoded.numel() - finite_decoded.numel(),
            "decoded_max_abs_finite": float(finite_decoded.abs().max()) if finite_decoded.numel() else None,
        }
    counts = Counter()
    for row in audits.values():
        counts["uniform_packed_projections"] += row["packed_uniform"]
        counts["projections_with_zero_scales"] += row["scale_zero"] > 0
        counts["projections_with_all_zero_scales"] += row["scale_zero"] == row["scale_total"]
        counts["projections_with_nonfinite_scales"] += row["scale_nonfinite"] > 0
        counts["all_zero_decoded_projections"] += row["decoded_zero"] == row["decoded_total"]
        counts["projections_with_nonfinite_decoded_values"] += row["decoded_nonfinite"] > 0
    print(json.dumps({"projections": len(zero_hit), "totals": dict(counts), "details": audits}, indent=2))


if __name__ == "__main__":
    main()
