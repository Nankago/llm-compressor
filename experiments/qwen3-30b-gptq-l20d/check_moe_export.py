"""Validate packed expert projections, attention, and unchanged excluded tensors."""
import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from checkpoint_io import catalog, config, expect_tensor, require, same_bytes

ATTN = re.compile(r"model\.layers\.\d+\.self_attn\.[qkvo]_proj\.weight")
EXPERT = re.compile(r"(model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.weight")
SCALES = {"BF16": 2, "F16": 2, "F32": 4}


def check(base, export):
    bf_cfg, out_cfg = config(base), config(export)
    require(bf_cfg["model_type"] == out_cfg["model_type"] == "qwen3_moe", "model family mismatch")
    require("quantization_config" not in bf_cfg, "source must be BF16")
    layers = bf_cfg["num_hidden_layers"]
    num_experts = bf_cfg.get("num_experts", bf_cfg.get("num_local_experts"))
    require(layers == out_cfg["num_hidden_layers"] and num_experts is not None
            and num_experts == out_cfg.get("num_experts", out_cfg.get("num_local_experts")),
            "layer or expert count changed")
    qc = out_cfg["quantization_config"]
    require(qc["quant_method"] == "compressed-tensors" and qc["format"] == "pack-quantized"
            and qc["quantization_status"] == "compressed" and qc.get("kv_cache_scheme") is None,
            "unexpected quantization format, method, status, or KV cache quantization")
    ignored = {"lm_head"} | {f"model.layers.{i}.mlp.gate" for i in range(layers)}
    require(set(qc["ignore"]) == ignored, "effective router/head exclusion list differs from recipe")
    require(len(qc["config_groups"]) == 1, "expected one W4A16 group")
    for group in qc["config_groups"].values():
        require(group["targets"] == ["Linear"] and group["format"] == "pack-quantized",
                "unexpected group targets or format")
        w = group["weights"]
        require(w["dynamic"] is False, "weights should use fixed scales")
        require(group.get("input_activations") is None and group.get("output_activations") is None,
                "unexpected activation quantization")
        require((w["num_bits"], w["group_size"], w["strategy"], w["symmetric"], w["type"], w["actorder"])
                == (4, 128, "group", True, "int", "static"), "W4A16 config differs from recipe")
    source, target = catalog(base), catalog(export)
    attention, source_experts = {}, defaultdict(dict)
    consumed = set()
    for name, item in source.items():
        match = EXPERT.fullmatch(name)
        if match:
            prefix, expert, projection = match.groups()
            source_experts[prefix][int(expert), projection] = item.shape
            consumed.add(name)
        elif ATTN.fullmatch(name):
            attention[name.removesuffix(".weight")] = item.shape
            consumed.add(name)
    require(len(attention) == layers * 4 and len(source_experts) == layers, "source tensor count mismatch")
    expected = dict(attention)
    layouts = set()
    for prefix, projections in source_experts.items():
        require(set(projections) == {
            (index, name) for index in range(num_experts) for name in ("gate", "up", "down")
        }, f"source expert list mismatch: {prefix}")
        if f"{prefix}.gate_up_proj.weight_packed" in target:
            gate_rows, gate_cols = projections[0, "gate"]
            down_rows, down_cols = projections[0, "down"]
            for (index, name), shape in projections.items():
                reference = (down_rows, down_cols) if name == "down" else (gate_rows, gate_cols)
                require(shape == reference, f"inconsistent source shape: {prefix}.{index}.{name}")
            expected[f"{prefix}.gate_up_proj"] = (num_experts, 2 * gate_rows, gate_cols)
            expected[f"{prefix}.down_proj"] = (num_experts, down_rows, down_cols)
            layouts.add("fused")
        else:
            for (index, name), shape in projections.items():
                expected[f"{prefix}.{index}.{name}_proj"] = shape
            layouts.add("per-expert")
    writes = set()
    reads = defaultdict(list)
    for module, shape in expected.items():
        cols = shape[-1]
        packed = (*shape[:-1], math.ceil(cols / 8))
        scales = (*shape[:-1], math.ceil(cols / 128))
        packed_name, scale_name = f"{module}.weight_packed", f"{module}.weight_scale"
        weight = expect_tensor(target, packed_name, {"I32"}, packed, {"I32": 4 * math.prod(packed)})
        scale = expect_tensor(target, scale_name, set(SCALES), scales, {
            dtype: size * math.prod(scales) for dtype, size in SCALES.items()
        })
        writes.update((packed_name, scale_name))
        reads[scale.path].append((scale_name, None))
        if ".experts." in module:
            reads[weight.path].append((packed_name, "packed_expert"))
        shape_name = f"{module}.weight_shape"
        if len(shape) == 2:
            entry = expect_tensor(target, shape_name, {"I64"}, (2,), {"I64": 16})
        elif shape_name in target:
            entry = target[shape_name]
            require(entry.dtype == "I64" and entry.shape in ((2,), (3,), (num_experts, 2)),
                    f"unexpected fused shape metadata: {module}")
        else:
            continue
        writes.add(shape_name)
        reads[entry.path].append((shape_name, shape))
    for shard, checks in reads.items():
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for name, expected_value in checks:
                value = handle.get_tensor(name)
                if expected_value == "packed_expert":
                    matrices = value.reshape(-1, *value.shape[-2:])
                    require(bool((matrices.amin(dim=(-1, -2)) != matrices.amax(dim=(-1, -2))).all()),
                            f"uniform packed expert detected: {name}")
                elif expected_value is None:
                    require(bool(torch.isfinite(value).all() and (value > 0).all()), f"invalid scales: {name}")
                else:
                    require(
                        value.tolist() in (list(expected_value), list(expected_value[-2:]),
                                           [list(expected_value[-2:])] * num_experts),
                        f"unexpected original shape values: {name}",
                    )
    unchanged = set(source) - consumed
    expected_exclusions = {"model.embed_tokens.weight", "lm_head.weight"}
    expected_exclusions |= {f"model.layers.{i}.mlp.gate.weight" for i in range(layers)}
    require(expected_exclusions <= unchanged, "source router or embedding/head payload missing")
    for name in sorted(unchanged):
        require(name in target, f"missing untargeted tensor: {name}")
        a, b = source[name], target[name]
        require(a.dtype == b.dtype and a.shape == b.shape and same_bytes(a, b),
                f"untargeted tensor changed: {name}")
    require(set(target) == writes | unchanged, f"unplanned export keys: {sorted(set(target) - writes - unchanged)[:16]}")
    return {
        "layers": layers, "experts_per_layer": num_experts, "layouts": sorted(layouts),
        "expert_projections": layers * num_experts * 3,
        "packed_weight_records": len(expected), "byte_identical_exclusions": len(unchanged),
        "base_tensor_bytes": sum(item.size for item in source.values()),
        "export_tensor_bytes": sum(item.size for item in target.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(check(args.base, args.export), indent=2))
