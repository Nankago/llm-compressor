"""Compare every exported tensor, including shape, dtype and raw value bits."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open


def signature(tensor):
    t = tensor.detach().cpu().contiguous()
    raw = t.reshape(-1).view(torch.uint8).numpy()
    return [str(t.dtype), list(t.shape), hashlib.sha256(raw).hexdigest()]


def fingerprint(path):
    tensors, files = {}, {}
    for shard in sorted(path.glob("*.safetensors")):
        with shard.open("rb") as stream:
            files[shard.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        with safe_open(shard, framework="pt", device="cpu") as src:
            for key in src.keys():
                if key in tensors:
                    raise ValueError(f"Duplicate tensor {key}")
                tensors[key] = signature(src.get_tensor(key))
    if not any(k.endswith(".weight_packed") for k in tensors):
        raise ValueError(f"Missing packed weights in {path}")
    return tensors, files


def compare(left_path, right_path, manifest_path=None):
    left, left_files = fingerprint(left_path)
    right, right_files = fingerprint(right_path)
    mismatch = [
        k for k in sorted(left.keys() | right.keys()) if left.get(k) != right.get(k)
    ]
    grouped = defaultdict(dict)
    for name, signature in sorted(left.items()):
        grouped[name.rsplit(".", 1)[-1]][name] = signature
    # One shared signature per equal tensor; retain both sides for any difference.
    manifest = json.dumps(
        {"base": left, "candidate_differences": {k: right.get(k) for k in mismatch}},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    if manifest_path is not None:
        manifest_path.write_bytes(gzip.compress(manifest, mtime=0))
    return {
        "tensors": len(left),
        "tensor_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "mismatch": mismatch,
        "left_files": left_files,
        "right_files": right_files,
        "groups": {
            group: {
                "count": len(items),
                "sha256": hashlib.sha256(
                    json.dumps(items, sort_keys=True).encode()
                ).hexdigest(),
            }
            for group, items in grouped.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "candidate", "output"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--manifest", type=Path, help="Write per-tensor signatures as JSON.gz"
    )
    a = p.parse_args()
    result = compare(a.base, a.candidate, a.manifest)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    if result["mismatch"]:
        raise SystemExit(f"{len(result['mismatch'])} different tensors")
