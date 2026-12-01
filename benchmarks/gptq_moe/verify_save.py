"""Repeat gram_integration.py with a post-timing check at the safetensors writer.

Usage: python verify_save.py --export CHECKPOINT --output RESULT.json ...
The remaining arguments are those of gram_integration.py.
"""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import gram_integration
from compare_exports import signature
from safetensors import safe_open
from transformers import modeling_utils


def main():
    records = []
    save = modeling_utils.safe_save_file

    def checked_save(tensors, filename, **kwargs):
        before = {name: signature(tensor) for name, tensor in tensors.items()}
        save(tensors, filename, **kwargs)
        with safe_open(filename, framework="pt", device="cpu") as shard:
            after = {name: signature(shard.get_tensor(name)) for name in shard.keys()}
        different = [
            k
            for k in sorted(before.keys() | after.keys())
            if before.get(k) != after.get(k)
        ]
        manifest = json.dumps(
            {"base": before, "candidate_differences": {}},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        records.append(
            {
                "tensors": len(before),
                "before_write_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                "immediate_read_mismatches": different,
                "embedding_sha256": before["model.embed_tokens.weight"][-1],
            }
        )
        if different:
            raise ValueError(
                f"Writer round trip changed {len(different)} tensors: {different[:5]}"
            )

    if "--export" not in sys.argv or "--output" not in sys.argv:
        raise SystemExit("Pass --export CHECKPOINT and --output RESULT.json")
    with patch.object(modeling_utils, "safe_save_file", checked_save):
        gram_integration.main()
    if not records:
        raise ValueError("No safetensors write observed")
    output = Path(sys.argv[sys.argv.index("--output") + 1]).with_suffix(".writer.json")
    output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
