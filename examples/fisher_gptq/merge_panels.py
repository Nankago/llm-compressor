"""Merge Fisher KL evaluations scored one candidate at a time."""

import json
import sys
from pathlib import Path


def merge(paths):
    result = None
    for path in paths:
        panel = json.loads(path.read_text())
        if panel["pairs"] or len(panel["builds"]) != 1:
            raise ValueError(f"Expected an independent Fisher score in {path}")
        (candidate,) = panel["builds"]
        if set(panel["quality"]) != {"bf16", candidate}:
            raise ValueError(f"Unexpected candidate or missing teacher in {path}")
        if result is None:
            result = panel
            continue
        if (
            result["test"] != panel["test"]
            or result["positions"] != panel["positions"]
            or result["quality"]["bf16"] != panel["quality"]["bf16"]
            or candidate in result["quality"]
        ):
            raise ValueError(f"Inconsistent holdout, teacher, or candidate in {path}")
        result["builds"][candidate] = panel["builds"][candidate]
        result["quality"][candidate] = panel["quality"][candidate]
        result["evaluation_s"][candidate] = panel["evaluation_s"][candidate]
        result["evaluation_s"]["bf16"] += panel["evaluation_s"]["bf16"]
    if result is None:
        raise ValueError("Expected at least one panel")
    return result


if __name__ == "__main__":
    result = merge([Path(arg) for arg in sys.argv[2:]])
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
