"""Emit the first checkpoint for each unique weight file in a seed."""

import json
import sys
from pathlib import Path

if __name__ == "__main__":
    root, seed = Path(sys.argv[1]), int(sys.argv[2])
    seen = set()
    for rep in (1, 2, 3):
        for arm in "ABC":
            folder = root / f"s{seed}-r{rep}-{arm}"
            sha = json.loads((folder / "build.json").read_text())["checkpoint_sha256"]
            if sha not in seen:
                print(folder)
                seen.add(sha)
