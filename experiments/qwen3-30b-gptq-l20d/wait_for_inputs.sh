#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$PROFILE_ROOT"
id="${1:?Provide a unique run name}"
export HF_HUB_OFFLINE=1
# The mirror downloader renames each file into place only after checksum verification.
for attempt in $(seq 1 240); do
    if python - <<'PY'
import json
from pathlib import Path
files = json.loads(Path("upstream-files.json").read_text())["files"]
root = Path("bf16")
for name, item in files.items():
    path = root / name
    if not path.is_file() or path.stat().st_size != item["size"]:
        raise SystemExit(1)
PY
    then
        python -u prepare_inputs.py 2>&1 | tee logs/calibration-preparation.log
        sha256sum recipe.yaml heldout.txt inputs/calibration_ids.json > input-sha256.txt
        bash run.sh "$id"
        exit
    fi
    if (( attempt % 4 == 1 )); then
        date --iso-8601=seconds
        du -sh bf16
        find bf16 -maxdepth 1 -name '*.safetensors' | wc -l
    fi
    sleep 20
done
echo "Checkpoint inputs did not finish within the bounded wait." >&2
exit 1
