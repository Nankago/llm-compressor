#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$PROFILE_ROOT"
export HF_HUB_OFFLINE=1
id="${1:?Provide a unique run name}"
[[ $id =~ ^[a-zA-Z0-9_-]+$ ]]
[[ "$(git -C source rev-parse HEAD)" == "$(cat llmc-commit.txt)" ]]
test -f inputs/calibration_ids.json
mkdir -p logs runs
vpy="$PROFILE_ROOT/.quant-env/bin/python"
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.free,driver_version --format=csv | tee "logs/$id.resources.log"
apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader)
printf 'Active GPU processes before run: %s\n' "${apps:-none}" | tee -a "logs/$id.resources.log"
if [[ -n $apps ]]; then
  echo "GPU is occupied; wait for it to become idle before retrying." >&2
  exit 1
fi
free -h | tee -a "logs/$id.resources.log"
df -h . | tee -a "logs/$id.resources.log"
"$vpy" -m pip list --format freeze > "logs/$id.quant-packages.txt"
python -m pip list --format freeze > "logs/$id.vllm-packages.txt"
python preflight.py 2>&1 | tee "logs/$id.preflight.log"
"$vpy" -u profile_gptq.py "runs/$id-smoke" --blocks 4 --no-export --gram-stride 1 2>&1 | tee "logs/$id.smoke.log"
"$vpy" -u profile_gptq.py "runs/$id" 2>&1 | tee "logs/$id.quantize.log"
run="runs/$id"
python summarize_profile.py "$run/profile.json" > "$run/summary.json"
repaired=
if python check_moe_export.py bf16 "$run/gptq" 2>&1 | tee "$run/raw-export-check.log"; then
    :
else
    if ! rg -q 'uniform packed expert detected|invalid scales' "$run/raw-export-check.log"; then
        exit 1
    fi
    repaired="$run/gptq-rtn-repair"
    "$vpy" repair_unvisited.py bf16 "$run/gptq" "$run/profile.json" "$repaired" \
        2>&1 | tee "$run/rtn-repair.log"
    python check_moe_export.py bf16 "$repaired" 2>&1 | tee "$run/repaired-export-check.json"
fi
python -u evaluate.py --base bf16 bf16 "$run/bf16-score.json" 2>&1 | tee "$run/bf16-vllm.log"
if python -u evaluate.py --base bf16 "$run/gptq" "$run/raw-gptq-score.json" \
    2>&1 | tee "$run/raw-gptq-vllm.log"; then
    python compare.py "$run/bf16-score.json" "$run/raw-gptq-score.json" | tee "$run/raw-comparison.json"
elif [[ -z $repaired ]]; then
    exit 1
fi
if [[ -n $repaired ]]; then
    python -u evaluate.py --base bf16 "$repaired" "$run/repaired-gptq-score.json" \
        2>&1 | tee "$run/repaired-gptq-vllm.log"
    python compare.py "$run/bf16-score.json" "$run/repaired-gptq-score.json" | tee "$run/repaired-comparison.json"
fi
