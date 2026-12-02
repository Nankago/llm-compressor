#!/usr/bin/env bash
# Run one matched pair, then stop at the seed publication boundary.
set -euo pipefail
: "${MODEL:?Set MODEL to the pinned BF16 snapshot}"
: "${TRAIN:?Set TRAIN to WikiText-2 raw train parquet}"
: "${TEST:?Set TEST to WikiText-2 raw test parquet}"
: "${ARC:?Set ARC to ARC-Easy test parquet}"
: "${EVAL_TOOLS:?Set EVAL_TOOLS to the pinned examples/gptaq checkout directory}"
: "${OUT:?Set OUT to a new run directory}"
device=${1:?Pass cpu or cuda}
seed=${2:?Pass a calibration seed}
mode=${3:?Pass smoke or formal}
if [[ "$mode" == smoke ]]; then
    samples=4
    length=32
    eval_args=(--samples 2 --length 32 --arc-count 8 --ppl-token-cap 65)
elif [[ "$mode" == formal && "$device" == cuda ]]; then
    samples=128
    length=256
    eval_args=()
else
    echo "Use smoke, or select cuda for a formal pair." >&2
    exit 2
fi
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ "$device" == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=""
elif [[ "$device" == cuda ]]; then
    : "${CUDA_VISIBLE_DEVICES:?Pin one available GPU}"
else
    exit 2
fi
mkdir "$OUT"
if [[ "$device" == cuda ]]; then
    nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu --format=csv >"$OUT/gpu.csv"
fi
here=$(cd "$(dirname "$0")" && pwd)
common=(--model "$MODEL" --train "$TRAIN" --eval-tools "$EVAL_TOOLS" --seed "$seed"
        --samples "$samples" --length "$length" --device "$device")
python "$here/build.py" "${common[@]}" --arm A --output "$OUT/A" >"$OUT/A.log" 2>&1
python "$here/build.py" "${common[@]}" --arm B --control "$OUT/A/build.json" --output "$OUT/B" >"$OUT/B.log" 2>&1
python "$here/evaluate.py" --model "$MODEL" --test "$TEST" --arc "$ARC" --eval-tools "$EVAL_TOOLS" \
    --device "$device" --pair "$OUT" --output "$OUT/scores" "${eval_args[@]}" >"$OUT/evaluation.log" 2>&1
