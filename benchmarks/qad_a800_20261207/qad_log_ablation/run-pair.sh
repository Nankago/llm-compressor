#!/usr/bin/env bash
set -euo pipefail
root=$1
qa=$2
seed=$3
gpu=$4
python=$5
shift 5
out="$qa/seed-$seed"
mkdir -p "$out"
export CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
build="$root/packages/benchmarks/overnight_20261203/qad/build.py"
printf '%s\n' "$@" > "$out/order.txt"
for variant in "$@"; do
    date "+$variant start %T"
    "$python" "$qa/ablate.py" --variant "$variant" --audit "$out/$variant-audit.json" "$build" \
        --model "$root/model" --train "$root/data/train.parquet" --eval-tools "$root/packages/examples/gptaq" \
        --device cuda --seed "$seed" --samples 128 --length 256 --arm B --control "$root/runs/seed-$seed/A/build.json" \
        --output "$out/$variant" > "$out/$variant.log" 2>&1
    date "+$variant complete %T"
done
touch "$out/complete"
