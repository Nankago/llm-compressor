#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?}" "${TRAIN:?}" "${TEST:?}" "${ARC:?}" "${GPU:?idle GPU UUID}" "${OUT:?fresh output directory}"
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 NVIDIA_TF32_OVERRIDE=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src:$PWD/examples/gptaq${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"
here=examples/fisher_gptq
tools=examples/gptaq
run() {
    local name=$1
    shift
    python "$tools/guard_gpu.py" "$GPU" "$OUT/$name.device.json" python "$@" > "$OUT/$name.log" 2>&1
}
build() {
    local label=$1 seed=$2 arm=$3 n=$4 t=$5
    if [[ ! -f "$OUT/$label/build.json" ]]; then
        run "$label" "$here/build_fisher.py" --model "$MODEL" --train "$TRAIN" --out "$OUT/$label" --samples "$n" --length "$t" --arm "$arm" --seed "$seed"
    fi
}
score() {
    local label=$1 samples=$2 length=$3
    shift 3
    local args=(--device cuda --model "$MODEL" --test "$TEST" --samples "$samples" --length "$length")
    if [[ ${FISHER_SPLIT_KL:-0} == 1 ]]; then
        local candidate name
        local panels=()
        for candidate in "$@"; do
            name="$label-$(basename "$candidate")"
            if [[ ! -f "$OUT/$name.json" ]]; then
                run "$name" "$tools/score.py" "${args[@]}" --out "$OUT/$name.json" --candidates "$candidate"
            fi
            panels+=("$OUT/$name.json")
        done
        python "$here/merge_panels.py" "$OUT/$label.json" "${panels[@]}"
    else
        run "$label" "$tools/score.py" "${args[@]}" --out "$OUT/$label.json" --candidates "$@"
    fi
}
if [[ ${1:-all} == smoke || ${1:-all} == all ]]; then
    for arm in A ones B C; do build "smoke-$arm" 42 "$arm" 4 64; done
    cmp "$OUT/smoke-A/model.safetensors" "$OUT/smoke-ones/model.safetensors"
    score smoke-score 4 64 "$OUT/smoke-A" "$OUT/smoke-ones" "$OUT/smoke-B" "$OUT/smoke-C"
fi
if [[ ${1:-all} == formal || ${1:-all} == all ]]; then
    arms=(A B C)
    read -ra seeds <<< "${FISHER_SEEDS:-42 43 44}"
    for seed in "${seeds[@]}"; do
        for rep in 1 2 3; do
            for off in 0 1 2; do
                arm=${arms[$(((seed-42+rep-1+off)%3))]}
                build "s$seed-r$rep-$arm" "$seed" "$arm" 128 256
            done
        done
    done
    for seed in "${seeds[@]}"; do
        mapfile -t candidates < <(python "$here/unique.py" "$OUT" "$seed")
        if [[ ! -f "$OUT/kl-$seed.json" ]]; then
            score "kl-$seed" 48 128 "${candidates[@]}"
        fi
        for candidate in "${candidates[@]}"; do
            key="arc-$(basename "$candidate")"
            if [[ ! -f "$OUT/$key.json" ]]; then
                run "$key" "$tools/arc.py" --device cuda --model "$candidate" --tokenizer "$MODEL" --test "$ARC" --out "$OUT/$key.json"
            fi
        done
    done
    if [[ ! -f "$OUT/arc-bf16.json" ]]; then
        run arc-bf16 "$tools/arc.py" --device cuda --model "$MODEL" --tokenizer "$MODEL" --test "$ARC" --out "$OUT/arc-bf16.json"
    fi
fi
