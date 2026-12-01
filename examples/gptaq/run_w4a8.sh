#!/usr/bin/env bash
# Run from the repository root with paths to pinned local inputs.
set -euo pipefail
: "${MODEL:?}" "${TRAIN:?}" "${TEST:?}" "${ARC:?}" "${OUT:?}" "${GPU:?idle physical GPU UUID}"
here=examples/gptaq
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
run() {
    local name=$1
    shift
    python "$here/guard_gpu.py" "$GPU" "$OUT/$name.device.json" python "$@" > "$OUT/$name.log" 2>&1
}
build() {
    local tag=$1 seed=$2 n=$3 width=$4 method=$5
    local flags=(--alpha 0)
    if [[ $method == C ]]; then flags=(--alpha .3); fi
    if [[ $method == B ]]; then flags+=(--float-prefix); fi
    run "$tag-$method" "$here/build.py" --int8 --device cuda --model "$MODEL" --train "$TRAIN" --out "$OUT/$tag-$method" --seed "$seed" --samples "$n" --length "$width" "${flags[@]}"
}
panel() {
    local tag=$1 n=$2 width=$3
    run "kl-$tag" "$here/score.py" --device cuda --model "$MODEL" --test "$TEST" --samples "$n" --length "$width" --candidates "$OUT/$tag-A" "$OUT/$tag-B" "$OUT/$tag-C" --out "$OUT/kl-$tag.json"
}
case ${1:-all} in
smoke|all)
    for method in A B C; do build smoke 42 4 64 "$method"; done
    panel smoke 4 64
    ;;
esac
case ${1:-all} in
formal|all)
    for method in A B C; do build s42 42 128 256 "$method"; done
    for method in C B A; do build s43 43 128 256 "$method"; done
    panel s42 48 128
    panel s43 48 128
    for name in bf16 s42-A s42-B s42-C s43-C s43-B s43-A; do
        path="$OUT/$name"
        if [[ $name == bf16 ]]; then path="$MODEL"; fi
        run "arc-$name" "$here/arc.py" --device cuda --model "$path" --tokenizer "$MODEL" --test "$ARC" --out "$OUT/arc-$name.json"
    done
    ;;
esac
case ${1:-all} in
repeat|all)
    for r in 2 3; do
        for seed in 42 43; do
            order=(A B C)
            if [[ $r,$seed == 2,42 || $r,$seed == 3,43 ]]; then order=(C B A); fi
            for method in "${order[@]}"; do build "r$r-s$seed" "$seed" 128 256 "$method"; done
        done
    done
    ;;
esac
case ${1:-all} in
diagnose|all)
    for arm in A B C; do
        run "diag-$arm" "$here/profile_w4a8.py" --arm "$arm" --model "$MODEL" --train "$TRAIN" --out "$OUT/diag-$arm"
    done
    ;;
esac
case ${1:-all} in
audit|all)
    run audit "$here/audit_w4a8.py" --model "$MODEL" --test "$TEST" --candidates "$OUT/smoke-A" "$OUT/smoke-B" "$OUT/smoke-C" --out "$OUT/audit.json"
    ;;
esac
