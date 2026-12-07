# A800 results for blockwise QAD and RazorCal token quotas

Two A800-SXM4-80GB GPUs ran independent calibration seeds on December 7, 2026. Each seed used one GPU. All builds used Qwen3-0.6B, W4A16 GPTQ with 128-weight groups, and `propagate_error=False`.

## Blockwise GPTQ + QAD

We compared GPTQ against GPTQ followed by blockwise QAD with frozen quantization parameters, AdamW learning rate 2e-6, one epoch, the default validation split, and best-checkpoint restoration. Each arm used the same 128 × 256 WikiText-2 training tokens within its seed. The GPTQ initialization grid was verified across arms.

| Seed | OneShot GPTQ (s) | OneShot +QAD (s) | Teacher KL, both | Full WikiText-2 PPL, both | ARC-Easy, both |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 14.00 | 84.05 | 0.146937 | 21.2677 | 1,383 / 2,376 |
| 43 | 13.86 | 79.36 | 0.140948 | 21.2527 | 1,384 / 2,376 |

For each seed, both packed safetensors files had the same SHA-256. All 702 exported tensors matched byte-for-byte. KL uses all vocabulary entries on 6,096 held-out predictions. Full PPL uses 299,077 predictions. BF16 scored 19.8846 PPL and 1,447 / 2,376 on ARC-Easy. OneShot timed with synchronized CUDA boundaries and included the initialization probe. Peak PyTorch CUDA allocation rose from 0.462 to 0.659 GiB, with the same values across seeds. These results apply to the one-epoch, frozen-quantization-parameter recipe.

[Seed 42 quality and export comparison](evidence/runs/seed-42/scores/quality.json) · [Seed 43 comparison](evidence/runs/seed-43/scores/quality.json)

## Short-run QAD profile

A separate seed-42 run used 16 × 256 calibration tokens and instrumented decoder blocks 0, 13 and 27 with PyTorch Profiler.

| Block | QAD block (ms) | Five MSE evaluation calls (ms) | One training epoch (ms) | CUDA H2D copy events (ms, summed) |
| --- | ---: | ---: | ---: | ---: |
| 0 | 427.4 | 152.2 | 249.4 | 6.27 |
| 13 | 292.1 | 135.5 | 131.5 | 6.04 |
| 27 | 292.0 | 136.3 | 131.5 | 6.09 |

MSE evaluation accounted for roughly 46–47% of the instrumented QAD block duration in blocks 13 and 27. The five calls comprise train-set MSE before and after distillation, initial and post-epoch validation MSE used for checkpoint selection, and a final post-materialization validation MSE. The two train-set passes feed logging. Making them optional is a candidate to measure while preserving checkpoint selection and final validation. CPU scopes may nest and GPU events may overlap. The profile does not measure an optimization or attribute the formal run's 65–70 s overhead to individual stages.

[Trace summary](evidence/runs/profile-short/trace-summary.json) · [Profiler wrapper](profile_qad.py) · [Two-pair logging ablation](qad_log_ablation/README.md)

## RazorCal sample quotas vs. token quotas

Both RazorCal arms use the LLMC RazorCal renderer, the same Qwen tokenizer, a 511-token content cap plus one EOS per row, and 32,768 packed tokens. Sample quotas draw two Coding rows for every row of each other domain per sampling cycle, stopping at the common token budget. Token quotas enforce 8,192 Coding tokens and 4,096 per other domain by taking additional rows where needed and trimming at the quota. The two arms share the per-domain shuffle within each seed. WikiText reuses the corresponding GPTQ checkpoint above and samples fixed-length windows from a different corpus.

| Seed | WikiText KL / PPL | RazorCal sample quota KL / PPL | RazorCal token quota KL / PPL |
| --- | ---: | ---: | ---: |
| 42 | 0.146937 / 25.2786 | 0.236611 / 27.3613 | 0.226427 / 27.2591 |
| 43 | 0.140948 / 25.4577 | 0.225123 / 27.5476 | 0.222049 / 26.9133 |

World Knowledge contributed 2,201 and 2,556 tokens under sample quotas, versus 4,096 per seed under token quotas. Token quotas lowered KL by 4.30% and 1.37% relative to sample quotas. PPL also fell in both seeds. WikiText calibration had lower KL and PPL on this WikiText-only evaluation. The held-out KL panel uses 6,096 predictions. PPL here uses the first 8,192 test predictions. The RazorCal pilot measures distributional fit for one dense model. Domain-matched downstream tasks and MoE expert coverage remain unmeasured.

[Seed 42 domain manifests](evidence/qad-razorcal-seed42) · [Seed 43 domain manifests](evidence/qad-razorcal-seed43) · [Seed 42 quality](evidence/runs/razorcal-42/quality.json) · [Seed 43 quality](evidence/runs/razorcal-43/quality.json)

The [held-out domain follow-up](razorcal_domains/README.md) scores these same checkpoints on mathematics, computer science and reference Python code.

## Reproduce

The GPU builds used LLMC source `a44971474b08ce54095ab4661ebe3ea267226973`, PyTorch 2.10.0+cu128, Transformers 5.24.0, compressed-tensors 0.20.2a20261130 and datasets 5.2.0. Use the pinned artifacts and environment variables in the [QAD runner documentation](../overnight_20261203/qad/README.md). The RazorCal `prepare` step requires an LLMC checkout with the official `RazorCalDataset` renderer. Use the model revision and tokenizer from the QAD runner. The RazorCal parquet SHA-256 is `e9109dd7baba72ebd3a32f64eeae4e7fca793b0ffb4767a73650502a973513cb`. [RazorCal dataset revision](https://huggingface.co/datasets/inference-optimization/RazorCal/tree/97c2eca002dcc74f76d887460f579cc44e3be503)

From this directory, with the runner environment active and local inputs prepared:

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
runner=../overnight_20261203/qad
runs_dir=/path/to/new-results
mkdir -p "$runs_dir"

for seed in 42 43; do
    OUT="$runs_dir/seed-$seed" bash "$runner/run-pair.sh" cuda "$seed" formal
done

profile_dir="$runs_dir/profile-short"
mkdir -p "$profile_dir"
common=(--model "$MODEL" --train "$TRAIN" --eval-tools "$EVAL_TOOLS"
        --device cuda --seed 42 --samples 16 --length 256)
python "$runner/build.py" "${common[@]}" --arm A --output "$profile_dir/A"
python profile_qad.py --profile-dir "$profile_dir/trace" --blocks 0,13,27 \
    "$runner/build.py" "${common[@]}" --arm B --control "$profile_dir/A/build.json" \
    --output "$profile_dir/B"
python profile_summary.py "$profile_dir"
```

For each seed, use the renderer-enabled environment for preparation and the pinned GPU environment for build and score. Set `RAZORCAL` to the local parquet file.

```bash
seed=42
work="$runs_dir/razorcal-$seed"
python razorcal_pilot.py prepare --model "$MODEL" --razorcal "$RAZORCAL" \
    --seed "$seed" --output "$work/packs"
for quota in samples tokens; do
    python razorcal_pilot.py build --model "$MODEL" --eval-tools "$EVAL_TOOLS" \
        --pack "$work/packs/$quota.npy" --runner "$runner/build.py" --output "$work/$quota"
done
python razorcal_pilot.py score --model "$MODEL" --eval-tools "$EVAL_TOOLS" \
    --test "$TEST" --runner "$runner/evaluate.py" \
    --arms "$runs_dir/seed-$seed/A" "$work/samples" "$work/tokens" \
    --output "$work/quality.json"
```
