# QAD train-set MSE logging ablation

The candidate skips the pre- and post-training train-set MSE forward passes used for reporting. It retains training and gradient checks, validation-driven best-weight selection and restoration, packed weight materialization, and final validation. The experiment runs within the [pinned QAD build runner](../../overnight_20261203/qad/README.md). [Exact measured method diff](evidence/seed-42/candidate-audit.diff)

Each seed ran on one A800-SXM4-80GB, with both arms on the same GPU and order reversed across seeds. Both arms used Qwen3-0.6B W4A16, 32,768 WikiText-2 calibration tokens, a frozen GPTQ initialization grid, one QAD epoch, and the instrumentation for counting calls and recording validation values. Timing is CUDA-synchronized OneShot, excluding load, export and reload.

| Seed | Order | Control (s) | Skip log passes (s) | Time saved (s) | Reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| 42 | Control → candidate | 81.50 | 66.07 | 15.43 | 18.9% |
| 43 | Candidate → control | 81.35 | 66.10 | 15.24 | 18.7% |

The candidate removed 56 train-set MSE calls per seed across 28 blocks. Each seed retained all 84 validation MSE evaluations and 3,220 optimizer updates per arm. Each recorded validation MSE matched exactly. All 702 exported tensors matched byte-for-byte in both pairs, and the packed files had identical SHA-256 within each pair. Peak PyTorch CUDA allocation stayed at 707,381,248 bytes. Results cover two pairs and one fixed-scale recipe.

The skipped forwards also exercised the train-set nonfinite-loss check before training and after materialization. The training and validation paths still perform their existing checks. A permanent upstream change would need an explicit choice about preserving the extra train-set diagnostic behavior.

[Pair comparison](evidence/comparison.json) · [Seed 42 raw evidence](evidence/seed-42) · [Seed 43 raw evidence](evidence/seed-43)

## Reproduce

Use the [A800 runner environment](../README.md#reproduce) and the same initial GPTQ controls for seeds 42 and 43. The launcher expects this layout under `experiment_root`:

- `model/` and `data/train.parquet` contain the pinned model and training parquet.
- `packages/benchmarks/overnight_20261203/qad/` contains the original runner.
- `packages/examples/gptaq/` is within the pinned helper checkout and retains its Git metadata.
- `runs/seed-{42,43}/A/build.json` are the original GPTQ build records.

```bash
bash run-pair.sh "$experiment_root" "$ablation_out" 42 0 "$python" control candidate
bash run-pair.sh "$experiment_root" "$ablation_out" 43 0 "$python" candidate control
"$python" compare.py "$ablation_out"
```

A single GPU is sufficient to reproduce both pairs serially. The original run used a separate GPU per seed.
