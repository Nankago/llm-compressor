# Qwen3-4B RazorCal sample and token quotas

This follow-up uses the Qwen3-4B dense checkpoint at revision `1cfa9a7208912126459214e8b04321603b3df60c`. Each pair uses the same W4A16 GPTQ recipe, with 128-weight groups and 32,768 calibration tokens. The sample-quota and token-quota input manifests match the corresponding Qwen3-0.6B trial by token-array SHA-256 and selected dataset rows. The two arms of each seed run concurrently on A800-SXM4-80GB GPUs, and GPU assignments alternate by seed. Both arms export and reload all 252 packed projections. [Previous Qwen3-0.6B results](../razorcal_domains/README.md) · [Pinned model assets](model-pin.json)

## Evaluation

- MMLU uses the same zero-shot choice scorer and complete test splits as the initial pilot, with 378 elementary math and 100 high-school computer science questions.
- MBPP reference NLL uses all 257 sanitized test problems and 12,796 reference completion token predictions. Lower is better.
- MBPP executed pass@1 uses a preselected 64-item subset, drawn with a fixed seed of 20261207. The model sees one example assertion per prompt and generates greedily with thinking disabled and a 256-token cap. The remaining two assertions run in an isolated subprocess. All 64 reference implementations passed this harness. The resulting counts apply to this subset and prompting protocol. [Reference control](evidence/mbpp-reference.json)

## Results

| Seed | Calibration | MMLU math / 378 | MMLU CS / 100 | MBPP pass@1 / 64 | MBPP reference NLL | OneShot (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| — | BF16 | 243 | 81 | 43 | 1.70750 | — |
| 42 | Samples | 246 | 81 | 46 | 1.64262 | 52.92 |
| 42 | Tokens | 241 | 81 | 40 | 1.67398 | 52.82 |
| 43 | Samples | 230 | 81 | 37 | 1.64534 | 52.60 |
| 43 | Tokens | 246 | 82 | 44 | 1.67236 | 52.58 |
| 44 | Samples | 238 | 79 | 49 | 1.69466 | 52.76 |
| 44 | Tokens | 234 | 79 | 43 | 1.67211 | 52.83 |
| 45 | Samples | 238 | 79 | 50 | 1.64923 | 52.92 |
| 45 | Tokens | 236 | 79 | 42 | 1.68700 | 53.16 |

Relative to sample quotas, token quotas changed math by −5, +16, −4 and −2 answers and computer science by 0, +1, 0 and 0 answers. It changed MBPP passes by −6, +7, −6 and −8 out of 64. On this subset, the mean pass count decreased from 45.50 to 42.25 with token quotas. Both mathematical accuracy and generated-code pass rates varied with the calibration seed. The pass-rate advantage for sample quotas in three seeds applies to this model, this fixed preset and the 64-item code subset. Optimal domain weights and MoE behavior remain to be measured.

[Four-seed summary](evidence/summary.json) · [Per-seed builds, generations and test outcomes](evidence/results) · [Seed 42 token manifests](evidence/packs-42)

## Reproduce

Use the [pinned LLMC GPU environment](../README.md#reproduce), the pinned evaluation helper checkout and the three public test files from the [prior domain scorer](../razorcal_domains/README.md). Place the scoring helper `razorcal_domains.py` alongside those files. Use the official checkpoint from the supplied manifest. The wrapper verifies the files before accepting them.

```bash
python pilot.py verify --model "$MODEL" --pin model-pin.json
python ../razorcal_pilot.py prepare --model "$MODEL" --razorcal "$RAZORCAL" \
    --seed 42 --output "$PACKS"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for arm in samples tokens; do
    python pilot.py build --model "$MODEL" --pin model-pin.json --eval-tools "$EVAL_TOOLS" \
        --runner ../../overnight_20261203/qad/build.py --pack "$PACKS/$arm.npy" --output "$RUN/$arm"
    python pilot.py evaluate --model "$MODEL" --pin model-pin.json --eval-tools "$EVAL_TOOLS" \
        --datasets "$EVAL_DATA" --checkpoint "$RUN/$arm/packed" --label "$arm" --output "$RUN/$arm.json"
done
python pilot.py evaluate --model "$MODEL" --pin model-pin.json --eval-tools "$EVAL_TOOLS" \
    --datasets "$EVAL_DATA" --checkpoint "$MODEL" --label BF16 --output "$RUN/bf16.json"
```

On the scoring Mac, the code runner uses the Command Line Tools Python executable and the verified sandbox profile. The application must be able to invoke `sandbox-exec`. Use an isolated environment with equivalent restrictions when reproducing on another operating system.

```bash
python3 mbpp/score_mbpp.py --profile "$PWD/mbpp/mbpp.sandbox" \
    --parquet "$EVAL_DATA/code.parquet" --results "$RUN/samples.json" "$RUN/tokens.json" \
    --out "$RUN/mbpp-pass.json"
```
