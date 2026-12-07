# RazorCal held-out domain evaluation

We evaluated the six existing Qwen3-0.6B W4A16 GPTQ checkpoints from the [equal-budget A800 pilot](../README.md#razorcal-sample-quotas-vs-token-quotas). For each calibration seed, WikiText-2, RazorCal sample quotas and RazorCal token quotas each supplied 32,768 tokens. No checkpoint was rebuilt. Both A800s ran identical scoring code and evaluated the unchanged BF16 teacher as a control.

| Calibration seed | Calibration data | MMLU elementary math / 378 | MMLU high school CS / 100 | MBPP reference-code NLL, nats/token |
| --- | --- | ---: | ---: | ---: |
| — | BF16 | 130 | 43 | 1.38192 |
| 42 | WikiText-2 | 122 | 38 | 1.48609 |
| 42 | RazorCal sample quotas | 96 | 37 | 1.43886 |
| 42 | RazorCal token quotas | 134 | 37 | 1.43396 |
| 43 | WikiText-2 | 113 | 32 | 1.49927 |
| 43 | RazorCal sample quotas | 127 | 35 | 1.47315 |
| 43 | RazorCal token quotas | 124 | 39 | 1.46366 |

Relative to sample quotas, token quotas changed math accuracy by +38 and −3 answers and CS accuracy by 0 and +4 answers. The same held-out items were used in both seeds. MBPP reference-code NLL moved in the same direction for both calibration seeds. The paired per-task bootstrap intervals for the token-quota minus sample-quota NLL delta were [−0.01358, +0.00396] and [−0.01879, −0.00045] nats/token. These intervals resample test items within each seed and do not measure variability over calibration seeds.

MMLU uses all test questions from the two selected subjects and zero-shot A–D choice-token ranking. MBPP uses teacher-forced scoring of 12,796 reference Python tokens from all 257 sanitized test rows. It measures reference-code likelihood. Instruction following, generated-code pass rates and MoE expert coverage are outside this experiment.

A case-folded, whitespace-normalized full-prompt substring check found zero test prompts in the raw message strings of the 2,048-row RazorCal corpus. It does not cover paraphrases or contamination in pretraining.

[Seed 42 scores](evidence/result-42.json) · [Seed 43 scores](evidence/result-43.json) · [Paired item analysis](evidence/paired-summary.json) · [Pinned datasets](evidence/datasets.json)

## Reproduce

Use the [original GPU environment](../README.md#reproduce) with the unchanged BF16 model and the six original packed checkpoints. The scorer checks the SHA-256 of the three exports against their original build records and uses the same verified Transformers BF16 eager loader as the initial pilot. Place the three pinned parquet files under `eval_data` as `math.parquet`, `cs.parquet` and `code.parquet`, with `evidence/datasets.json` copied alongside them.

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for seed in 42 43; do
    CUDA_VISIBLE_DEVICES=0 python razorcal_domains.py \
        --root "$experiment_root" --eval-tools "$EVAL_TOOLS" \
        --datasets "$eval_data" --seed "$seed" --out "result-$seed.json"
done
```

`experiment_root` contains `model/`, `runs/seed-{42,43}/A/` and `runs/razorcal-{42,43}/{samples,tokens}/`. [MMLU source](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) · [MBPP source](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c)
