# RazorCal held-out domain evaluation

The first two seeds reused six existing Qwen3-0.6B W4A16 GPTQ checkpoints from the [equal-budget A800 pilot](../README.md#razorcal-sample-quotas-vs-token-quotas). For each calibration seed, WikiText-2, RazorCal sample quotas and RazorCal token quotas each supplied 32,768 tokens. Two more seeds repeated the three builds with the same pinned inputs, renderer, tokenizer and recipe. Both A800s ran the same scoring protocol and evaluated the unchanged BF16 teacher as a control.

| Calibration seed | Calibration data | MMLU elementary math / 378 | MMLU high school CS / 100 | MBPP reference-code NLL, nats/token |
| --- | --- | ---: | ---: | ---: |
| — | BF16 | 130 | 43 | 1.38192 |
| 42 | WikiText-2 | 122 | 38 | 1.48609 |
| 42 | RazorCal sample quotas | 96 | 37 | 1.43886 |
| 42 | RazorCal token quotas | 134 | 37 | 1.43396 |
| 43 | WikiText-2 | 113 | 32 | 1.49927 |
| 43 | RazorCal sample quotas | 127 | 35 | 1.47315 |
| 43 | RazorCal token quotas | 124 | 39 | 1.46366 |
| 44 | WikiText-2 | 122 | 31 | 1.45187 |
| 44 | RazorCal sample quotas | 130 | 38 | 1.46609 |
| 44 | RazorCal token quotas | 120 | 37 | 1.48594 |
| 45 | WikiText-2 | 131 | 28 | 1.47768 |
| 45 | RazorCal sample quotas | 109 | 38 | 1.45646 |
| 45 | RazorCal token quotas | 112 | 34 | 1.45503 |

Relative to sample quotas, token quotas changed math accuracy by +38, −3, −10 and +3 answers, and CS accuracy by 0, +4, −1 and −4 answers. The mean math gain of seven answers depends on seed 42. MBPP reference-code NLL fell for three seeds and rose for seed 44, with a four-seed average delta of +0.00101 nats/token. These results supply no consistent task benefit for the token-quota choice. The same held-out items were used in all seeds. The [paired item analysis](evidence/paired-summary.json) records within-seed uncertainty for the first two seeds; it does not measure calibration-seed variability.

MMLU uses all test questions from the two selected subjects and zero-shot A–D choice-token ranking. MBPP uses teacher-forced scoring of 12,796 reference Python tokens from all 257 sanitized test rows. It measures reference-code likelihood. Instruction following, generated-code pass rates and MoE expert coverage are outside this experiment.

A case-folded, whitespace-normalized full-prompt substring check found zero test prompts in the raw message strings of the 2,048-row RazorCal corpus. It does not cover paraphrases or contamination in pretraining.

[Four-seed summary](evidence/four-seed-summary.json) · [Seed 42](evidence/result-42.json) · [Seed 43](evidence/result-43.json) · [Seed 44](evidence/result-44.json) · [Seed 45](evidence/result-45.json) · [Additional build records and input manifests](evidence/supplement) · [Pinned datasets](evidence/datasets.json)

The [Qwen3-4B follow-up](../razorcal_qwen4b/README.md) repeats the same four calibration inputs and adds actual Python code tests.

The [sampling-overlap audit](../razorcal_qwen30b_h20/README.md#scope-of-the-sampling-comparison) records which parts of the input pool the two policies share.

## Reproduce

Use the [original GPU environment](../README.md#reproduce) with the unchanged BF16 model and the packed checkpoints. Build the additional seeds using the same [GPTQ and RazorCal build commands](../README.md#reproduce) with seeds 44 and 45. Only the GPTQ arm A is needed for the WikiText control. The scorer checks the SHA-256 of the three exports against their original build records and uses the same verified Transformers BF16 eager loader as the initial pilot. Place the three pinned parquet files under `eval_data` as `math.parquet`, `cs.parquet` and `code.parquet`, with `evidence/datasets.json` copied alongside them.

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for seed in 42 43 44 45; do
    CUDA_VISIBLE_DEVICES=0 python razorcal_domains.py \
        --root "$experiment_root" --eval-tools "$EVAL_TOOLS" \
        --datasets "$eval_data" --seed "$seed" --out "result-$seed.json"
done
```

`experiment_root` contains `model/`, `runs/seed-{42,43,44,45}/A/` and `runs/razorcal-{42,43,44,45}/{samples,tokens}/`. [MMLU source](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) · [MBPP source](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c)
