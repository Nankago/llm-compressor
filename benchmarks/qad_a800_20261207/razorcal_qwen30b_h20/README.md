# Qwen3-30B-A3B RazorCal routing and W4A16 on H20

Two H20s ran a matched Qwen3-30B-A3B comparison using the seed-42 RazorCal inputs. Each arm contains 128 sequences of length 256 with no padding. The two arms preserve the same 32,768-token total and differ in how example rows are drawn to meet sample or token quotas. The experiment uses the Qwen model tokenizer and the LLMC RazorCal renderer, both with the same 511-token content cap plus EOS. [Input and output evidence](evidence)

## Scope of the sampling comparison

The official corpus contains a fixed roster and a fixed count of rows per domain. The runner draws a smaller seed-dependent sample from this roster in each arm. Within seed 42, the two policies share 72 of the selected rows, with 4 rows unique to sample quotas and 9 unique to token quotas. Two shared rows have different retained prefix lengths. In total, the shared rows supply 30,491 matching source-token prefixes before packing. The order and neighboring context can still differ. The measurements therefore compare two data-selection policies at a common token budget. A per-domain Hessian weighting experiment on the same fixed token stream would isolate the weights assigned to that stream. [Overlap audit](evidence/coverage/sampling-overlap.json)

## BF16 router coverage

The BF16 router measures actual Top-8 assignments for all 32,768 tokens on every layer. There are 48 × 128 matched layer/expert pairs. Each input produces 262,144 assignments per model layer. The matched histogram shows the net count at each threshold and records the individual layer counts.

| Routed tokens per layer/expert | Sample quotas | Token quotas |
| --- | ---: | ---: |
| 0 | 0 | 0 |
| ≤128 | 29 | 33 |
| ≤256 | 107 | 118 |
| ≤512 | 384 | 395 |
| ≤1,024 | 1,301 | 1,205 |
| Minimum | 18 | 18 |

The median across layers of each layer's fifth percentile changed from 472.93 to 470.53 tokens. At 256, 12 pairs entered the low-count set and one left it. The World Knowledge quota increased from 2,201 to 4,096 tokens and its domain-only zero-count pairs fell from 512 to 377. Math dropped from 4,608 to 4,096 and its domain-only zero-count pairs rose from 401 to 439. This single seed shows redistribution across domains and threshold-dependent changes in the overall tail. [Coverage comparison](evidence/coverage/route-comparison.json) · [Sample-quota counts](evidence/coverage/routes-samples.json) · [Token-quota counts](evidence/coverage/routes-tokens.json)

## Full-model W4A16 and held-out quality

Both arms used LLMC `258560ba1a598d9e2bb6f6dcaedd46adea8b6d4c` with PyTorch 2.10.0+cu128, Transformers 5.24.0 and compressed-tensors 0.20.2a20261130. GPTQ used two-rank DDP, an automatic solve batch, 128-weight groups, fixed error propagation, and calibration of the actual routed experts. The native BF16 routing probe used the image's PyTorch 2.8.0+cu128. It measures original-model routing, while the W4A16 run can change later-layer inputs through propagated quantization error.

| Calibration | OneShot (s) | Export (s) | WikiText window PPL | KL to BF16 (nats) | MMLU math / 378 | MMLU CS / 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | — | — | 18.29009 | 0 | 308 | 88 |
| Sample quotas | 383.82 | 89.75 | 19.74207 | 0.153401 | 286 | 83 |
| Token quotas | 378.14 | 89.58 | 19.74207 | 0.153401 | 286 | 83 |

Both exports contained 56,115 tensors, with identical tensor names, shapes, dtypes and headers. Raw comparison found 98 changed tensors, consisting of 49 packed weights and their 49 scales. The loader independently checked decompression of 48 expert projections for each export. All full-vocabulary BF16 logits matched byte-for-byte across the 8,128 held-out WikiText predictions. All selected-choice log probabilities and decisions also matched on both MMLU splits. The unchanged results apply to this fixed seed, recipe, evaluation path and held-out panels.

The raw rank records retain the original harness's legacy mode tag. The reproduction copy reports the model's actual configuration type. The 16.69 GB packed exports and large logits lived in tmpfs. The report retains the metrics, hashes, coverage and byte-comparison evidence.

[Quality](evidence/quality/quality.json) · [Payload comparison](evidence/payload-comparison.json) · [Sample-quota build](evidence/samples/rank-0.json) · [Token-quota build](evidence/tokens/rank-0.json)


## Reproduce

Use the official Qwen3-30B-A3B snapshot and the pinned RazorCal data from the [earlier calibration experiment](../README.md#reproduce). Generate the two seed-42 token packs from the same renderer, verifying that the manifest digests match the evidence. The native routing profiler can run each arm on one H20. Use the same LLMC, compressed-tensors and PyTorch versions as the corresponding rank records for the 2-rank W4A16 step.

```bash
python ../razorcal_pilot.py prepare --model "$MODEL" --razorcal "$RAZORCAL" \
    --seed 42 --output "$PACKS"
for mode in samples tokens; do
    CUDA_VISIBLE_DEVICES=0 python route_coverage.py --model "$MODEL" \
        --pack "$PACKS/$mode.npy" --out "routes-$mode.json" --batch-size 8
    CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --nproc-per-node=2 \
        oneshot_routed.py --model "$MODEL" --tokens "$PACKS/$mode.npy" \
        --samples 128 --sequence-length 256 --output "$QUANT_OUT/$mode"
done
```

For scoring, put the pinned MMLU parquet files and their manifest in `EVAL_DATA`. Put the shared `razorcal_domains.py` helper on `PYTHONPATH` with the pinned LLMC source. Set `EVAL_SCRATCH` to a writable location for three temporary BF16 logit buffers of about 2.5 GB each.

```bash
mkdir -p "$EVAL_OUT" "$EVAL_SCRATCH"
python eval/score_moe.py prepare --model "$MODEL" --test "$WIKITEXT_TEST" --out "$EVAL_INPUTS"
for arm in BF16 samples tokens; do
    checkpoint="$QUANT_OUT/$arm/export"
    if [[ "$arm" == BF16 ]]; then checkpoint="$MODEL"; fi
    CUDA_VISIBLE_DEVICES=0 python eval/score_moe.py score --model "$MODEL" \
        --checkpoint "$checkpoint" --inputs "$EVAL_INPUTS" --datasets "$EVAL_DATA" \
        --scratch "$EVAL_SCRATCH" --out "$EVAL_OUT" --label "$arm"
done
CUDA_VISIBLE_DEVICES=0 python eval/score_moe.py compare --scratch "$EVAL_SCRATCH" --out "$EVAL_OUT"
```
