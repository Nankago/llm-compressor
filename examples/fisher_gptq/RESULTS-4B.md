# Qwen3-4B replication on the same H100

Qwen3-0.6B had lower Fisher-aligned KL than both controls at calibration seeds 43 and 44. The replication uses the first preselected calibration seed, 42, on Qwen3-4B and retains the full 128 × 256 calibration panel, 48 held-out articles, and all 2,376 ARC-Easy questions. Article indices, offsets and token hashes match Qwen3-0.6B seed 42 exactly.

| Arm | KL ↓ | PPL ↓ | ARC-Easy correct / 2,376 | Accuracy | Teacher / GPTQ / export s | Total s (range) | Peak allocated / reserved GiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.127701 | 28.399 | 1897 | 79.84% | 0.00 / 22.49 / 2.96 | 25.45 (25.37–25.56) | 10.346 / 11.842 |
| B | 0.122843 | 28.627 | 1891 | 79.59% | 1.43 / 22.25 / 2.93 | 26.62 (26.58–26.63) | 10.340 / 12.281 |
| C | 0.127829 | 28.696 | 1903 | 80.09% | 1.44 / 22.31 / 2.95 | 26.70 (26.63–483.99) | 10.340 / 12.281 |

B lowered KL by 3.80% relative to stock and by 3.90% relative to the shuffled control. Both paired article-bootstrap intervals include zero. B answered 6 fewer questions than A and 12 fewer than C. Its higher test PPL versus stock also points to a difference between matching the teacher and predicting the held-out labels. Across both model sizes these measurements support reporting Fisher as an experimental option. They give insufficient evidence for making it a default.

BF16 self-KL was zero, with PPL 27.036 and 1913/2376 correct. All three independent builds of each arm exported the same safetensors digest. Timing boundaries match the 0.6B study. The JSON includes phase-local peaks and each balanced-order trial.

| Contrast | ΔKL [95% paired article-bootstrap interval] | ΔPPL | ΔARC correct (wins / losses) | Δbuild s, paired median (range) | Changed INT4 codes |
|:---|---:|---:|---:|---:|---:|
| B−A | -0.004858 [-0.010615, +0.001177] | +0.228 | -6 (92 / 98) | +1.13 (+1.06…+1.27) | 652,178,623 (17.95%) |
| B−C | -0.004986 [-0.011099, +0.001060] | -0.069 | -12 (81 / 93) | -0.12 (-457.38…+0.01) | 650,801,743 (17.91%) |

C's third build took 483.99 s. Its teacher stage took 1.42 s, GPTQ took 432.37 s and export took 50.20 s. The other two C builds took 26.63 and 26.70 s. The guard observed no other compute PID, and the slow build reproduced the same checkpoint hash and phase peaks. The guarded process ran for 760.46 s in C3. The A2 process also ran for 432.62 s, with only 25.45 s inside its measured build stages. Phase wall clocks and device snapshots cannot identify the cause. The outlier remains in the table and JSON. The three B−A pairs spanned +1.06 to +1.27 s and determine the additional build cost.

Aligned weights averaged 1.000000. At percentiles 0, 1, 10, 25, 50, 75, 90, 99 and 100 their values were 0.2500, 0.4631, 0.7291, 0.8621, 1.0028, 1.1390, 1.2691, 1.5079, 1.8219. The shuffled control retained these quantiles. B changed all 252 modules with identical scales against either control. In the 4 × 64 smoke test, the first Hessian probe matched bit-for-bit, and the complete stock and all-ones exports matched byte-for-byte, including all 3,633,315,840 packed INT4 codes.

## Reproduce

Use the same GPU, environment, data variables and source tree as the 0.6B run. All three BF16 shards are authenticated against revision 1cfa9a7208912126459214e8b04321603b3df60c. For KL scoring, the script places the teacher and one reloaded candidate together on the GPU. It merges only matching reference outputs and held-out positions. The split and joint scoring data structures were checked for exact agreement using the measured 0.6B panels.

```bash
export MODEL=/path/to/Qwen3-4B
export OUT=/path/to/fresh/fisher-4b-output FISHER_SEEDS=42 FISHER_SPLIT_KL=1
export TRITON_CACHE_DIR="$OUT/triton" TORCHINDUCTOR_CACHE_DIR="$OUT/compiler"
bash examples/fisher_gptq/run.sh all
python examples/fisher_gptq/summarize.py "$OUT" "$OUT/results-4b.json" 42
```

[Qwen3-0.6B comparison](RESULTS.md) · [Detailed 4B measurements](results-4b.json) · [Pinned Qwen3-4B checkpoint](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)
