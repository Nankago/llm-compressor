# Does Fisher weighting improve W4A16 GPTQ on Qwen3-0.6B?

B reduced KL against stock by 3.38–4.85% across the three calibration seeds. Against shuffled Fisher weights it won twice, with only seed 43 excluding zero in the article-bootstrap interval. ARC-Easy changed by −160, −64 and +40 correct answers relative to stock. The matched build cost rose by a median 0.56–0.70 seconds per seed. Two KL wins against both controls triggered the preselected seed-42 4B replication. Its point estimate favored B on KL, and B answered 6 fewer ARC questions than stock. [4B replication](RESULTS-4B.md)

All 27 independent builds completed on one H100. A is stock GPTQ, B aligns teacher Fisher weights to the same token, and C assigns the same weight rows to other articles. Within each seed and arm the three exported safetensors had the same SHA-256. We scored each of the nine distinct exports once after reload.

| Seed | Arm | Full-vocab KL ↓ | PPL ↓ | ARC-Easy / 2,376 | Accuracy | Teacher s | GPTQ s | Export s | Total s (min–max) |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | A | 0.146888 | 49.375 | 1420 | 59.76% | 0.00 | 8.88 | 0.82 | 9.70 (9.65–10.04) |
| 42 | B | 0.141566 | 48.876 | 1260 | 53.03% | 1.00 | 8.47 | 0.80 | 10.28 (10.26–10.35) |
| 42 | C | 0.141138 | 49.407 | 1368 | 57.58% | 1.03 | 8.53 | 0.82 | 10.40 (10.33–10.49) |
| 43 | A | 0.141973 | 49.123 | 1419 | 59.72% | 0.00 | 8.83 | 0.81 | 9.65 (9.54–9.68) |
| 43 | B | 0.135086 | 49.490 | 1355 | 57.03% | 1.00 | 8.50 | 0.81 | 10.30 (10.23–10.40) |
| 43 | C | 0.140697 | 48.864 | 1348 | 56.73% | 1.00 | 8.50 | 0.80 | 10.25 (10.24–10.34) |
| 44 | A | 0.145451 | 48.616 | 1379 | 58.04% | 0.00 | 8.85 | 0.81 | 9.66 (9.64–9.67) |
| 44 | B | 0.140539 | 48.557 | 1419 | 59.72% | 1.01 | 8.51 | 0.81 | 10.34 (10.30–10.36) |
| 44 | C | 0.141712 | 48.928 | 1368 | 57.58% | 1.01 | 8.52 | 0.81 | 10.34 (10.33–10.39) |

BF16 self-KL was zero. BF16 scored PPL 45.742 and 1448/2376 (60.94%) on ARC-Easy. Each build used a fresh process. Stage medians are independent. Total is the synchronized sum observed in each trial. Timings include the teacher pass in B and C, solver and file export. Model loading, tokenization, checkpoint hashing and scoring are outside this interval. All jobs passed the guard's idle-start and no-foreign-process checks.

## Paired quality and cost

| Seed | Contrast | ΔKL (95% article-bootstrap interval) | ΔPPL | ΔARC correct (wins / losses) | Δtotal s (median, range) | Changed INT4 codes |
|---:|:---|---:|---:|---:|---:|---:|
| 42 | B−A | -0.005321 [-0.010954, +0.000241] | -0.499 | -160 (128 / 288) | +0.56 (+0.31…+0.63) | 70,915,868 (16.10%) |
| 42 | B−C | +0.000429 [-0.005415, +0.006050] | -0.531 | -108 (153 / 261) | -0.13 (-0.15…-0.05) | 70,198,885 (15.94%) |
| 43 | B−A | -0.006887 [-0.012410, -0.001662] | +0.366 | -64 (135 / 199) | +0.70 (+0.62…+0.75) | 70,783,024 (16.07%) |
| 43 | B−C | -0.005611 [-0.011688, -0.000146] | +0.626 | +7 (161 / 154) | +0.06 (-0.11…+0.15) | 70,202,466 (15.94%) |
| 44 | B−A | -0.004913 [-0.011026, +0.001419] | -0.058 | +40 (189 / 149) | +0.70 (+0.63…+0.70) | 71,077,639 (16.14%) |
| 44 | B−C | -0.001173 [-0.008300, +0.006442] | -0.371 | +51 (191 / 140) | -0.04 (-0.05…+0.03) | 70,202,415 (15.94%) |

Bootstrap intervals resample the same 48 held-out articles 10,000 times per contrast. Each article contributes 127 aligned next-token positions. ARC wins count questions that B alone answered correctly, and losses count the reverse. This is one fixed evaluation panel shared across calibration seeds. The intervals describe variation over held-out articles.

## Weights, memory and reproducibility

| Seed | Minimum | p10 | Median | p90 | Maximum | Mean |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.250 | 0.825 | 1.015 | 1.154 | 1.380 | 1.000000 |
| 43 | 0.250 | 0.819 | 1.016 | 1.157 | 1.373 | 1.000000 |
| 44 | 0.250 | 0.823 | 1.017 | 1.163 | 1.377 | 1.000000 |

At each seed, A/B/C have different first-group Hessian hashes. B changes codes in all 196 projections relative to either control, with identical BF16 scales. The small all-ones control reproduced the entire stock export byte-for-byte. The CPU cross-check gave exactly the same 320 weights as pinned QDA.

| Arm | Teacher peak GiB allocated/reserved | GPTQ peak GiB allocated/reserved | Export peak GiB allocated/reserved |
|:---|---:|---:|---:|
| A | — | 1.787 / 2.010 | 1.224 / 2.010 |
| B | 2.882 / 3.268 | 1.787 / 3.271 | 1.224 / 3.271 |
| C | 2.882 / 3.268 | 1.787 / 3.271 | 1.224 / 3.271 |

The memory table gives the maximum observed per phase across seeds and repeats, including resident weights. Reserved memory includes the caching allocator's earlier allocations. The raw JSON retains all stage-local measurements, article row/offset selections, token and checkpoint hashes, question correctness bitsets, per-article KL/NLL, and device occupancy.

The runs used an NVIDIA H100 80 GB, driver 580.126.20, CUDA 13.4, PyTorch 2.14.0a0+4fdf77b940.nv26.8.63802676, Transformers 5.21.0, compressed-tensors 0.20.2a20261103 and Python 3.12.3. The packed reload uses Transformers with eager attention and BF16 dequantization. This measures offline quantization and resulting output distributions and accuracy.

[Commands, model and data revisions](README.md) · [Per-run data](results.json) · [H100 smoke controls](smoke.json) · [QDA parity](qda-parity.json)
