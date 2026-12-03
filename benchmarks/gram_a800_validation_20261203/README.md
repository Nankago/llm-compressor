# GPTQ expert Gram reuse on A800

The three CUDA regression cases in LLM Compressor PR #3591 passed on December 3, 2026. The checkout was clean at `a44971474b08ce54095ab4661ebe3ea267226973`.

| Component | Version |
| --- | --- |
| GPU | 1 × NVIDIA A800-SXM4 80 GB |
| NVIDIA driver | 580.126.09 |
| Python | 3.12.3 |
| PyTorch | 2.10.0+cu128 |
| CUDA runtime | 12.8 |
| Transformers | 5.24.0 |
| compressed-tensors | 0.20.2a20261130 |
| pytest | 9.2.0 |

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
  python -m pytest -v -rA tests/llmcompressor/modifiers/gptq/test_expert_gram.py
```

```text
PASSED tests/llmcompressor/modifiers/gptq/test_expert_gram.py::test_scoped_gram_matches_independent_updates
PASSED tests/llmcompressor/modifiers/gptq/test_expert_gram.py::test_oneshot_uses_shared_expert_gram[False-1]
PASSED tests/llmcompressor/modifiers/gptq/test_expert_gram.py::test_oneshot_uses_shared_expert_gram[True-4]
3 passed, 16 warnings in 3.30s
```

- The scoped test checked bitwise Hessian agreement and matching sample counts. It exercised same-stream reuse, cross-stream and mask fallback, cloned and mutated inputs, and cleanup after an exception.
- The offline Tiny Mixtral OneShot cases observed one Gram computation without a loss mask and four with a loss mask, as asserted. All four targeted expert projections acquired quantization scales.
- The rental image's PyTorch 2.8 passed the scoped test but both OneShot cases stopped in the existing memory logger, which calls `torch.accelerator.max_memory_allocated`. The result above uses the repository's supported PyTorch 2.10.

The first run covered the targeted CUDA regression file and its two synthetic OneShot cases. The broader regression and Granite runs are recorded below.

[Upstream PR #3591](https://github.com/vllm-project/llm-compressor/pull/3591)

## Follow-up CUDA regression on the same checkout

`test_expert_gram.py` and `test_loss_mask.py` together finished with **10 passed, 19 warnings in 3.14s**. The seven additional cases cover GPTQ masking and a pretrained TinySmokeLlama OneShot. The run used the same GPU and software versions.

## Granite W4A16 export and timing

The baseline was `258560ba1a598d9e2bb6f6dcaedd46adea8b6d4c`. The candidate was the exact PR head above. Each arm ran in a fresh Python process. OneShot timing synchronizes CUDA and excludes model loading, linearization, and export.

Granite 3.1 1B-A400M Base revision `408b6e90baab8cf24f4aa9f8e19703ffa0a53b29` used the pinned WikiText-2 raw train token bank with 64 × 1,024 tokens. Both arms used 25 fixed sequential subgraphs, batch size one, all-expert calibration, CPU activation offload, error propagation, group size 128, `imatrix_mse`, and automatic GPTQ batching. The driver capped CUDA allocations at 4.5% of physical device memory, as in the prior reproduction.

| Pair and order | Baseline, s | PR head, s | Saved, s | Saved |
| --- | ---: | ---: | ---: | ---: |
| 1, baseline then PR head | 70.685 | 67.864 | 2.821 | 3.99% |
| 2, PR head then baseline | 69.609 | 65.615 | 3.994 | 5.74% |

The paired medians were **3.408 s** and **4.86%**. Peak allocated memory was 1,180.77 MiB on both arms. Peak reserved memory was 1,864 MiB at baseline and 1,884 MiB with the PR. Across the four exports, all **7,274 tensors** matched in key, dtype, shape, and raw value bytes. All four complete safetensors files also had the same SHA-256.

[Per-arm metrics and export results](granite-gram-pairs.json) · [Pairing driver](https://github.com/Nankago/llm-compressor/blob/b64e1a69e31b072ef48e0e55937ac7ec586d83a0/benchmarks/overnight_20261203/gram/granite_pair.py) · [Calibration token preparation](https://github.com/Nankago/llm-compressor/blob/44cad4b8067d9de80a26c7a6399080d0a4601b4f/benchmarks/gptq_moe/wikitext_calibration.py)

## BF16 Gram microbenchmark

The microbenchmark compares the stock GPTQ Gram helper against BF16 `torch.mm` with FP32 output and post-multiplication scaling by 2. The table disables reduced-precision BF16 reduction. Each entry uses the median of six paired CUDA-event batches of 150 calls on the same synthetic BF16 input. FP64 matrix products serve as the numerical reference.

| FP32 matmul mode | Features × tokens | Stock, µs | BF16, µs |
| --- | --- | ---: | ---: |
| highest | 512 × 1,024 | 71.16 | 23.03 |
| highest | 1,024 × 128 | 40.78 | 22.11 |
| highest | 1,024 × 1,024 | 147.88 | 27.02 |
| highest | 2,048 × 1,024 | 492.67 | 74.12 |
| high | 512 × 1,024 | 36.70 | 22.06 |
| high | 1,024 × 128 | 34.31 | 21.88 |
| high | 1,024 × 1,024 | 46.03 | 23.66 |
| high | 2,048 × 1,024 | 114.73 | 73.83 |

Across these synthetic shapes the BF16 path's largest relative Frobenius error versus FP64 was approximately 3.25 × 10⁻⁶. The results measure the Gram calculation in isolation.

[Microbenchmark script](gram_precision.py) · [All timings and errors](precision-microbench.json)

## Granite activation cache on CPU versus GPU

Both arms ran on the PR head with the same model, token bank, memory cap, and subgraph grouping as the Gram reuse comparison. The only setting changed was `sequential_offload_device`, using either `"cpu"` or `"cuda"`. Each arm started in a fresh process. A separate precision experiment ran between pairs 2 and 3.

| Pair and order | CPU cache, s | GPU cache, s | Saved |
| --- | ---: | ---: | ---: |
| 1, CPU then GPU | 66.554 | 61.209 | 8.03% |
| 2, GPU then CPU | 66.307 | 64.376 | 2.91% |
| 3, CPU then GPU | 65.965 | 62.580 | 5.13% |
| 4, GPU then CPU | 69.338 | 62.861 | 9.34% |

The paired medians were **4.365 s** and **6.58%**. GPU caching increased peak allocated memory from 1,180.77 to 1,447.50 MiB in every pair. Peak reserved memory was 1,884 MiB for CPU caching and 1,854 MiB for GPU caching. Each pair had zero mismatches across 7,274 tensors. All eight model safetensors files matched the Gram reuse comparison's file SHA-256.

[Per-arm memory and timings with export comparison](granite-offload-pairs.json)

## Granite OneShot with BF16 Gram inputs

This experiment used the PR checkout and changed the GPTQ Gram helper at runtime for CUDA BF16 inputs. The stock helper converted inputs to FP32, multiplied by √2 and formed the Gram. The candidate used BF16 inputs, FP32 output, disabled reduced-precision BF16 reduction, and multiplied the result by 2. Both arms kept the stock settings for all other operations, including CPU activation caching. The driver confirmed 56,832 BF16 Gram calls in the candidate's first arm.

The recipe still consumed the pinned 65,536 training tokens. Evaluation used teacher-forced eager forwards on the freshly quantized models and the same linearized BF16 teacher, after OneShot and export. Evaluation used the first consecutive 256-token WikiText-2 raw windows from each held-out split. There are 255 predicted tokens per window. KL below is teacher-to-quantized KL over the full vocabulary, in nats per token. The validation and test parquet files at revision `b08601e04326c79dfdd32d625aee71d232d685c3` had SHA-256 values `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c` and `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`, respectively.

[Patch to the pairing driver](granite-precision-driver.patch) · [Held-out evaluator](granite_logits.py)

| Pair and order | Stock, s | BF16, s | Saved | Held-out tokens | Stock KL | BF16 KL | Stock NLL | BF16 NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1, stock then BF16 | 67.759 | 65.216 | 3.75% | 1,020 validation | 0.113484 | 0.106796 | 2.03859 | 2.02730 |
| 2, BF16 then stock | 68.217 | 64.064 | 6.09% | 4,080 test | 0.157772 | 0.158323 | 2.55180 | 2.57561 |

The paired medians were **3.348 s** and **4.92%**. Peak allocated and reserved memory stayed at 1,180.77 and 1,884 MiB. Both BF16 exports matched each other byte for byte. Against the stock export, 2,377 packed weights and 2,300 weight scales changed. KL decreased by 5.89% on the validation sample and increased by 0.35% on the test sample. The held-out results cover one model, one calibration bank and two contiguous WikiText samples. Downstream task accuracy and behavior on other models remain unmeasured.

For reproduction, apply the driver patch to the original `granite_pair.py` with `patch -o granite_precision_pair.py granite_pair.py < granite-precision-driver.patch` and place `granite_logits.py` beside it. Use the original pairing driver arguments, plus `--validation PATH`. Start with a teacher-only process that omits `--teacher`, then pass its output `teacher.safetensors` as `--teacher PATH` to fresh `--gram stock` and `--gram bf16` processes. Set `LLMC_EVAL_WINDOWS=4` for validation and `LLMC_EVAL_WINDOWS=16` for test. OneShot timing ends before export and evaluation.

[Validation round and export comparison](granite-precision-r1.json) · [Test round and export comparison](granite-precision-r2.json)
