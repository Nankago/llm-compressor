# Qwen3-0.6B W4AFP8 RTN on two Hopper GPUs

This experiment compares three packed RTN checkpoints with the same vLLM tensor-parallel engine. It extends the [individual shard GEMMs](README.md#from-saved-scale-to-a-real-gemm) with complete model inference, vocabulary gathering and distributed reductions.

## Results

| Checkpoint | Full-vocabulary KL ↓ | WikiText PPL ↓ | ARC-Easy correct / 2,376 | Accuracy |
|---|---:|---:|---:|---:|
| BF16 teacher | 0.000000 | 59.3354 | 1,442 | 60.69% |
| Ordinary RTN | 0.525117 | 93.3313 | 1,260 | 53.03% |
| Whole-layer RTN | 0.489843 | 87.7264 | 1,203 | 50.63% |
| Rank-local RTN | 0.481336 | 87.8051 | 1,246 | 52.44% |

| Paired difference | KL change (95% paragraph bootstrap) | PPL change | ARC gained / lost | Net correct |
|---|---:|---:|---:|---:|
| Whole − ordinary | -0.035274 [-0.046120, -0.024555] | -5.6049 | 139 / 196 | -57 |
| Local − ordinary | -0.043781 [-0.054192, -0.033534] | -5.5262 | 152 / 166 | -14 |
| Local − whole | -0.008508 [-0.013214, -0.003703] | +0.0787 | 122 / 79 | +43 |

Against the whole-layer export, local reselection lowered mean KL by 0.008508. Its paired interval excludes zero. ARC-Easy moved by +43 questions (+1.81 percentage points). The largest absolute target-logprob disagreement with the public API across all four runs was 3.3e-06. PPL was 0.0787 higher than whole-layer RTN, and ordinary RTN answered 14 more ARC-Easy questions than rank-local RTN. The measured KL gain supports testing a TP-aware GPTQ solver with calibration. All three checkpoints studied here use RTN.

## What changes between checkpoints

- **Ordinary RTN** uses LLM Compressor's data-free `QuantizationModifier` with `scheme="W4AFP8"`, `targets="Linear"`, and `ignore=["lm_head"]`. The compressed checkpoint uses signed INT4 group weights, group size 128, BF16 stored scales and dynamic per-token E4M3 activations. All three exports share this configuration and source checkpoint. RTN requires no calibration examples.
- **Whole-layer RTN** selects the nearest of the 16 levels predicted after FP8 rounding of the group scale and the INT4 product. The selector starts from round-to-even on the uniform grid and changes the code only for a strict distance improvement. Zero-scale groups retain their original codes. Channel factors are derived across each output row's entire input dimension.
- **Rank-local RTN** applies that same selector to the two contiguous input slices of each of the 28 output and 28 down projections. Output-sharded projections keep the whole-layer codes. Original BF16 weights, saved scales, tie rule and source nibbles are common. A same-GPU whole-layer reconstruction matched all 146,800,640 comparison codes in the 56 projections. Splitting K changed 4,933,576 codes (3.3607%), reproducing the earlier independent shard count. Every repacked row-projection tensor was unpacked and verified before export.

A preliminary CPU version of the same selector differed from the existing GPU whole-layer checkpoint at 72,555 codes. Both formal reselection paths use CUDA. The failed CPU comparison establishes that device parity must be checked before attributing a difference to sharding.

## Evaluation

The teacher and all three candidates used Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`. All four serving runs used the same two physical H100 80 GB GPUs, vLLM 0.34.0 multiprocessing with TP=2, BF16 model dtype, eager execution, prefix caching disabled, maximum length 512, 32 sequences, 1,024 batched tokens, KV memory utilization 0.20 and seed 13. Each rank reported 28 output projections with K=2,048 sliced to 1,024, and 28 down projections with K=3,072 sliced to 1,536. Packed candidates must report the dense `CutlassW4A8LinearKernel` on both ranks. The guard records GPU occupancy before and after every run. The serving environment used PyTorch 2.14.0+cu130, compressed-tensors 0.17.0, Transformers 5.22.0 and PyArrow 26.0.1. The quantization environment and source snapshots are documented in the [original experiment](README.md#reproduce).

- **WikiText-2 test.** 128 fixed paragraphs, seed 727, 9,355 next-token positions. Both ranks participate in vocabulary-logit gathering. The reader computes full-vocabulary teacher-to-candidate KL using natural-log FP32 log-softmax and FP64 accumulation. Perplexity is the exponential of the token-weighted mean negative target log probability. Each captured target log probability is independently checked against vLLM's public prompt-logprob API.
- **ARC-Easy test.** all 2,376 questions and 9,501 answer choices. The scorer adds the unnormalized log likelihood of each complete answer text after the question prefix. Original gold labels, question indices, score start offsets and all token IDs were verified identical across all four tokenizers, SHA-256 `20f2a7d66184f16ed86267bbd8d6f976e797001daa33932b9b6734708b563087`.
- **Paired uncertainty.** the reported WikiText intervals use 10,000 paired paragraph resamples, weighting by valid positions within each sample, seed 727. The ARC contrasts count questions newly gained and lost on this fixed test set. Each checkpoint was scored once.

## Reproduce

Use the two environments and pinned model, dataset and QDA revisions in the [existing setup](README.md#reproduce). Set `M06`, `TEST`, `ARC`, `QPY`, `VPY`, `QDA`, and absolute `OUT` as documented there, and `GPU0`, `GPU1` to the physical UUIDs of two free Hopper cards. The guard interpreter `GPY` needs `psutil` and `pynvml`. Run the following from the repository root. The first three commands after the environment setup may be skipped if the matching fixed inputs and RTN checkpoints already exist.

```bash
S="$PWD/benchmarks/qda_gap"
mkdir -p "$OUT"
export PYTHONPATH="$S:$PWD/src:$QDA/packages/qda-kl/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 VLLM_PLUGINS='' VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TRITON_CACHE_DIR="$OUT/cache/triton" TORCHINDUCTOR_CACHE_DIR="$OUT/cache/inductor"
export CUDA_CACHE_PATH="$OUT/cache/cuda" VLLM_CACHE_ROOT="$OUT/cache/vllm"
export CUDA_VISIBLE_DEVICES="$GPU0"
"$QPY" "$S/tokens.py" "$M06" "$TEST" "$OUT/tokens.json"
"$QPY" "$S/build.py" "$M06" "$OUT/packed" --packed
"$QPY" "$S/recode.py" "$M06" "$OUT/packed" "$OUT/final-product" --mode product
"$QPY" "$S/tp2_recode.py" "$M06" "$OUT/packed" "$OUT/final-product" \
    "$OUT/ranklocal-gpu" "$OUT/recode-gpu.json" --device cuda

export CUDA_VISIBLE_DEVICES="$GPU0,$GPU1"
for arm in teacher stock whole local; do
    args=()
    case "$arm" in
      teacher) model="$M06"; args=(--make-reference);;
      stock) model="$OUT/packed";;
      whole) model="$OUT/final-product";;
      local) model="$OUT/ranklocal-gpu";;
    esac
    "$GPY" "$S/tp2_guard.py" "$OUT/tp2-$arm.device.json" "$VPY" \
        "$S/tp2_evaluate.py" "$model" "$OUT/tokens.json" \
        "$OUT/teacher-tp2" "$ARC" "$OUT/tp2-$arm.json" "${args[@]}"
done
"$VPY" "$S/tp2_summary.py" "$OUT" "$OUT/tp2-results.json" "$ARC" \
    "$M06" "$OUT/packed" "$OUT/final-product" "$OUT/ranklocal-gpu"
```

The [reduced results](tp2-results.json) contain per-paragraph sufficient statistics, per-question correctness bitsets (little-endian), per-rank runtime checks, checkpoint hashes and every per-module comparison count. Checkpoints, reference log probabilities and raw engine logs are retained outside Git.
