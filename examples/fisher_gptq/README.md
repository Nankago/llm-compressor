# Fisher-weighted W4A16 GPTQ

[Qwen3-0.6B results and paired comparisons](RESULTS.md) · [Qwen3-4B replication and outlier](RESULTS-4B.md)

TF32 is disabled for all three arms and for the FP64 hand-reference test.

The solver is pinned to LLMC upstream `18b10e2d7269e332c05eef4dda52adf74c08872e`. The fork base `44bbaa212febe9549df5a53a042204401410e609` provides the dense Qwen runner, verified packed loader, article sampling and evaluation. Each arm uses symmetric W4A16, group and block size 128, static actorder, min/max BF16 scales, 0.01 damping and propagation of each quantized block output. All seven projections in all 28 blocks are quantized. The embeddings and tied head stay BF16.

A supplies unchanged activations to the upstream `accumulate_hessian`. B multiplies FP32 inputs by the square root of the scalar Fisher weight and calls the same helper. C deranges whole weight rows with a fixed CPU generator independent of evaluation. This preserves every position's marginal distribution and each sequence's smoothed trajectory. The helper multiplies by √2, accumulates the resulting Gram, and counts sequences. The runner divides by the actual sequence count as in LLMC's `prepare_batch`. Each projection group's chunks index explicit row slices of the original calibration panel. B/C compute one BF16 teacher pass, FP32 softmax, same-position `1 − sum(p²)`, an up-to-16-position forward mean with FP64 cumulative sums, a global FP32 mean, and floor 0.25. Weights are reused across all layers. [Pinned QDA implementation](https://github.com/humanfia/qda/blob/dc39a02bfd87bb2790e34001708d54ce9131e076/packages/qda-quant/src/qda_quant/engine/token_weights.py)

## Reproduce

Use the [base environment](../gptaq/W4A8.md), Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`, WikiText-2 raw revision `b08601e04326c79dfdd32d625aee71d232d685c3` and ARC-Easy revision `210d026faf9955653af8916fad021475a3f00453`. The runner authenticates source weights and parquet contents against the base experiment's SHA-256 digests.

```bash
export MODEL=/path/to/Qwen3-0.6B
export TRAIN=/path/to/wikitext-2-raw-v1/train-00000-of-00001.parquet
export TEST=/path/to/wikitext-2-raw-v1/test-00000-of-00001.parquet
export ARC=/path/to/ARC-Easy/test-00000-of-00001.parquet
export OUT=/path/to/fresh/fisher-output GPU=GPU-idle-h100-uuid
export PYTHONPATH="$PWD/src:$PWD/examples/gptaq"
export TRITON_CACHE_DIR="$OUT/triton" TORCHINDUCTOR_CACHE_DIR="$OUT/compiler"
TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 NVIDIA_TF32_OVERRIDE=0 CUDA_VISIBLE_DEVICES="$GPU" python -m pytest -q examples/fisher_gptq/test_weights.py
bash examples/fisher_gptq/run.sh smoke
bash examples/fisher_gptq/run.sh formal
python examples/fisher_gptq/summarize.py "$OUT" "$OUT/results.json"
```

Smoke mode runs stock, weighted all-ones, aligned Fisher and shuffled Fisher at 4 × 64. It compares the full stock and unit-weight safetensors byte-for-byte before reloading and scoring all four candidates. Formal mode uses a balanced three-period order at each seed and three fresh processes per arm. Seeds 42/43/44 select 128 distinct train articles × 256 tokens. Completed arms in the same output directory are reused on resume. Each JSON records token hash and article row/offset pairs. Stage-local CUDA allocated and reserved peaks include resident parameters. Reserved memory includes allocator cache from previous phases in each process. Synchronized teacher, quantization and export times sum to one-off total cost. Loading, tokenization and post-build hashing fall outside. Evaluation uses full-vocabulary KL/PPL over 6,096 held-out next-token positions and the complete 2,376-question ARC-Easy test, summing unnormalized answer log likelihood. The device guard logs occupancy before, during and after each run.


## Verified smoke test

On the H100 with four 64-token WikiText training windows, stock and all-one weighted exports matched byte-for-byte, including 440,401,920 INT4 codes, all BF16 scales and the first captured Hessian. All 196 projected weights of each packed export matched the reference unpacker upon reload. Fisher changed 90,348,105 codes versus stock and C changed 89,875,769. Each changed every projection and left the scales identical. The held-out 252-position smoke KL values were 0.255059 (A and ones), 0.279106 (B) and 0.304890 (C). The smoke check establishes functioning paths. It has too few positions to support the main quality conclusion. [Smoke measurements](smoke.json)

The initial CPU/CUDA hand check exposed a host-wide forced TensorFloat32 override, giving a maximum GPU absolute error of 0.00203 relative to the FP64 hand reference. Disabling TF32 for all arms and rerunning the same tolerances passed the CPU and CUDA Gram tests. The CPU-only suite also passed the window/normalization and derangement checks (3 passed, 1 CUDA skip).

The optional CPU parity check runs both implementations against the same BF16 Qwen3 and five 64-token windows, with batches of 2, 2 and 1. All 320 weights matched QDA exactly. [Measured parity](qda-parity.json)

```bash
python examples/fisher_gptq/check_qda.py --qda-src /path/to/qda-dc39a02/packages/qda-quant/src --model "$MODEL" --train "$TRAIN" --out "$OUT/qda-parity.json"
```

## Qwen3-4B replication

The single-seed replication uses the same train and test token hashes as Qwen3-0.6B at seed 42. The loader verifies the three BF16 shards and each of the 252 decoded projection weights. The split scoring mode evaluates one candidate alongside BF16, then checks that the teacher and article positions agree across candidates.

```bash
export MODEL=/path/to/Qwen3-4B
export OUT=/path/to/fresh/fisher-4b-output FISHER_SEEDS=42 FISHER_SPLIT_KL=1
export TRITON_CACHE_DIR="$OUT/triton" TORCHINDUCTOR_CACHE_DIR="$OUT/compiler"
python -m pytest -q examples/fisher_gptq/test_panels.py
bash examples/fisher_gptq/run.sh all
python examples/fisher_gptq/summarize.py "$OUT" "$OUT/results-4b.json" 42
```
