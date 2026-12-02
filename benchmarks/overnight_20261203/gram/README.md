# PR #3591 regression on a4497147

The independent test checkout resolved `llmcompressor.__file__` to its own
`src/llmcompressor/__init__.py`. Full revision
`a44971474b08ce54095ab4661ebe3ea267226973`. The container had a zero-byte
`nvidia-smi` executable, no numbered NVIDIA device nodes, and a CUDA 13.4
PyTorch build reporting zero devices. GPU model, free memory, and utilization
were unavailable. See [environment](preflight.txt) and [complete pytest output](pytest-first.txt).

| Test on PR head | Passed | Skipped | Observed coverage |
|---|---:|---:|---|
| GPTQ loss masks | 7 | 0 | Includes a CPU OneShot with no mask, an all-ones mask, and a prefix mask |
| Expert Gram scope | 0 | 1 | Same-stream hit and different-stream fallback both require CUDA |
| Ordinary expert OneShot, no mask | 0 | 1 | One Gram expected for four updates on CUDA |
| Ordinary expert OneShot, with mask | 0 | 1 | Four Grams expected on CUDA |

Pytest exited 0. The three expert assertions still require execution on a CUDA
worker. The four-pair H100 result of 3.97% belongs to the previous code revision
`8a7bdd1d06c461f6ed7158c8f1e8085003d18b6a`, against `f8f81b8d`.
[Original measurements](https://github.com/Nankago/llm-compressor/blob/cb6bf544e13482c098b5406fcb67a5dd9946e00e/benchmarks/gptq_moe/results/gram-integration.md)

## Reproduction

Run from the detached PR head, using the package versions in the environment
record and a Hub cache containing `nm-testing/tinysmokellama-3.2`. An editable
build generates `src/llmcompressor/version.py`.

```bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 HF_HUB_CACHE="$TEST_CACHE"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TMPDIR="$(mktemp -d)"
python -c 'from pathlib import Path; import llmcompressor, torch; assert Path(llmcompressor.__file__).resolve() == Path("src/llmcompressor/__init__.py").resolve(); print(torch.cuda.is_available(), torch.cuda.device_count())'
python -m pytest -rA \
  tests/llmcompressor/modifiers/gptq/test_expert_gram.py \
  tests/llmcompressor/modifiers/gptq/test_loss_mask.py
```

For a CUDA rerun, expose one available card using `CUDA_VISIBLE_DEVICES` and
check that all ten cases pass. The environment record and complete output above
belong to the CPU-only allocation.

## Granite CPU export comparison

All **7,274 tensors** had identical key names, shapes, dtypes, and raw value
bytes across the baseline and PR head exports. This includes 2,400 packed
weights, 2,400 scales, 2,400 weight shapes and 74 other weights. Both complete
`model.safetensors` files had SHA-256
`9480e21612ee737907cea8dbad5cc46dc8f0a4cbafa7ba90cc98f146c6ff12e8`.
The [comparison summary](granite-comparison.json) and [per-key manifest](granite-tensors.json.gz)
contain the checks for this pair.

| Fresh process | Load + linearize, s | OneShot, s | Export, s | CUDA peak allocated / reserved |
|---|---:|---:|---:|---|
| [Baseline 258560ba](granite-base.json) | 1.795 | 1,173.826 | 3.399 | unavailable |
| [PR head a4497147](granite-head.json) | 1.654 | 1,167.898 | 3.612 | unavailable |

One sequential AB pair ran with eight CPU threads per arm on a Xeon Platinum
8468V. Both input and group digests matched the original experiment. The PR
requires a CUDA input for Gram reuse, so this validates end-to-end CPU fallback
and export parity. Concurrent CPU work and a single pair limit timing
interpretation. These measurements provide no CUDA performance estimate.
[Complete baseline log](granite-base.txt.gz) · [Complete PR head log](granite-head.txt.gz)

## Granite pair reproduction

Use the original Granite 3.1 1B-A400M Base BF16 snapshot at revision
`408b6e90baab8cf24f4aa9f8e19703ffa0a53b29`. Both arms verify both shard
hashes and all 65,536 original WikiText calibration tokens before loading.
The driver checks the ordered module-name hash for 25 sequential subgraphs.
It selects W4A16, group size 128, `imatrix_mse`, GPTQ block size 128, damping
0.01, automatic GPTQ batching, batch size one, full expert calibration, error
propagation, and CPU activation offload. Each arm starts in a fresh process.

Set `BASE` and `HEAD_SRC` to independent checkouts of the two SHAs below, with
their build-generated version modules present. `MODEL` points to the verified
snapshot and `BANK` to the original `tokens.npy`. Run from this report directory.

```bash
set -eu
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=''
out="$(mktemp -d)"
PYTHONPATH="$BASE/src" python granite_pair.py --device cpu --threads 8 \
    --model "$MODEL" --tokens "$BANK" --output "$out/base" \
    --expected-sha 258560ba1a598d9e2bb6f6dcaedd46adea8b6d4c >"$out/base.log" 2>&1
PYTHONPATH="$HEAD_SRC/src" python granite_pair.py --device cpu --threads 8 \
    --model "$MODEL" --tokens "$BANK" --output "$out/head" \
    --expected-sha a44971474b08ce54095ab4661ebe3ea267226973 >"$out/head.log" 2>&1
python compare_exports.py "$out/base/export" "$out/head/export" \
    "$out/comparison.json" --manifest "$out/tensors.json.gz"
```

For an H100 pair, expose one idle GPU by UUID, switch both invocations to
`--device cuda --threads 2`, and set OMP and MKL thread counts to two.
The driver synchronizes around OneShot, resets CUDA peak statistics at entry
and records allocated and reserved bytes before export. Its CUDA memory cap
matches the original H100 driver. [Original experimental protocol](https://github.com/Nankago/llm-compressor/blob/cb6bf544e13482c098b5406fcb67a5dd9946e00e/benchmarks/gptq_moe/results/gram-integration.md)
