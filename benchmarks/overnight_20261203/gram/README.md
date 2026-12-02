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
