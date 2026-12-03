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

This run covered the targeted CUDA regression file and its two synthetic OneShot cases. The Granite performance and export comparison and the upstream GPU CI suite were outside this run.

[Upstream PR #3591](https://github.com/vllm-project/llm-compressor/pull/3591)
