# Qwen3-0.6B W4A16 blockwise QAD

On December 3, 2026, both CPU smoke arms completed GPTQ, exported all 196 Linear projections, reloaded the packed weights into BF16, and produced finite logits over 151,936 vocabulary entries. All 702 tensors had identical raw bytes across the two exports. QAD ran three optimizer steps in each of the 28 decoder blocks on this four-sample calibration set.

The host exposed zero CUDA devices. Formal GPU seeds 42 and 43, full-split PPL, full ARC-Easy and CUDA memory measurements remain open. The smoke establishes execution and grid equivalence at 128 calibration tokens. It supplies no evidence for a quality difference at 32,768 tokens.

## CPU smoke, seed 42

| Arm | Model load s | OneShot s | Export s | Reload s | Packed projections | Peak CUDA allocated / reserved |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A, GPTQ | 0.94 | 66.45 | 1.62 | 0.51 | 196 | unavailable |
| B, GPTQ + QAD | 0.91 | 79.42 | 1.30 | 0.74 | 196 | unavailable |

| Reloaded model | Full-vocabulary KL, 62 positions | WikiText-2 prefix PPL, 64 predictions | ARC-Easy correct / scored |
| --- | ---: | ---: | ---: |
| BF16 teacher | 0.0000 | 47.0752 | 7 / 8 |
| A | 0.5290 | 63.4563 | 7 / 8 |
| B | 0.5290 | 63.4563 | 7 / 8 |

The KL panel samples two 32-token test articles. PPL in this table uses a separate 65-token prefix of the concatenated test corpus. ARC uses eight fixed test questions. See the [quality record](evidence/quality.json), [A build](evidence/A-build.json) and [B build](evidence/B-build.json).

Each arm starts from Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`, using identical ordered WikiText-2 windows. Both use symmetric weight-only INT4, group size 128, static activation order, memoryless min/max, GPTQ block size 128 and damping 0.01. Batch size, solved layers per GPTQ batch, and decoder blocks per sequential subgraph are all one. The LM head keeps its original precision. We set `propagate_error=False` to keep original floating-prefix inputs identical for every block. B adds one epoch with `reobserve_weights=False`, AdamW learning rate 2e-6, accumulation one and the default validation split. B restores the best validation weights before materialization.

The same event probe in both arms hashes each projection's full qparams immediately after its GPTQ solve and before any local QAD update. It checks names, shapes, dtypes and raw bytes. The common manifest hashes to `5a1fb17b0fd6aa38c264b360e6ae82784ac2aedc1967918bd028deec1bd2cac3`; both complete packed files hash to `49d747a707b6d7fd28b6d75ef8b2eb5f96757e12b35985a6668fa1486b91b3b8`. The OneShot interval includes the probe and excludes loading, export, reload and quality evaluation. CUDA runs synchronize both boundaries and reset peak allocated/reserved immediately before OneShot. Both smoke arms used four CPU threads. [Grid manifest](evidence/paired-grid.json)

The initial driver passed a nested quantization dictionary as `scheme`; the modifier rejected it at construction. Supplying the explicit dictionary under `config_groups.group_0` resolved the configuration error. Both successful runs used that configuration. The full text logs retain the warning, traceback and per-block updates. Their workspace prefix is abbreviated to `$WORKSPACE`. [Initial failure](evidence/first-attempt.txt) · [A log](evidence/A.txt) · [B log](evidence/B.txt)

## Reproduce

Use editable llm-compressor at `a44971474b08ce54095ab4661ebe3ea267226973`, Python 3.12, PyTorch 2.14.0a0+4fdf77b940.nv26.8.63802676, Transformers 5.24.0, compressed-tensors 0.20.2a20261103, datasets 5.0.1 and PyArrow 25.0.1. Use a separate checkout of the fork at `44bbaa212febe9549df5a53a042204401410e609` for the existing token sampler, packed-loader verification and ARC scorer. The program verifies the weight and dataset digests. [Model](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) · [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3) · [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453) · [Pinned evaluation helpers](https://github.com/Nankago/llm-compressor/tree/44bbaa212febe9549df5a53a042204401410e609/examples/gptaq)

From the directory containing this report, with the target Python environment active and the model/data paths pointing to the pinned snapshots, run:

```bash
export EVAL_TOOLS=/path/to/llmc-weight-activation/examples/gptaq
export MODEL=/path/to/Qwen3-0.6B
export TRAIN=/path/to/wikitext-train.parquet TEST=/path/to/wikitext-test.parquet
export ARC=/path/to/arc-easy-test.parquet
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
OUT=/tmp/qad-cpu-smoke-42 bash run-pair.sh cpu 42 smoke

nvidia-smi
export CUDA_VISIBLE_DEVICES=0   # select the available GPU or its UUID
OUT=/tmp/qad-gpu-smoke-42 bash run-pair.sh cuda 42 smoke
OUT=/tmp/qad-gpu-42 bash run-pair.sh cuda 42 formal
# Publish the first complete pair before running the next line.
OUT=/tmp/qad-gpu-43 bash run-pair.sh cuda 43 formal
```

Each formal seed requests 128 distinct WikiText-2 raw train windows × 256 tokens. The scorer measures teacher-to-student KL in nats over the entire vocabulary on 6,096 held-out predictions (48 articles, 128 tokens, fixed seed 7651). For full corpus PPL it joins every WikiText-2 raw test row with two newlines, tokenizes without special tokens and scores every next token once with context up to 1,024 and stride 512. The ARC scorer ranks choices by total conditional answer log likelihood for all 2,376 questions. Evaluation uses Transformers BF16 eager inference after reloading and verifying every exported projection against compressed-tensors decompression. Per-seed JSON includes denominators and individual ARC correctness bits.
