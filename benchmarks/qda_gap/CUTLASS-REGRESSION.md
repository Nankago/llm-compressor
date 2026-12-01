# Hopper W4AFP8 packed-weight regression

This test exercises two one-hot input vectors (columns 7 and 8) of the deterministic stock GPTQ fixture. Its 128 × 256 weight matrix is kept at a supported kernel shape. Sixteen output rows probe the entire signed INT4 grid, and 112 rows retain the original stock nibbles. It calls vLLM's registered parameter loaders for packed INT32 weights and BF16 group scales, its post-load transforms and the real GEMM. A dispatch recorder requires two calls to `_C.cutlass_w4a8_mm.default` from `CutlassW4A8LinearKernel`.

Both the full layer and the first 128-column shard are checked against the BF16 result of the FP8 reconstruction with token-then-channel rescaling. The test asserts a unique minimum over all 16 measured levels. On column 7 the whole-layer winner is −4 for source −2.59375. On column 8 the winner switches from −4 in the whole layer to −3 in the first shard for source −2.5625. A negative control doubles the scale actually loaded into vLLM while keeping the expected outputs fixed. It must raise a reconstruction mismatch. `--wrong-scale` also exposes this failure to an external test runner.

## Run on one idle H100

Use the pinned code and the two Python environments from the parent study. This run used LLMC source `18b10e2d7269e332c05eef4dda52adf74c08872e`, compressed-tensors `0.20.2a20261103` in the export process and vLLM `0.34.0` in the serving process. Set `QPY`, `VPY`, `QDA`, `GPU` and a fresh `OUT` directory. The fixture is generated locally. No pretrained checkpoint is needed for this test. [Parent study and environment](README.md)

```bash
# From the repository root. GPU is an idle physical H100 UUID.
export CUDA_VISIBLE_DEVICES="$GPU" VLLM_PLUGINS="" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$QDA/packages/qda-quant/src${PYTHONPATH:+:$PYTHONPATH}"
test "$(git -C "$QDA" rev-parse HEAD)" = dc39a02bfd87bb2790e34001708d54ce9131e076
mkdir -p "$OUT"
"$QPY" benchmarks/qda_gap/fixture.py "$OUT/fixture.safetensors"
"$VPY" benchmarks/qda_gap/test_cutlass_rounding.py "$OUT/fixture.safetensors" --out "$OUT/basis.json"
# Standalone fault injection, expected nonzero exit with ReconstructionMismatch.
"$VPY" benchmarks/qda_gap/test_cutlass_rounding.py "$OUT/fixture.safetensors" --wrong-scale
```

With pytest installed in the serving environment, the guarded negative control runs inside the same regression test:

```bash
W4AFP8_FIXTURE="$OUT/fixture.safetensors" "$VPY" -m pytest -q benchmarks/qda_gap/test_cutlass_rounding.py
```
