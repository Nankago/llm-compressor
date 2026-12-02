# Two-rank expert ownership and GPTQ on CPU/Gloo

A separate process generated the single-process reference. Two Gloo ranks then calibrated one replicated linear layer and one distinct expert per rank. All layers have 32 input and 32 output features. Five sequences of 21 tokens use fixed per-sequence input seeds and deterministic top-1 routing. Sample 0 visits only expert 0 and sample 4 visits only expert 1. Activations, weights and Hessians use FP32. Weights are quantized to signed symmetric INT4 with groups of 16.

| Tensor owner | Routed tokens | Reference / two-rank sample count | Maximum absolute Hessian difference | Scale and zero point | Packed export |
| --- | ---: | ---: | ---: | --- | --- |
| Shared, solved on rank 0 | 105 | 5 / 5 | 0.000030517578125 | Byte equal | 3 / 3 byte equal |
| Expert 0 on rank 0 | 66 | 4 / 4 | 0 | Byte equal | 3 / 3 byte equal |
| Expert 1 on rank 1 | 39 | 4 / 4 | 0 | Byte equal | 3 / 3 byte equal |

The Hessian comparison uses `atol=3e-5`, `rtol=1e-6`. The shared FP32 accumulation order changes when two partial sums are reduced. All three GPTQ solves completed without an RTN fallback. Group scales and zero points come from the weight-only memoryless min/max observer. The packed weights additionally test the result of the Hessian-dependent solve.

Rank 0 starts with sequences 0, 2 and 4. Rank 1 starts with sequences 1 and 3. Each rank runs the shared layer on its inputs. Both ranks reduce the shared Hessian sum and sample count to rank 0. A variable-size Gloo all-to-all sends token IDs and corresponding hidden states to their expert owners. Each owner regroups tokens by sequence, accumulates its own expert's Hessian and sample count, and solves its expert locally. One GPTQ sample counts one nonempty sequence for a layer. No expert Hessian enters a collective. Rank 0 broadcasts the packed shared state so both replicas can check it. Each expert is instantiated only on its owner during the distributed solve.

Each owner exports a safetensors shard through the prototype using compressed-tensors' per-module packing. Rank 0 writes the shared copy. After a barrier, the verifier checks that the shard key sets are disjoint and their union equals the reference. For all nine `weight_packed`, `weight_scale` and `weight_shape` entries, dtype, shape and raw tensor bytes match. Symmetric zero points are checked before packing. The full measurements are in [comparison.json](comparison.json).

This harness exercises the production `accumulate_hessian`, observer, `quantize_weight` and `PackedQuantizationCompressor` implementations. It supplies the EP ownership policy, activation dispatch, shared-statistic reduction and shard assembly explicitly. Integrating these boundaries with OneShot's distributed module scheduler, model-wide saving, and larger EP groups remains separate work.

## Reproduce

Source base `a44971474b08ce54095ab4661ebe3ea267226973`. The tested harness has Git blob ID `f9021ddfcfd5ece25188d4fa0c5491776996f513`. Python 3.12.3, torch `2.14.0a0+4fdf77b940.nv26.8.63802676`, compressed-tensors `0.20.2a20261103` and transformers `5.24.0` were used. From a checkout with the package installed, run

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONPATH="$PWD/src" GLOO_SOCKET_IFNAME=lo
out="$(mktemp -d)"
script=benchmarks/overnight_20261203/ep-gloo/ep_gloo.py
python "$script" single "$out"
python -m torch.distributed.run --standalone --nproc-per-node=2 "$script" two-rank "$out"
cat "$out/comparison.json"
```

Both commands passed on their first run. [Single-process log](single.log) and [two-rank log](two-rank.log).
