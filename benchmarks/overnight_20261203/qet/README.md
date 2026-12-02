# HERA/QET candidate on Qwen3 weight matrices

At identical encoded sizes, symmetric groupwise RTN had lower weight and output MSE on all three full Linear weights. QET weight MSE was 2.16×, 2.48× and 1.81× RTN for the query, key and down projections. The output measurements use the input to each layer during a frozen BF16 model forward over one 137-token passage. This sample supports a matrix-level comparison only.

We treat arXiv:2407.03637 as a candidate interpretation of “Hera Quant.” Its v1 is titled HERA and its v4 describes QET. This experiment covers the base algorithm in v4 Sections 3.1–3.2.1. Residual quantization, codebook quantization, KV-cache experiments and model deployment are outside this run's coverage. [v1](https://arxiv.org/abs/2407.03637v1) · [v4](https://arxiv.org/html/2407.03637v4)

## CPU measurements

| Layer (out × in) | Codec | Total bytes | Weight MSE | Layer output MSE | Relative output RMS | Encode ms | Decode ms |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 q_proj (2048 × 1024) | QET | 1,179,664 | 2.11435e−5 | 0.00220505 | 12.54% | 1,196.10 | 71.94 |
| 0 q_proj | RTN | 1,179,664 | 9.79821e−6 | 0.000461368 | 5.74% | 57.41 | 54.51 |
| 13 k_proj (1024 × 1024) | QET | 655,376 | 1.08723e−5 | 0.0297283 | 6.52% | 623.19 | 31.19 |
| 13 k_proj | RTN | 655,376 | 4.37997e−6 | 0.0109922 | 3.97% | 26.96 | 25.46 |
| 27 down_proj (1024 × 3072) | QET | 1,966,096 | 1.03597e−5 | 1.74317 | 8.55% | 1,902.36 | 116.49 |
| 27 down_proj | RTN | 1,966,096 | 5.72203e−6 | 1.01735 | 6.53% | 108.54 | 103.62 |

Both outputs in each error calculation use the same captured input cast to FP32. The reference applies the original BF16 weight cast to FP32. Relative output RMS is the square root of output MSE divided by mean squared reference output, with the ratio taken before the square root.

| Layer | QET codes | Position maps | FP16 codebook | RTN codes | FP16 scales | Bits/weight including header |
|---|---:|---:|---:|---:|---:|---:|
| 0 q_proj | 786,432 | 262,144 | 131,072 | 1,048,576 | 131,072 | 4.50006 |
| 13 k_proj | 393,216 | 131,072 | 131,072 | 524,288 | 131,072 | 5.00012 |
| 27 down_proj | 1,179,648 | 393,216 | 393,216 | 1,572,864 | 393,216 | 5.00004 |

All component sizes are bytes. Each payload has its own 16-byte header for the codec version, rows, columns and tree depth or RTN group size. Residuals consume zero bytes. Decoding takes only these serialized bytes. We checked the actual file sizes, component sums and SHA-256 digests for all six payloads.

## Codec settings

QET partitions adjacent horizontal pairs twice. Each node emits its minima followed by its maxima, with a one-bit flag for each pair. Ties keep the original order. Each non-overlapping pair of columns in the reordered matrix is a separate two-dimensional subspace. A Lloyd fit across all rows uses 64 centers, eight iterations, seeded sampling of initial rows and retention of empty centers. The encoder casts the final centers to FP16, recomputes assignments against those stored values, and packs each vector index into six bits. The decoder gathers centers and reverses both levels of swaps.

RTN stores one FP16 absmax/7 scale per contiguous input-channel group and one four-bit code per weight, using integer levels −7 through 7. Group sizes 32, 16 and 16 give exactly the same storage as QET for the three respective matrices. These configurations were set by the storage equation before measurement.

The CPU is an Intel Xeon Platinum 8468V. PyTorch used two intra-op threads and one inter-op thread. Times are medians of three encodes and nine decodes after one warmup per matrix and codec. Encoding includes clustering or scale computation, bit packing and constructing the final byte string. Decoding includes reading the in-memory byte string, unpacking and materializing a dense FP32 weight. Model loading, disk I/O, activation collection and matrix multiplication are outside both timers. This is a PyTorch prototype, and these measurements concern codec operations only.

## Reproduce

Use the BF16 model file at revision `c1899de289a04d12100db370d81485cdf75e47ca`. The script verifies its SHA-256 before reading weights. Python 3.12.3, torch 2.13.0+cu130, transformers 5.19.0, numpy 2.3.5 and safetensors 0.8.0 were used. Run from the directory containing this report. [Model revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

```bash
export MODEL=/path/to/Qwen3-0.6B
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
CUDA_VISIBLE_DEVICES='' python run_qet.py --model "$MODEL" \
  --artifacts /tmp/qet-payloads --out /tmp/qet-cpu.json
```

The CPU run completed with exit code 0. A second process reproduced the six payload hashes, activation hashes and MSE values. The full record contains the individual timing samples, software versions, model and script hashes, input hashes and payload hashes. [CPU results](cpu.json)

CUDA parity was unavailable on this host. On a CUDA host, run the CPU command above and point the following command at its payloads and JSON. It checks their hashes, runs both decoders on the exact same bytes, requires exact numerical equality of decoded weights, and checks FP32 layer outputs with TF32 disabled and `rtol=atol=1e-4`.

```bash
CUDA_VISIBLE_DEVICES=0 python run_qet.py --model "$MODEL" \
  --artifacts /tmp/qet-payloads --check-cuda /tmp/qet-cpu.json --out /tmp/qet-cuda.json
```

The system Python lacked Transformers during the environment probe. The existing local Transformers environment ran the complete CPU experiment. No CPU measurement failed.
