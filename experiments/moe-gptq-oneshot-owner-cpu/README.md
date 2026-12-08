# Expert-owned GPTQ statistics through OneShot

This CPU/Gloo experiment runs a deterministic, three-expert model through
`llmcompressor.oneshot` with W4A16 and the single-subgraph BasicPipeline. The
single-process reference uses LLMC's stock Hessian hook and GPTQ solve for
observed projections. In the two-process arm, the test modifier gathers routed
activations only to each expert's owner, runs the same hook and solve there,
and broadcasts the quantized weights and qparams. Shared statistics are
reduced to rank 0. Both arms explicitly use RTN for the zero-hit expert.

The experts remain replicated for the model forward. The test uses an object
collective to keep the CPU integration small. GPU/NCCL dispatch, multi-subgraph
propagation, and production model performance remain to be measured. This
experiment changes no LLMC library files.

## Reproduce

Use Python 3.12 and LLMC source at `0e2edf5748d53c87477e31e0180eb344db063ab9`.
The measured dependency versions are in `comparison.json`. Run the following
from the repository root in the LLMC environment:

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
experiment=experiments/moe-gptq-oneshot-owner-cpu/oneshot_expert_ownership.py
results="$(mktemp -d)"
python "$experiment" reference "$results"
python "$experiment" owned "$results"
python "$experiment" verify "$results"
```

If Gloo cannot resolve the hostname, set `GLOO_SOCKET_IFNAME` to the loopback
interface (`lo0` on macOS or `lo` on Linux). The test creates two CPU processes
using a file rendezvous. It uses a fixed synthetic dataset and local model
configuration, so calibration requires no checkpoint or dataset download.

## Measured result

- The ranks consumed samples 0–3 and 4–7, respectively. The fixture passes
  explicit dataset shards and checks the rows observed in each forward. In the
  tested snapshot, passing the same dataset to both ranks initially repeated
  rows 0–3, consistent with [#3413](https://github.com/vllm-project/llm-compressor/issues/3413).
- Expert token counts were 73, 311, and 0. All 73 activations for expert 0
  reached its owner from the other rank. Expert Hessians matched the
  single-process reference exactly. The shared Hessian's largest absolute
  difference was 2.98e-8.
- All 13 exported tensors and both post-OneShot rank states matched the
  single-process reference byte for byte. The zero-hit expert's packed
  weights and scales matched direct RTN on the original weights.
