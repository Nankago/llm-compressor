# Qwen3-30B-A3B single-GPU GPTQ W4A16 profile

The experiment uses one GPU and the read-only system PyTorch / vLLM
environment. LLMC uses a separate venv in this directory. This directory owns
the compiler caches, working data, logs, model files and export.

## Reproduction

```bash
cd /mnt/workspace/mingxiangli/temp/qwen3-30b-gptq-profile
source env.sh
git -C source rev-parse HEAD
python download.py --modelscope-mirror
# Use --download-corpus if the pinned parquet is absent.
python prepare_inputs.py
bash run.sh another-run
```

If the pinned checkout is absent, fetch its exact commit into `source/`.

```bash
git init source
git -C source fetch --depth 1 https://github.com/vllm-project/llm-compressor.git "$(cat llmc-commit.txt)"
git -C source checkout --detach FETCH_HEAD
```

The manifest binds downloaded files to Hugging Face revision
`ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` even when the transport is ModelScope.
The LLMC upstream main SHA is `0e2edf5748d53c87477e31e0180eb344db063ab9`.
For a fresh quantization environment, use the existing system PyTorch and
install the pinned local overrides inside a system-site-packages venv.

```bash
python -m venv --system-site-packages .quant-env
.quant-env/bin/python -m pip install -r quant-overrides.txt
.quant-env/bin/python -m pip install --no-deps -e source
```

The vLLM arm uses system Python. Full versions are emitted into the logs by
`run.sh`.

Calibration uses Salesforce WikiText-2 raw train at revision
`b08601e04326c79dfdd32d625aee71d232d685c3`. Use its
`wikitext-2-raw-v1/train-00000-of-00001.parquet` shard. We join nonempty
rows with EOS separators, take the first 32,768 token IDs, and split into
128 contiguous blocks of 256 tokens without padding or shuffle. The runner
passes pretokenized IDs and an all-ones attention mask. The short 30B smoke
uses the first four blocks. Both use top-k routing and preserve the
GPTQ recipe, seed and token ordering.

## Timing method

- Load, OneShot, and compression/export wall time bracket CUDA synchronization
  and separate peak allocated and peak reserved counters.
- Inclusive calibration-forward, propagation, routing grouping, solver
  preparation, GPTQ solve, factorization and writeback have host inclusive
  times and per-call CUDA stream intervals. The forward interval includes
  Gram and routing. Factorization is part of solve. The intervals should
  not be added together.
- The smoke samples every Gram update. The ordinary baseline samples one in
  257 calls separately by input width and counts every call. Report sampled
  stream time directly and label any rescaling by sample fraction an estimate.
  CUDA event intervals include idle gaps on their stream. Sampled memory at
  interval ends and synchronized stage peaks are different measurements.
- The short vLLM smoke and held-out NLL use the 4B runner settings, including
  one document at a time. Each arm runs in a separate process using the
  same BF16 source tokenizer. Set the MoE backend to Triton for all three arms
  to bypass the cold FlashInfer TRTLLM MoE compilation observed for BF16.
  Score input logprobs after each document's
  first token. Preserve the generation and the actual token count.

The synthetic one-layer MoE fixture exercises the instrumentation and
checkpoint checker. Its output is under `fixtures/` and is separate from the
full 30B run.

The [synthetic writeback benchmark](microbenchmark.md) isolates exact layer
shapes, checks A/A dispersion and validates CPU and onloaded values.

If the raw export fails the zero-hit expert audit, the launcher preserves it,
adds explicit RTN only for the zero-hit projections in a separate copy, and
scores both. [Results](results.md) record the distinction.

## Upstream overlap

| Existing PR | Scope inspected |
|---|---|
| [#3591](https://github.com/vllm-project/llm-compressor/pull/3591) | Shared gate/up Gram inside the expert forward |
| [#3609](https://github.com/vllm-project/llm-compressor/pull/3609) | Batched solver result reads in GPTQ |
| [#3610](https://github.com/vllm-project/llm-compressor/pull/3610) | Router-only sequential propagation |
| [#3617](https://github.com/vllm-project/llm-compressor/pull/3617) | Distributed batched sample-count reduction |
| [#3618](https://github.com/vllm-project/llm-compressor/pull/3618) | Expert projection pairing, solver rank assignment and factorization reuse |
