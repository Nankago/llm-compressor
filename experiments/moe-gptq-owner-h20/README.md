# Expert-owned GPTQ statistics with resident Qwen3 weights

This experiment compares two-rank resident DDP with expert-owned GPTQ statistics on Qwen3-30B-A3B W4A16. Both arms calibrate all experts and use the same global 8×512 WikiText token array. Weights and forward execution are replicated in both arms. The experiment changes no library files.

The owner arm routes projection inputs to the expert owner over NCCL, deduplicates repeated input views before sending, and reconstructs per-source-rank Hessian partials before combining them. The owner solves GPTQ and broadcasts the quantized weights and quantization parameters. Shared dense projections keep the stock DDP reduction. The correctness harness compares a two-block checkpoint prefix and checks uneven traffic and zero-hit RTN with a CUDA fixture.

## Reproduce

Use LLMC `258560ba1a598d9e2bb6f6dcaedd46adea8b6d4c` and Qwen3-30B-A3B ModelScope revision `8143878278a202cc0ff9ef1bbe00b2abb1adf86d`. The measured environment used PyTorch 2.10.0+cu128, Transformers 5.24.0, compressed-tensors 0.20.2a20261130, and datasets 5.2.0. The NumPy input contains 8×512 int64 token IDs. Its raw array SHA-256 is `eda5c8eef4c2232a2f2f4fdd83386200608928310880e385fb687a2585b02d77`. Point `WORK` to a filesystem or tmpfs with room for the exports. Each full export is about 16.7 GB.

```bash
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
experiment=experiments/moe-gptq-owner-h20
common=(--model "$MODEL" --tokens "$TOKENS" --samples 8 --sequence-length 512)

for mode in audit-ddp ownership; do
  output="$WORK/$mode-2.run"
  mkdir -p "$output"
  printf '%s\n' "$output" > "$output/output-path.txt"
  LLMC_OWNER_AUDIT="$output" python -m torch.distributed.run --standalone --nproc-per-node=2 \
    "$experiment/run_case.py" "$mode" --layers 2 "${common[@]}" --output "$output"
done
python "$experiment/compare-owner-audit.py" "$WORK"
python -m torch.distributed.run --standalone --nproc-per-node=2 "$experiment/check-owner-zero.py"

for label in A1 B1 B2 A2; do
  mode=ownership
  if [[ $label == A* ]]; then mode=ddp; fi
  python -m torch.distributed.run --standalone --nproc-per-node=2 \
    "$experiment/run_case.py" "$mode" "${common[@]}" --output "$WORK/$label"
done
```

The two-layer raw data is in [ownership-two-layer-audit.json](ownership-two-layer-audit.json). In each timing run, take the larger rank's OneShot duration. Export hashing is outside the timed interval.

## Result on one host with two H20s and NV18

| Order | Resident DDP OneShot | Expert-owned OneShot | Owner time change |
| --- | ---: | ---: | ---: |
| AB | 59.66 s | 63.06 s | +5.7% |
| BA | 59.32 s | 65.07 s | +9.7% |

Each export contains 56,115 tensors. All four files have the same SHA-256. Per-rank peak allocated memory was 64.49 GiB for resident DDP and 64.94 GiB for expert ownership. See [comparison-ownership.json](comparison-ownership.json) for the per-run timings, rank sample coverage, and checkpoint digest.

The two-layer integration passed exact token and sample counts, exact Hessian digests for 776 projections, and byte-identical exports with 2,341 tensors. The CUDA fixture exercised 5 remote-only tokens, 18 tokens split across both ranks, and a zero-hit expert on each of two blocks. The zero-hit packed weight and scale matched direct RTN.

This owner path changes where each source Gram is computed and keeps the same source-level Gram count. It adds input buffering, packing, and exchange. Both timing arms retain the full model on each GPU. The measurements cover this all-expert configuration and NV18 topology.
