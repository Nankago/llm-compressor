"""Run a vLLM generation smoke and token-weighted held-out NLL."""
import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

ROOT = Path(__file__).resolve().parent
SETTINGS = {
    "dtype": "bfloat16",
    "tensor_parallel_size": 1,
    "enforce_eager": True,
    "max_model_len": 512,
    "max_num_seqs": 1,
    "kv_cache_memory_bytes": 268435456,
    "disable_custom_all_reduce": True,
    "enable_prefix_caching": False,
    "generation_config": "vllm",
    "logprobs_mode": "raw_logprobs",
    "seed": 0,
}
PROMPT = "The capital of France is"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=ROOT / "bf16")
    parser.add_argument("--moe-backend", choices=("auto", "triton"), default="triton")
    args = parser.parse_args()
    settings = {**SETTINGS, "moe_backend": args.moe_backend}
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    corpus = ROOT / "heldout.txt"
    ids = [
        tokenizer.encode(line, add_special_tokens=False)
        for line in corpus.read_text(encoding="utf-8").splitlines()
    ]
    if any(not 2 <= len(row) < SETTINGS["max_model_len"] for row in ids):
        raise ValueError("each document needs 2–511 tokens")
    llm = LLM(model=str(args.model.resolve()), tokenizer=str(args.base.resolve()), **settings)
    smoke_params = SamplingParams(temperature=0, max_tokens=12)
    smoke = llm.generate(
        [{"prompt_token_ids": tokenizer.encode(PROMPT, add_special_tokens=False)}],
        smoke_params, use_tqdm=False,
    )[0].outputs[0]
    if not smoke.token_ids or not smoke.text.strip():
        raise RuntimeError("generation smoke produced no visible text")
    print(json.dumps({
        "generation_smoke": {"prompt": PROMPT, "text": smoke.text, "token_ids": list(smoke.token_ids)},
    }, ensure_ascii=False), flush=True)
    score_params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1)
    documents = []
    for row in ids:
        # Submit one document per request to hold the scoring batch shape fixed.
        output, = llm.generate(
            [{"prompt_token_ids": row}], score_params, use_tqdm=False,
        )
        logprobs = output.prompt_logprobs
        if output.prompt_token_ids != row or len(logprobs) != len(row) or logprobs[0] is not None:
            raise RuntimeError("unexpected prompt logprob alignment")
        losses = [-values[token].logprob for token, values in zip(row[1:], logprobs[1:])]
        if not all(math.isfinite(loss) for loss in losses):
            raise RuntimeError("non-finite prompt logprob")
        documents.append({"tokens": len(losses), "total_nll": math.fsum(losses)})
    token_count = sum(row["tokens"] for row in documents)
    total_nll = math.fsum(row["total_nll"] for row in documents)
    result = {
        "model": str(args.model.resolve()),
        "tokenizer": str(args.base.resolve()),
        "heldout_sha256": sha256(corpus.read_bytes()).hexdigest(),
        "tokens_sha256": sha256(json.dumps(ids).encode()).hexdigest(),
        "settings": settings,
        "scoring_batch_size": 1,
        "generation": {"prompt": PROMPT, "text": smoke.text, "token_ids": list(smoke.token_ids)},
        "documents": documents,
        "effective_tokens": token_count,
        "total_nll": total_nll,
        "mean_token_nll": total_nll / token_count,
        "perplexity": math.exp(total_nll / token_count),
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
