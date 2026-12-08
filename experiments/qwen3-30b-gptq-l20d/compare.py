"""Verify equal scoring inputs before comparing mean NLL."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("quantized", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.bf16.read_text())
    quantized = json.loads(args.quantized.read_text())
    for key in (
        "tokenizer", "heldout_sha256", "tokens_sha256", "settings",
        "effective_tokens",
    ):
        if baseline[key] != quantized[key]:
            parser.error(f"scoring mismatch: {key}")
    if baseline.get("scoring_batch_size") != quantized.get("scoring_batch_size"):
        parser.error("scoring mismatch: scoring_batch_size")
    if [doc["tokens"] for doc in baseline["documents"]] != [
        doc["tokens"] for doc in quantized["documents"]
    ]:
        parser.error("effective tokens differ by document")
    print(json.dumps({
        "effective_tokens_per_model": baseline["effective_tokens"],
        "bf16_mean_token_nll": baseline["mean_token_nll"],
        "gptq_mean_token_nll": quantized["mean_token_nll"],
        "delta_mean_token_nll": quantized["mean_token_nll"] - baseline["mean_token_nll"],
        "bf16_perplexity": baseline["perplexity"],
        "gptq_perplexity": quantized["perplexity"],
    }, indent=2))


if __name__ == "__main__":
    main()
