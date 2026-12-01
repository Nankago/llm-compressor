"""Cross-check the token weights against a pinned checkout of QDA on CPU."""

import argparse
import json
import sys
from pathlib import Path

import torch
from inputs import TRAIN, windows
from transformers import AutoModelForCausalLM, AutoTokenizer
from weights import fisher, tensor_hash


def main():
    parser = argparse.ArgumentParser()
    for name in ["qda_src", "model", "train", "out"]:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.qda_src.resolve()))
    from qda_quant.engine.token_weights import fisher_trace

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="eager",
    ).eval()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids, _ = windows(args.train, TRAIN, tok, 5, 64, 44)
    with torch.inference_mode():
        ours = fisher(model, ids.split(2))
        theirs = torch.cat(fisher_trace(model, ids.split(2), torch.device("cpu")))
    torch.testing.assert_close(ours, theirs, atol=0, rtol=0)
    args.out.write_text(
        json.dumps(
            dict(
                device="cpu",
                shape=list(ours.shape),
                weights_sha256=tensor_hash(ours),
                token_sha256=tensor_hash(ids),
                max_abs_difference=(ours - theirs).abs().max().item(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
