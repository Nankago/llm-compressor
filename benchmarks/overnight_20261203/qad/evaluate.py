"""Score one fully built pair against its BF16 teacher and evaluate ARC-Easy."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import torch
import pyarrow.parquet as pq
from safetensors import safe_open
from transformers import AutoTokenizer


@torch.inference_mode()
def wikitext_ppl(model, tokens, device, context=1024, stride=512):
    """Score each next token once, retaining up to context-1 prefix tokens."""
    total_nll = 0.0
    seen = 1
    while seen < len(tokens):
        end = min(seen + stride, len(tokens))
        start = max(0, end - context)
        x = tokens[start:end][None, :].to(device)
        left = seen - start - 1
        keep = torch.arange(left, x.shape[1] - 1, device=device)
        logits = model(x, use_cache=False, logits_to_keep=keep).logits[0].float()
        nll = torch.nn.functional.cross_entropy(
            logits, x[0, left + 1 :], reduction="none"
        )
        total_nll += nll.double().sum().item()
        seen = end
    return math.exp(total_nll / (seen - 1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "test", "arc", "eval_tools", "pair", "output"):
        p.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--arc-count", type=int, default=2376)
    p.add_argument(
        "--ppl-token-cap",
        type=int,
        help="Smoke-only prefix length; default uses the whole test split",
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.eval_tools.resolve()))
    from inputs import TEST, WEIGHTS, digest, windows
    from score import load

    if digest(args.model / "model.safetensors") != WEIGHTS:
        raise ValueError("Unexpected BF16 teacher")
    paths = {"BF16": args.model}
    builds = {
        arm: json.loads((args.pair / arm / "build.json").read_text())
        for arm in ["A", "B"]
    }
    for arm, build in builds.items():
        paths[arm] = args.pair / arm / "packed"
        if build["arm"] != arm or build["checkpoint_sha256"] != digest(
            paths[arm] / "model.safetensors"
        ):
            raise ValueError(f"Wrong packed model for {arm}")
    if any(
        builds["A"][k] != builds["B"][k]
        for k in ("train", "source_sha", "teacher_sha256", "init_grid_sha256")
    ):
        raise ValueError("The arms do not form a matched pair")
    tools_sha = subprocess.check_output(
        ["git", "-C", args.eval_tools, "rev-parse", "HEAD"], text=True
    ).strip()
    if tools_sha != "44bbaa212febe9549df5a53a042204401410e609":
        raise ValueError("Unexpected evaluation helper revision")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids, meta = windows(args.test, TEST, tok, args.samples, args.length, 7651)
    lines = pq.read_table(args.test, columns=["text"])["text"].to_pylist()
    corpus = torch.tensor(
        tok.encode("\n\n".join(lines), add_special_tokens=False), dtype=torch.long
    )
    if args.ppl_token_cap is not None:
        if args.ppl_token_cap < 2:
            p.error("--ppl-token-cap must be at least 2")
        corpus = corpus[: args.ppl_token_cap]
    result = dict(
        seed=builds["A"]["seed"],
        eval_tools_sha=tools_sha,
        device=args.device,
        windows=meta,
        next_token_positions=len(ids) * (args.length - 1),
        corpus_predictions=len(corpus) - 1,
        ppl_token_cap=args.ppl_token_cap,
        metrics={},
    )
    changed = []
    differing_words = 0
    with (
        safe_open(paths["A"] / "model.safetensors", framework="pt") as a,
        safe_open(paths["B"] / "model.safetensors", framework="pt") as b,
    ):
        if a.keys() != b.keys():
            raise ValueError("Packed exports differ in tensor names")
        for key in a.keys():
            x, y = a.get_tensor(key), b.get_tensor(key)
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"Schema mismatch: {key}")
            if not torch.equal(x.view(torch.uint8), y.view(torch.uint8)):
                changed.append(key)
                if key.endswith(".weight_packed"):
                    differing_words += int(torch.count_nonzero(x != y))
        result["export_comparison"] = dict(
            tensor_keys=len(a.keys()),
            changed_keys=changed,
            different_packed_int32_words=differing_words,
        )
    del x, y
    # Score both students on the same token positions using one BF16 reference.
    models = {
        arm: load(path, args.device, arm != "BF16") for arm, path in paths.items()
    }
    rows = {arm: [] for arm in models}
    with torch.inference_mode():
        for row in ids:
            x = row[None, :].to(args.device)
            for arm, model in models.items():
                logp = model(x, use_cache=False).logits[0, :-1].float().log_softmax(-1)
                if arm == "BF16":
                    teacher, prob = logp, logp.exp()
                kl = (
                    (prob * (teacher - logp)).sum(-1, dtype=torch.float64).mean().item()
                )
                nll = -logp.gather(-1, x[0, 1:, None]).double().mean().item()
                rows[arm].append([kl, nll])
    del model, teacher, prob, logp
    corpus_ppls = {
        arm: wikitext_ppl(model, corpus, args.device) for arm, model in models.items()
    }
    del models
    if args.device == "cuda":
        torch.cuda.empty_cache()
    for arm, path in paths.items():
        values = rows[arm]
        result["metrics"][arm] = dict(
            kl_nats=sum(item[0] for item in values) / len(values),
            wikitext_corpus_ppl=corpus_ppls[arm],
            wikitext_panel_ppl=math.exp(sum(item[1] for item in values) / len(values)),
            window_kl_nll=values,
        )
        arc_results = args.output / f"arc-{arm}.json"
        subprocess.run(
            [
                sys.executable,
                str(args.eval_tools / "arc.py"),
                "--model",
                str(path),
                "--tokenizer",
                str(args.model),
                "--test",
                str(args.arc),
                "--out",
                str(arc_results),
                "--device",
                args.device,
                "--count",
                str(args.arc_count),
            ],
            check=True,
        )
        arc = json.loads(arc_results.read_text())
        if arc["evaluated"] != args.arc_count:
            raise ValueError("Incomplete ARC evaluation")
        result["metrics"][arm].update(
            arc_correct=arc["correct"], arc_evaluated=arc["evaluated"]
        )
    (args.output / "quality.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
