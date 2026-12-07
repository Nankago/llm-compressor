"""Prepare and score a fixed-token-budget RazorCal calibration comparison."""

import argparse
import hashlib
import json
import random
import runpy
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def prepare(args):
    import pyarrow.parquet as pq
    from llmcompressor.transformers.data.razorcal import RazorCalDataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    renderer = SimpleNamespace(processor=tokenizer, _template_fallback_logged=False)
    rows = pq.read_table(args.razorcal, columns=["domain", "messages", "tools"])
    groups = defaultdict(list)
    for index, row in enumerate(rows.to_pylist()):
        groups[row["domain"]].append((index, row))
    assert sorted(map(len, groups.values())) == [256] * 6 + [512]

    rng = random.Random(args.seed)
    for group in groups.values():
        rng.shuffle(group)
    cycle = [
        domain
        for domain, group in sorted(groups.items())
        for _ in range(len(group) // 256)
    ]
    budget = 128 * 256
    cached = {}
    args.output.mkdir(parents=True, exist_ok=True)

    def tokens_for(index, row):
        if index not in cached:
            text = RazorCalDataset.dataset_template(renderer, row)["text"]
            tokens = tokenizer(
                text, add_special_tokens=False, truncation=True, max_length=511
            )["input_ids"]
            cached[index] = tokens + [tokenizer.eos_token_id]
        return cached[index]

    for mode in ("samples", "tokens"):
        chooser = random.Random(args.seed + 1)
        positions = Counter()
        token_counts = Counter()
        used_rows = []
        tokens = []
        while len(tokens) < budget:
            order = cycle.copy()
            chooser.shuffle(order)
            for domain in order:
                remaining = budget - len(tokens)
                if mode == "tokens":
                    remaining = min(
                        remaining,
                        budget * cycle.count(domain) // len(cycle)
                        - token_counts[domain],
                    )
                if not remaining:
                    continue
                index, row = groups[domain][positions[domain]]
                positions[domain] += 1
                selected = tokens_for(index, row)[:remaining]
                token_counts[domain] += len(selected)
                tokens.extend(selected)
                used_rows.append([index, domain, len(selected)])
        array = np.asarray(tokens, dtype="<i8").reshape(128, 256)
        np.save(args.output / f"{mode}.npy", array, allow_pickle=False)
        record = dict(
            mode=mode,
            seed=args.seed,
            shape=list(array.shape),
            tokens=dict(token_counts),
            samples=dict(positions),
            sha256=hashlib.sha256(array.tobytes()).hexdigest(),
            selected_rows=used_rows,
        )
        (args.output / f"{mode}.json").write_text(json.dumps(record, indent=2) + "\n")
        print(mode, record["tokens"])
    if renderer._template_fallback_logged:
        raise ValueError("RazorCal chat template rendering fell back to raw text")


def build(args):
    import torch

    sys.path.insert(0, str(args.eval_tools))
    import inputs

    array = np.load(args.pack, allow_pickle=False)
    record = json.loads(args.pack.with_suffix(".json").read_text())
    assert hashlib.sha256(array.tobytes()).hexdigest() == record["sha256"]

    def prepacked(path, expected, tokenizer, count, length, seed):
        assert array.shape == (count, length) and record["seed"] == seed
        return torch.from_numpy(array), record

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sys.argv = [
        str(args.runner),
        "--model",
        str(args.model),
        "--train",
        str(args.pack),
        "--eval-tools",
        str(args.eval_tools),
        "--device",
        "cuda",
        "--arm",
        "A",
        "--seed",
        str(record["seed"]),
        "--output",
        str(args.output),
    ]
    with patch.object(inputs, "windows", prepacked):
        runpy.run_path(str(args.runner), run_name="__main__")


def score(args):
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer

    sys.path.insert(0, str(args.eval_tools))
    from inputs import TEST, WEIGHTS, digest, windows
    from score import load

    wikitext_ppl = runpy.run_path(str(args.runner))["wikitext_ppl"]
    assert digest(args.model / "model.safetensors") == WEIGHTS
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids, record = windows(args.test, TEST, tokenizer, 48, 128, 7651)
    lines = pq.read_table(args.test, columns=["text"])["text"].to_pylist()
    corpus = torch.tensor(
        tokenizer.encode("\n\n".join(lines), add_special_tokens=False)
    )
    corpus = corpus[:8193]
    result = {"held_out": record, "ppl_predictions": len(corpus) - 1, "arms": {}}
    models = {"BF16": load(args.model, "cuda", False)}
    for name, path in zip(
        ("WikiText", "RazorCal sample quota", "RazorCal token quota"), args.arms
    ):
        metadata = json.loads((path / "build.json").read_text())
        assert metadata["train"]["shape"] == [128, 256]
        assert (
            digest(path / "packed/model.safetensors") == metadata["checkpoint_sha256"]
        )
        models[name] = load(path / "packed", "cuda", True)
        result["arms"][name] = {"build": metadata}
    result["arms"]["BF16"] = {}
    sums = Counter()
    with torch.inference_mode():
        for row in ids:
            inp = row[None].cuda()
            teacher = (
                models["BF16"](inp, use_cache=False)
                .logits[0, :-1]
                .float()
                .log_softmax(-1)
            )
            prob = teacher.exp()
            for name, model in models.items():
                if name == "BF16":
                    continue
                student = (
                    model(inp, use_cache=False).logits[0, :-1].float().log_softmax(-1)
                )
                sums[name] += (
                    (prob * (teacher - student)).sum(dtype=torch.float64).item()
                )
        for name, model in models.items():
            result["arms"][name]["kl_nats"] = sums[name] / (
                len(ids) * (ids.shape[1] - 1)
            )
            result["arms"][name]["ppl"] = wikitext_ppl(model, corpus, "cuda")
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name, function, paths in (
        ("prepare", prepare, ("model", "razorcal", "output")),
        ("build", build, ("model", "pack", "runner", "eval_tools", "output")),
        ("score", score, ("model", "test", "runner", "eval_tools", "output")),
    ):
        command = commands.add_parser(name)
        command.set_defaults(function=function)
        for path in paths:
            command.add_argument(
                "--" + path.replace("_", "-"), type=Path, required=True
            )
        if name == "prepare":
            command.add_argument("--seed", type=int, default=42)
        if name == "score":
            command.add_argument("--arms", type=Path, required=True, nargs=3)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
