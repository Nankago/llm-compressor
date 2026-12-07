"""Run a paired RazorCal calibration on Qwen3-4B using the pinned GPTQ runner."""

import argparse
import hashlib
import json
import random
import runpy
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch


def digest(path, *, git_blob=False):
    h = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(args):
    pin = json.loads(args.pin.read_text())
    for name, record in pin["files"].items():
        path = args.model / name
        assert path.stat().st_size == record["size"], name
        if "lfs" in record:
            assert digest(path) == record["lfs"]["sha256"], name
        else:
            assert digest(path, git_blob=True) == record["blobId"], name
    args.model.joinpath("verified-manifest.sha256").write_text(digest(args.pin) + "\n")


def build(args):
    import numpy as np
    import torch

    marker = args.model / "verified-manifest.sha256"
    pin_digest = digest(args.pin)
    assert marker.read_text().strip() == pin_digest
    pin = json.loads(args.pin.read_text())
    layer_count = json.loads((args.model / "config.json").read_text())["num_hidden_layers"]
    sys.path.insert(0, str(args.eval_tools))
    import inputs

    array = np.load(args.pack, allow_pickle=False)
    record = json.loads(args.pack.with_suffix(".json").read_text())
    assert hashlib.sha256(array.tobytes()).hexdigest() == record["sha256"]

    def windows(_path, _expected, _tokenizer, count, length, seed):
        assert array.shape == (count, length) and record["seed"] == seed
        return torch.from_numpy(array), record

    source = args.runner.read_text()
    substitutions = {
        'if digest(args.model / "model.safetensors") != WEIGHTS:': 'if not (args.model / "verified-manifest.sha256").is_file():',
        'len(grid) != 196': f'len(grid) != {layer_count * 7}',
        'snapshot="c1899de289a04d12100db370d81485cdf75e47ca"': f'snapshot="{pin["revision"]}"',
        'max_shard_size="4GB"': 'max_shard_size="8GB"',
    }
    for before, after in substitutions.items():
        assert source.count(before) == 1, before
        source = source.replace(before, after)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    forwarded = [
        "--model", str(args.model), "--train", str(args.pack),
        "--eval-tools", str(args.eval_tools), "--device", "cuda",
        "--arm", "A", "--seed", str(record["seed"]), "--output", str(args.output),
    ]
    with tempfile.TemporaryDirectory() as scratch:
        script = Path(scratch) / "build.py"
        script.write_text(source)
        with (
            patch.object(inputs, "windows", windows),
            patch.object(inputs, "WEIGHTS", pin_digest),
            patch.object(sys, "argv", [str(script), *forwarded]),
        ):
            runpy.run_path(str(script), run_name="__main__")


def load4(args, path, packed):
    if not packed:
        from score import load

        assert (args.model / "verified-manifest.sha256").read_text().strip() == digest(args.pin)
        return load(path, "cuda", False)

    import inspect
    import textwrap
    import score

    record = json.loads((path.parent / "build.json").read_text())
    assert digest(path / "model.safetensors") == record["checkpoint_sha256"]
    config = json.loads((path / "config.json").read_text())
    before = "assert len(names) == 196"
    source = textwrap.dedent(inspect.getsource(score.load))
    assert source.count(before) == 1
    source = source.replace(before, f"assert len(names) == {config['num_hidden_layers'] * 7}")
    namespace = {}
    exec(compile(source, "<Qwen3-4B packed loader>", "exec"), vars(score), namespace)
    return namespace["load"](path, "cuda", True)


def generate_code(model, tokenizer, rows, batch_size, max_new_tokens):
    import torch
    from razorcal_domains import pad

    output = {}
    prompts = []
    for row in rows:
        task = row.get("prompt", row.get("text"))
        exemplar = row["test_list"][0]
        messages = [{"role": "user", "content": (
            f"{task}\n\nExample test: {exemplar}\n\n"
            "Return a single Python code block with the implementation."
        )}]
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False,
        )
        prompts.append(ids)
    for start in range(0, len(rows), batch_size):
        ids, mask = pad(prompts[start:start + batch_size], tokenizer.pad_token_id, left=True)
        result = model.generate(
            input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
            do_sample=False, pad_token_id=tokenizer.pad_token_id, use_cache=True,
        )
        texts = tokenizer.batch_decode(result[:, ids.shape[1]:], skip_special_tokens=True)
        for row, text in zip(rows[start:start + batch_size], texts):
            output[str(row["task_id"])] = text
        print(f"Generated {len(output)}/{len(rows)}", flush=True)
    return output


def evaluate(args):
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer

    sys.path.insert(0, str(args.eval_tools))
    sys.path.insert(0, str(args.datasets))
    from razorcal_domains import mmlu_inputs, score_mmlu, code_inputs, score_code

    datasets = json.loads((args.datasets / "datasets.json").read_text())
    rows = {}
    for name, expected in datasets.items():
        path = args.datasets / f"{name}.parquet"
        assert digest(path) == expected["sha256"]
        rows[name] = pq.read_table(path).to_pylist()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    path = args.checkpoint
    packed = path != args.model
    model = load4(args, path, packed)
    subset = sorted(random.Random(20261207).sample(rows["code"], args.code_count), key=lambda r: r["task_id"])
    output = {
        "label": args.label,
        "model_manifest_sha256": digest(args.pin),
        "checkpoint_sha256": digest(path / "model.safetensors") if packed else None,
        "datasets": datasets,
        "code_count": args.code_count,
        "generation_max_new_tokens": args.max_new_tokens,
        "code_task_ids": [row["task_id"] for row in subset],
    }
    start = time.perf_counter()
    with torch.inference_mode():
        for name in ("math", "cs"):
            inputs, choice_ids = mmlu_inputs(rows[name], tok)
            labels = [row["answer"] for row in rows[name]]
            output[name] = score_mmlu(model, inputs, choice_ids, labels, tok.pad_token_id)
            output[name]["labels"] = labels
        output["code"] = score_code(model, code_inputs(rows["code"], tok), tok.pad_token_id)
        args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
        print("Choice and reference results", output["math"]["correct"], output["cs"]["correct"], output["code"]["reference_nll"], flush=True)
        output["generated"] = generate_code(model, tok, subset, args.batch_size, args.max_new_tokens)
    output["evaluation_seconds"] = time.perf_counter() - start
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for function, paths in (
        (verify, ("model", "pin")),
        (build, ("model", "pin", "eval_tools", "runner", "pack", "output")),
        (evaluate, ("model", "pin", "checkpoint", "eval_tools", "datasets", "output")),
    ):
        cmd = commands.add_parser(function.__name__)
        cmd.set_defaults(handler=function)
        for path in paths:
            cmd.add_argument("--" + path.replace("_", "-"), type=Path, required=True)
        if function is evaluate:
            cmd.add_argument("--label", required=True)
            cmd.add_argument("--code-count", type=int, default=64)
            cmd.add_argument("--max-new-tokens", type=int, default=256)
            cmd.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
