"""Compare existing RazorCal/WikiText GPTQ checkpoints on public test splits."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer


def pad(examples, pad_id, *, left=False):
    width = max(map(len, examples))
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(examples):
        start = width - len(row) if left else 0
        ids[i, start : start + len(row)] = torch.tensor(row)
        mask[i, start : start + len(row)] = 1
    return ids.cuda(), mask.cuda()


def mmlu_inputs(rows, tokenizer):
    choices = "ABCD"
    examples = []
    for row in rows:
        options = "\n".join(
            f"{letter}. {option}" for letter, option in zip(choices, row["choices"])
        )
        text = f"Question: {row['question']}\n{options}\nAnswer:"
        examples.append(tokenizer.encode(text, add_special_tokens=False))
    choice_ids = [
        tokenizer.encode(" " + letter, add_special_tokens=False) for letter in choices
    ]
    assert all(len(ids) == 1 for ids in choice_ids)
    return examples, [ids[0] for ids in choice_ids]


def score_mmlu(model, examples, choice_ids, labels, pad_id):
    all_predictions, all_scores = [], []
    for start in range(0, len(examples), 16):
        ids, mask = pad(examples[start : start + 16], pad_id, left=True)
        positions = (mask.cumsum(dim=-1) - 1).clamp_min(0)
        logits = model(
            input_ids=ids, attention_mask=mask, position_ids=positions,
            logits_to_keep=1, use_cache=False
        ).logits[:, 0, choice_ids].float()
        lp = logits.log_softmax(-1)
        all_predictions.extend(lp.argmax(-1).tolist())
        all_scores.extend(lp.tolist())
    correct = sum(p == label for p, label in zip(all_predictions, labels))
    return {
        "questions": len(labels),
        "correct": correct,
        "choice_nll": -sum(row[y] for row, y in zip(all_scores, labels)) / len(labels),
        "predictions": all_predictions,
        "choice_logprobs": all_scores,
    }


def code_inputs(rows, tokenizer):
    examples = []
    for row in rows:
        text = row.get("prompt", row.get("text"))
        prefix = tokenizer.encode(
            f"Write Python code for the task.\n\nTask: {text}\n\nPython code:\n",
            add_special_tokens=False,
        )
        completion = tokenizer.encode(row["code"], add_special_tokens=False)
        assert len(prefix) > 0 and len(completion) > 0
        examples.append((prefix + completion, len(prefix)))
    return examples


def score_code(model, examples, pad_id):
    counts, losses = [], []
    for start in range(0, len(examples), 4):
        batch = examples[start : start + 4]
        ids, mask = pad([row[0] for row in batch], pad_id)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        for i, (row, prefix) in enumerate(batch):
            scores = logits[i, prefix - 1 : len(row) - 1].float()
            targets = ids[i, prefix : len(row)]
            nll = torch.nn.functional.cross_entropy(scores, targets, reduction="sum")
            counts.append(len(row) - prefix)
            losses.append(nll.item())
    nll = sum(losses) / sum(counts)
    return {
        "questions": len(examples),
        "reference_tokens": sum(counts),
        "reference_nll": nll,
        "reference_ppl": math.exp(nll),
        "case_nll_sum": losses,
        "case_tokens": counts,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("root", "eval-tools", "datasets", "out"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--seed", choices=(42, 43), type=int, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.eval_tools))
    from inputs import WEIGHTS, digest
    from score import load

    root, seed = args.root, args.seed
    teacher = root / "model"
    data_info = json.loads((args.datasets / "datasets.json").read_text())
    suites = {}
    for name, expected in data_info.items():
        path = args.datasets / f"{name}.parquet"
        assert digest(path) == expected["sha256"]
        suites[name] = pq.read_table(path).to_pylist()
    tokenizer = AutoTokenizer.from_pretrained(teacher, local_files_only=True)
    multichoice = {
        name: (*mmlu_inputs(suites[name], tokenizer), [r["answer"] for r in suites[name]])
        for name in ("math", "cs")
    }
    code = code_inputs(suites["code"], tokenizer)
    razor = root / "runs" / f"razorcal-{seed}"
    checkpoints = {
        "BF16": teacher,
        "WikiText": root / "runs" / f"seed-{seed}" / "A" / "packed",
        "RazorCal samples": razor / "samples" / "packed",
        "RazorCal tokens": razor / "tokens" / "packed",
    }
    result = {
        "seed": seed,
        "datasets": data_info,
        "mmlu_labels": {name: data[2] for name, data in multichoice.items()},
        "mbpp_task_ids": [row["task_id"] for row in suites["code"]],
        "arms": {},
    }
    for name, path in checkpoints.items():
        packed = name != "BF16"
        expected = (
            json.loads((path.parent / "build.json").read_text())["checkpoint_sha256"]
            if packed
            else WEIGHTS
        )
        assert digest(path / "model.safetensors") == expected
        start = time.monotonic()
        model = load(path, "cuda", packed)
        arm = {"checkpoint_sha256": expected}
        for suite, (ids, choices, labels) in multichoice.items():
            arm[suite] = score_mmlu(model, ids, choices, labels, tokenizer.pad_token_id)
        arm["code"] = score_code(model, code, tokenizer.pad_token_id)
        arm["seconds"] = time.monotonic() - start
        result["arms"][name] = arm
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(
            name, arm["math"]["correct"], arm["cs"]["correct"],
            round(arm["code"]["reference_nll"], 5), round(arm["seconds"], 2),
            flush=True,
        )
        del model


if __name__ == "__main__":
    main()
