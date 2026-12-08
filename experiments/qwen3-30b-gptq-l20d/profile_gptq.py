"""Single-card GPTQ timing, routed expert coverage and checkpoint export."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.utils import load_context
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from measure import Measurements

ROOT = Path(__file__).resolve().parent


def coverage(rows, layers, experts):
    counts = [dict.fromkeys(range(experts), 0) for _ in range(layers)]
    for name, count in rows.items():
        match = re.search(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.gate_proj$", name)
        if match:
            layer, expert = map(int, match.groups())
            counts[layer][expert] = count
    return [
        {
            "layer": layer,
            "covered": sum(value > 0 for value in experts_seen.values()),
            "routed_rows": sum(experts_seen.values()),
            "expert_rows": experts_seen,
        }
        for layer, experts_seen in enumerate(counts)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--base", type=Path, default=ROOT / "bf16")
    parser.add_argument("--ids", type=Path, default=ROOT / "inputs/calibration_ids.json")
    parser.add_argument("--blocks", type=int, default=128)
    parser.add_argument("--route", choices=("top-k", "all-experts"), default="top-k")
    parser.add_argument("--gram-stride", type=int, default=257)
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.blocks <= 128 or args.gram_stride < 1 or torch.cuda.device_count() != 1:
        parser.error("select one GPU, 1–128 blocks, and a positive Gram sampling stride")
    args.run.mkdir(parents=True)
    set_seed(0)
    ids_file = args.ids
    recipe = ROOT / "recipe.yaml"
    ids = json.loads(ids_file.read_text())[:args.blocks]
    assert all(len(row) == 256 for row in ids)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    dataset = Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(row) for row in ids]})
    timings = Measurements(args.gram_stride)
    with timings.stage("load"):
        with load_context(AutoModelForCausalLM):
            model = AutoModelForCausalLM.from_pretrained(
                args.base, dtype=torch.bfloat16, device_map="auto_offload", local_files_only=True,
            )
    with timings.install(), timings.stage("oneshot_including_calibration_and_solver"):
        oneshot(
            model=model, tokenizer=tokenizer, dataset=dataset, recipe=str(recipe),
            pipeline="sequential", moe_calibrate_all_experts=args.route == "all-experts",
            num_calibration_samples=len(ids), max_seq_length=256,
            shuffle_calibration_samples=False, log_dir=str(args.run),
        )
    report = timings.report()
    report["coverage"] = coverage(
        report["expert_projection_rows"], model.config.num_hidden_layers, model.config.num_experts,
    )
    expected_expert_rows = sum(map(len, ids)) * (
        model.config.num_experts_per_tok if args.route == "top-k" else model.config.num_experts
    )
    report["expected_expert_rows_per_layer"] = expected_expert_rows
    report["layers_matching_expected_routed_rows"] = sum(
        row["routed_rows"] == expected_expert_rows for row in report["coverage"]
    )
    report.update(
        calibration_tokens=sum(map(len, ids)), blocks=len(ids), route=args.route, seed=0,
        token_ids_sha256=hashlib.sha256(ids_file.read_bytes()).hexdigest(),
        recipe_sha256=hashlib.sha256(recipe.read_bytes()).hexdigest(),
        base_path=str(args.base.resolve()),
        model_revision=(
            (ROOT / "model-revision.txt").read_text().strip()
            if args.base.resolve() == (ROOT / "bf16").resolve() else None
        ),
        llmc_commit=(ROOT / "llmc-commit.txt").read_text().strip(),
        gpu=str(torch.cuda.get_device_properties(0)),
    )
    report_file = args.run / "profile.json"
    report_file.write_text(json.dumps(report, indent=2) + "\n")
    if not args.no_export:
        out = args.run / "gptq"
        with timings.stage("compress_and_export"):
            model.save_pretrained(out, save_compressed=True)
            tokenizer.save_pretrained(out)
        report_file.write_text(json.dumps(report, indent=2) + "\n")
    print("Effective calibration tokens:", report["calibration_tokens"], flush=True)
    print("Expert coverage by layer:", [r["covered"] for r in report["coverage"]], flush=True)
    print("RTN fallbacks:", len(report["rtn_fallback_modules"]), flush=True)


if __name__ == "__main__":
    main()
