"""Check paired Qwen3-4B evidence and summarize held-out results."""

import argparse
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def scores(record, mbpp):
    return {
        "math_correct": record["math"]["correct"],
        "cs_correct": record["cs"]["correct"],
        "reference_code_nll": record["code"]["reference_nll"],
        "mbpp_passes": mbpp["passes"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--old-manifests", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    args = parser.parse_args()
    root = args.evidence
    bf16 = read(root / "results/seed-42/bf16.json")
    baseline = read(root / "results/seed-42/mbpp-pass.json")["BF16"]
    summary = {"BF16": scores(bf16, baseline), "seeds": {}}
    for seed in args.seeds:
        seed_path = root / "results" / f"seed-{seed}"
        passes = read(seed_path / "mbpp-pass.json")
        arms = {}
        for variant in ("samples", "tokens"):
            record = read(seed_path / f"{variant}.json")
            build = read(seed_path / variant / "build.json")
            pack = read(root / f"packs-{seed}" / f"{variant}.json")
            prior = read(args.old_manifests / f"qad-razorcal-seed{seed}" / f"{variant}.json")
            assert pack == prior == build["train"]
            assert pack["shape"] == [128, 256] and sum(pack["tokens"].values()) == 32768
            assert record["checkpoint_sha256"] == build["checkpoint_sha256"]
            assert build["packed_projections"] == build["grid_projections"] == 252
            assert build["seed"] == seed
            assert record["code_task_ids"] == bf16["code_task_ids"] and passes[variant]["total"] == 64
            assert record["datasets"] == bf16["datasets"]
            assert record["generation_max_new_tokens"] == bf16["generation_max_new_tokens"]
            for task in ("math", "cs"):
                labels = record[task]["labels"]
                predictions = record[task]["predictions"]
                assert labels == bf16[task]["labels"]
                assert len(labels) == record[task]["questions"] == len(predictions)
                assert sum(a == b for a, b in zip(labels, predictions)) == record[task]["correct"]
            arm = scores(record, passes[variant])
            arms[variant] = arm
            arms[f"{variant}_oneshot_s"] = build["oneshot_s"]
            arms[f"{variant}_evaluation_s"] = record["evaluation_seconds"]
        sample, token = arms["samples"], arms["tokens"]
        arms["token_minus_sample"] = {key: token[key] - sample[key] for key in sample}
        summary["seeds"][seed] = arms
    summary["mean_token_minus_sample"] = {
        key: mean(row["token_minus_sample"][key] for row in summary["seeds"].values())
        for key in summary["BF16"]
    }
    data = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    (root / "summary.json").write_text(data)
    print(data)


if __name__ == "__main__":
    main()
