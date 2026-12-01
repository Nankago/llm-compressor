"""Collect paired quality, costs and guard records from run_w4a8.sh."""

import argparse
import json
import math
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch


def read(path):
    return json.loads(path.read_text())


def summarize(root):
    output = {"groups": {}, "comparisons": {}, "phases_seed42": {}, "gpu": {}}
    output["provenance"] = {
        "base": "aa1bda3570dc261e8c39c2825238a39cf61ff950",
        "experiment_code": subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", "examples/gptaq/activation.py"],
            text=True,
        ).strip(),
        "model": "Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca",
        "wiki": "Salesforce/wikitext@b08601e04326c79dfdd32d625aee71d232d685c3",
        "arc": "allenai/ai2_arc@210d026faf9955653af8916fad021475a3f00453",
        "python": platform.python_version(),
        "cuda_runtime": torch.version.cuda,
        "packages": {
            k: version(k)
            for k in (
                "torch",
                "triton",
                "transformers",
                "compressed-tensors",
                "huggingface-hub",
                "accelerate",
                "numpy",
                "safetensors",
                "pyarrow",
                "tokenizers",
                "nvidia-ml-py",
                "loguru",
            )
        },
    }
    for guard in sorted(root.glob("*.device.json")):
        d = read(guard)
        if d["foreign"] or d["exit"]:
            raise ValueError(f"Unusable GPU run: {guard}")
        output["gpu"][guard.name.removesuffix(".device.json")] = {
            k: d[k] for k in ("gpu", "before", "after", "foreign", "exit", "elapsed_s")
        }

    uuids = {g["gpu"] for g in output["gpu"].values()}
    assert len(uuids) == 1
    output["provenance"]["gpu_name_and_driver"] = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            next(iter(uuids)),
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()

    def build(name):
        b = read(root / name / "build.json")
        assert (
            b["packed_projections"] == 196
            and b["activation"] == "symmetric-int8-token-absmax-v1"
        )
        return b

    for tag in ("smoke", "s42", "s43"):
        panel = read(root / f"kl-{tag}.json")
        assert panel["quality"]["bf16"]["kl"] == 0
        seeds = set()
        for arm in "ABC":
            name = f"{tag}-{arm}"
            b = build(name)
            seeds.add(b["train"]["sha256"])
            assert b["alpha"] == (0.3 if arm == "C" else 0)
            assert b["float_prefix"] == (arm == "B")
            assert panel["builds"][name]["checkpoint_sha256"] == b["checkpoint_sha256"]
            assert panel["positions"] == (252 if tag == "smoke" else 6096)
            row = {
                k: b[k]
                for k in (
                    "checkpoint_sha256",
                    "first_block_sha256",
                    "train",
                    "alignment",
                )
            }
            row["train"] = {
                k: v for k, v in row["train"].items() if k != "article_and_offset"
            }
            row.update(
                kl=panel["quality"][name]["kl"],
                ppl=panel["quality"][name]["ppl"],
                kl_eval_s=panel["evaluation_s"][name],
                positions=panel["positions"],
                evaluation_sha256=panel["test"]["sha256"],
                article_kl=[v[0] for v in panel["quality"][name]["article_kl_nll"]],
            )
            row["runs"] = []
            reps = [name] if tag == "smoke" else [name, "r2-" + name, "r3-" + name]
            for rep in reps:
                trial = build(rep)
                assert trial["train"] == b["train"] and trial["alpha"] == b["alpha"]
                assert trial["float_prefix"] == b["float_prefix"]
                row["runs"].append(
                    {
                        k: trial[k]
                        for k in (
                            "quantization_s",
                            "export_s",
                            "build_peak_cuda_bytes",
                            "peak_rss_kib",
                            "checkpoint_sha256",
                        )
                    }
                )
            if tag != "smoke":
                task = read(root / f"arc-{name}.json")
                assert task["model_sha256"] == b["checkpoint_sha256"] and task[
                    "row_ids"
                ] == list(range(2376))
                row["arc"] = {
                    k: task[k]
                    for k in ("correct", "evaluated", "correct_bits", "elapsed_s")
                }
            output["groups"][name] = row
        assert len(seeds) == 1
        if tag != "smoke":
            fitted = output["groups"][tag + "-C"]
            for arm in "AB":
                control = output["groups"][tag + "-" + arm]
                diff = np.array(fitted["article_kl"]) - control["article_kl"]
                indices = np.random.default_rng(7651).integers(
                    len(diff), size=(10000, len(diff))
                )
                pair = {}
                pair["delta_kl"] = float(diff.mean())
                pair["delta_kl_article_ci95"] = np.quantile(
                    diff[indices].mean(1), [0.025, 0.975]
                ).tolist()
                pair["delta_correct"] = (
                    fitted["arc"]["correct"] - control["arc"]["correct"]
                )

                def bits(row):
                    return np.unpackbits(
                        np.frombuffer(
                            bytes.fromhex(row["arc"]["correct_bits"]), dtype=np.uint8
                        ),
                        bitorder="little",
                    )[:2376]

                good, bad = bits(fitted), bits(control)
                pair["won"] = int(((good == 1) & (bad == 0)).sum())
                pair["lost"] = int(((good == 0) & (bad == 1)).sum())
                n = pair["won"] + pair["lost"]
                tail = min(pair["won"], pair["lost"])
                pair["mcnemar_p"] = min(
                    1.0, 2 * sum(math.comb(n, j) for j in range(tail + 1)) / 2**n
                )
                pair["build_deltas_s"] = [
                    a["quantization_s"] - b["quantization_s"]
                    for a, b in zip(fitted["runs"], control["runs"], strict=True)
                ]
                output["comparisons"][tag + "-C-vs-" + arm] = pair
    full = read(root / "kl-s42.json")
    output["bf16"] = {k: full["quality"]["bf16"][k] for k in ("kl", "ppl")}
    task = read(root / "arc-bf16.json")
    output["bf16"].update(
        {
            k: task[k]
            for k in (
                "correct",
                "evaluated",
                "correct_bits",
                "model_sha256",
                "elapsed_s",
            )
        }
    )
    for arm in "ABC":
        d = root / ("diag-" + arm)
        output["phases_seed42"][arm] = {
            "spans": read(d / "phases.json"),
            "checkpoint_matches_primary": build(d.name)["checkpoint_sha256"]
            == output["groups"]["s42-" + arm]["checkpoint_sha256"],
        }
    output["reload_audit"] = read(root / "audit.json")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root), indent=2, allow_nan=False) + "\n")
