"""Collect paired quality, costs and guard records from run_w4a8.sh."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def summarize(root):
    output = {"groups": {}, "comparisons": {}, "phases_seed42": {}, "gpu": {}}
    for guard in sorted(root.glob("*.device.json")):
        d = read(guard)
        if d["foreign"] or d["exit"]:
            raise ValueError(f"Unusable GPU run: {guard}")
        output["gpu"][guard.name.removesuffix(".device.json")] = {
            k: d[k] for k in ("gpu", "before", "after", "foreign", "exit", "elapsed_s")
        }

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
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root), indent=2, allow_nan=False) + "\n")
