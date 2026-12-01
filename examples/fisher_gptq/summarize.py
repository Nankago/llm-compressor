"""Aggregate build costs, paired quality, and packed-code changes."""

import json
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

QWEN4_MANIFEST = "6abb9b5dee4ee6083461cb19c5815848d48bb93fdbafae8017585ded4fbd3d04"


def read(path):
    return json.loads(path.read_text())


def packed_diff(left, right):
    fields = dict(
        codes=0, changed_codes=0, modules=0, changed_modules=0, changed_scale_elements=0
    )
    with (
        safe_open(left / "model.safetensors", framework="pt") as first,
        safe_open(right / "model.safetensors", framework="pt") as r,
    ):
        assert first.keys() == r.keys()
        for key in first.keys():
            if key.endswith(".weight_packed"):
                d = np.bitwise_xor(
                    first.get_tensor(key).numpy().view(np.uint32),
                    r.get_tensor(key).numpy().view(np.uint32),
                )
                fields["codes"] += d.size * 8
                # Reduce each four-bit nibble into its least significant bit.
                d |= d >> 1
                d |= d >> 2
                nc = int(np.bitwise_count(d & 0x11111111).sum())
                fields["changed_codes"] += nc
                fields["modules"] += 1
                fields["changed_modules"] += int(nc > 0)
            if key.endswith(".weight_scale"):
                fields["changed_scale_elements"] += int(
                    (first.get_tensor(key) != r.get_tensor(key)).sum()
                )
    return fields


def bits(d):
    out = np.unpackbits(
        np.frombuffer(bytes.fromhex(d["correct_bits"]), dtype=np.uint8),
        bitorder="little",
    )[:2376]
    assert int(out.sum()) == d["correct"] and d["row_ids"] == list(range(2376))
    return out


def main(root, out, seeds):
    report = {"seeds": {}, "quality": {}, "comparisons": {}, "runs": {}, "device": {}}
    rep_by_hash = {}
    for seed in seeds:
        panel = read(root / f"kl-{seed}.json")
        assert panel["positions"] == 6096 and panel["quality"]["bf16"]["kl"] == 0
        if "test" in report:
            assert report["test"] == panel["test"]
        report["test"] = panel["test"]
        report.setdefault("evaluation", {})[f"kl-{seed}"] = panel["evaluation_s"]
        report["teacher"] = dict(ppl=panel["quality"]["bf16"]["ppl"], kl=0)
        for name in panel["builds"]:
            arm = panel["builds"][name]["arm"]
            d = read(root / f"arc-{name}.json")
            key = panel["builds"][name]["checkpoint_sha256"]
            assert key == d["model_sha256"]
            rep_by_hash[key] = name
            q = panel["quality"][name]
            bits(d)
            report["evaluation"]["arc-" + name] = d["elapsed_s"]
            report["quality"][name] = {
                **q,
                "correct": d["correct"],
                "correct_bits": d["correct_bits"],
            }
        for rep in [1, 2, 3]:
            for arm in "ABC":
                k = f"s{seed}-r{rep}-{arm}"
                b = read(root / k / "build.json")
                report["runs"][k] = {
                    f: b[f]
                    for f in (
                        "arm",
                        "checkpoint_sha256",
                        "phases",
                        "total_s",
                        "peak_rss_kib",
                        "probe",
                        "first_block_sha256",
                    )
                }
                report["runs"][k]["evaluated_as"] = rep_by_hash[b["checkpoint_sha256"]]
                s = report["seeds"].setdefault(str(seed), {})
                cal = s.setdefault("train", b["train"])
                assert cal == b["train"]
                if arm != "A":
                    stored = s.setdefault(arm, b["teacher"])
                    assert stored == b["teacher"]
                assert b["probe"]["samples"] == 128
                assert b["packed_projections"] == (
                    252 if b.get("source_sha256") == QWEN4_MANIFEST else 196
                )
        for c in ("A", "C"):
            primary = f"s{seed}-r1-"
            b = report["quality"][primary + "B"]
            a = report["quality"][primary + c]
            d = (
                np.asarray(b["article_kl_nll"])[:, 0]
                - np.asarray(a["article_kl_nll"])[:, 0]
            )
            draws = np.random.default_rng(20261201).integers(
                len(d), size=(10000, len(d))
            )
            xb, yb = (bits(read(root / f"arc-{primary}{v}.json")) for v in ("B", c))
            tdiff = [
                report["runs"][f"s{seed}-r{r}-B"]["total_s"]
                - report["runs"][f"s{seed}-r{r}-{c}"]["total_s"]
                for r in (1, 2, 3)
            ]
            report["comparisons"][f"s{seed}-B-{c}"] = {
                "delta_kl": float(d.mean()),
                "ci95_kl": np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
                "delta_ppl": b["ppl"] - a["ppl"],
                "correct_delta": b["correct"] - a["correct"],
                "won": int(((xb == 1) & (yb == 0)).sum()),
                "lost": int(((xb == 0) & (yb == 1)).sum()),
                "total_paired_delta_s": tdiff,
                "packed": packed_diff(root / (primary + "B"), root / (primary + c)),
            }
    task = read(root / "arc-bf16.json")
    bits(task)
    report["evaluation"]["arc-bf16"] = task["elapsed_s"]
    report["teacher"].update(correct=task["correct"], correct_bits=task["correct_bits"])
    smoke = read(root / "smoke-score.json")
    report["smoke"] = {
        k: dict(
            sha=b["checkpoint_sha256"], probe=b["probe"], kl=smoke["quality"][k]["kl"]
        )
        for k, b in smoke["builds"].items()
    }
    assert report["smoke"]["smoke-ones"] == report["smoke"]["smoke-A"]
    for f in sorted(root.glob("*.device.json")):
        d = read(f)
        assert not d["foreign"] and not d["exit"] and not d["before"]["pids"]
        report["device"][f.name.removesuffix(".device.json")] = {
            k: d[k] for k in ("gpu", "before", "after", "elapsed_s")
        }
    assert len({v["gpu"] for v in report["device"].values()}) == 1
    out.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        list(map(int, sys.argv[3:])) or [42, 43, 44],
    )
