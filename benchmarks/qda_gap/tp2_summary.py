"""Pair true TP=2 scores by WikiText paragraph and ARC-Easy question."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def paired(scores, left, right, indices):
    a, b = scores[left], scores[right]
    assert [(r["row"], r["positions"]) for r in a["rows"]] == [
        (r["row"], r["positions"]) for r in b["rows"]
    ]
    weights = np.array([r["positions"] for r in a["rows"]])
    changes = np.array(
        [x["kl_sum"] - y["kl_sum"] for x, y in zip(a["rows"], b["rows"], strict=True)]
    )
    boot = changes[indices].sum(axis=1) / weights[indices].sum(axis=1)
    n = a["arc"]["total"]
    assert n == b["arc"]["total"] == 2376
    left_correct, right_correct = [
        np.unpackbits(
            np.frombuffer(
                bytes.fromhex(item["arc"]["correct_bits_little"]), dtype=np.uint8
            ),
            bitorder="little",
        )[:n].astype(bool)
        for item in (a, b)
    ]
    assert left_correct.sum() == a["arc"]["correct"]
    assert right_correct.sum() == b["arc"]["correct"]
    return dict(
        kl=a["kl"] - b["kl"],
        kl_paragraph_bootstrap_95=np.quantile(boot, [0.025, 0.975]).tolist(),
        ppl=a["ppl"] - b["ppl"],
        arc_gained=int((left_correct & ~right_correct).sum()),
        arc_lost=int((right_correct & ~left_correct).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("arc", type=Path)
    parser.add_argument(
        "tokenizers",
        type=Path,
        nargs=4,
        metavar="MODEL",
        help="Teacher, stock, whole, local tokenizer directories",
    )
    args = parser.parse_args()
    from tp2_evaluate import arc_inputs

    arc_hashes = []
    for source in args.tokenizers:
        examples, answers = arc_inputs(source, args.arc)
        digest = hashlib.sha256()
        digest.update(np.asarray(answers, dtype="<i4").tobytes())
        for index, begin, ids in examples:
            digest.update(
                np.asarray([index, begin, len(ids), *ids], dtype="<i4").tobytes()
            )
        arc_hashes.append(digest.hexdigest())
    assert len(set(arc_hashes)) == 1, "ARC-Easy token IDs or scoring offsets differ"
    scores, devices = {}, {}
    for arm in ("teacher", "stock", "whole", "local"):
        scores[arm] = json.loads((args.directory / f"tp2-{arm}.json").read_text())
        devices[arm] = json.loads(
            (args.directory / f"tp2-{arm}.device.json").read_text()
        )
        assert devices[arm]["exit"] == 0 and not devices[arm]["foreign"]
        assert scores[arm]["tokens_sha256"] == scores["teacher"]["tokens_sha256"]
        assert scores[arm]["positions"] == 9355 and len(scores[arm]["rows"]) == 128
        assert len(devices[arm]["worker_pids"]) == 2 and all(
            devices[arm]["worker_pids"].values()
        )
    audit = json.loads((args.directory / "recode-gpu.json").read_text())
    assert audit["device"] == "cuda" and audit["whole_control_differences"] == 0
    assert sum(v["changed"] for v in audit["modules"].values()) == audit["changed"]
    assert len(set(v["model_sha256"] for v in scores.values())) == 4
    indices = np.random.default_rng(727).integers(128, size=(10000, 128))
    diffs = {
        f"{a}_minus_{b}": paired(scores, a, b, indices)
        for a, b in (("whole", "stock"), ("local", "stock"), ("local", "whole"))
    }
    args.out.write_text(
        json.dumps(
            dict(
                scores=scores,
                devices=devices,
                recode=audit,
                contrasts=diffs,
                arc_input_sha256=arc_hashes[0],
            ),
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )
    print(json.dumps(diffs, indent=2))


if __name__ == "__main__":
    main()
