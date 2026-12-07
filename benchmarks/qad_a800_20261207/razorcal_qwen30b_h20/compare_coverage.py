"""Summarize matched layer/expert routing records."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    samples, tokens = (json.loads(p.read_text()) for p in (args.samples, args.tokens))
    assert samples["shape"] == tokens["shape"]
    assert samples["domains"] == tokens["domains"]
    assert samples["router_top_k"] == tokens["router_top_k"]

    counts = [np.asarray(record["counts_by_layer_expert"]) for record in (samples, tokens)]
    before, after = counts
    assignments = np.prod(samples["shape"]) * samples["router_top_k"]
    assert before.shape == after.shape
    assert np.all(before.sum(axis=1) == assignments)
    assert np.all(after.sum(axis=1) == assignments)
    tails = {}
    for cap in (0, 128, 256, 512, 1024):
        low_before, low_after = before <= cap, after <= cap
        tails[str(cap)] = {
            "samples": int(low_before.sum()),
            "tokens": int(low_after.sum()),
            "left_cold": int((low_before & ~low_after).sum()),
            "entered_cold": int((~low_before & low_after).sum()),
        }
    domain_zero = {}
    for record, total in zip((samples, tokens), counts):
        by_domain = np.asarray(record["counts_by_layer_domain_expert"])
        assert np.array_equal(by_domain.sum(axis=1), total)
        domain_zero[record["mode"]] = dict(
            zip(record["domains"], (by_domain == 0).sum(axis=(0, 2)).tolist())
        )
    result = {
        "tail_counts": tails,
        "min": [int(count.min()) for count in counts],
        "median_layer_p05": [
            float(np.median(np.quantile(count, 0.05, axis=1))) for count in counts
        ],
        "domain_zero_pairs": domain_zero,
        "matched_pairs": int(before.size),
        "minimum_locations": [np.argwhere(count == count.min()).tolist() for count in counts],
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
