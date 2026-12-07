"""Summarize same-item domain results over the four calibration seeds."""

import argparse
import json
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    rows = {}
    held_out = None
    for seed in range(42, 46):
        result = json.loads((args.evidence / f"result-{seed}.json").read_text())
        assert result["seed"] == seed
        controls = tuple(result[k] for k in ("datasets", "mmlu_labels", "mbpp_task_ids"))
        if held_out is None:
            held_out = controls
        assert held_out == controls
        rows[seed] = {}
        for label, arm in result["arms"].items():
            code = arm["code"]
            nll = sum(code["case_nll_sum"]) / sum(code["case_tokens"])
            assert nll == code["reference_nll"]
            row = {
                "math_correct": arm["math"]["correct"],
                "cs_correct": arm["cs"]["correct"],
                "code_nll": nll,
            }
            for task in ("math", "cs"):
                predictions = arm[task]["predictions"]
                labels = result["mmlu_labels"][task]
                assert len(predictions) == len(labels) == arm[task]["questions"]
                assert arm[task]["correct"] == sum(
                    prediction == gold for prediction, gold in zip(predictions, labels)
                )
            rows[seed][label] = row
    deltas = {}
    for seed, row in rows.items():
        token, sample = row["RazorCal tokens"], row["RazorCal samples"]
        deltas[seed] = {key: token[key] - sample[key] for key in token}
    summary = {
        "scores": rows,
        "token_minus_sample": deltas,
        "mean_token_minus_sample": {
            metric: mean(row[metric] for row in deltas.values())
            for metric in deltas[42]
        },
    }
    data = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    (args.evidence / "four-seed-summary.json").write_text(data)
    print(data)


if __name__ == "__main__":
    main()
