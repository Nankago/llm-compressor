"""Summarize measured intervals, coverage, and a separate sampled Gram estimate."""
import argparse
import json
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    args = parser.parse_args()
    data = json.loads(args.profile.read_text())
    rows = data["coverage"]
    counts = [count for layer in rows for count in layer["expert_rows"].values()]
    direct = data["intervals"]
    gram = {key: stats for key, stats in direct.items() if key.startswith("gram_hessian/")}
    print(json.dumps({
        "measured": {
            "stages": data["stages"],
            "intervals": direct,
            "effective_calibration_tokens": data["calibration_tokens"],
            "route": data["route"],
            "layers_matching_expected_routed_rows": data["layers_matching_expected_routed_rows"],
            "expert_coverage_per_layer": [layer["covered"] for layer in rows],
            "expert_routed_rows_min_median_max": [min(counts), statistics.median(counts), max(counts)],
            "rtn_fallback_modules": data["rtn_fallback_modules"],
            "writeback_by_parameter_and_device": data["writeback_by_parameter_and_device"],
        },
        "estimate": {
            "gram_stream_seconds_scaled_by_calls_per_sample_within_width": sum(
                stats["sampled_stream_seconds"] * stats["calls"] / stats["samples"]
                for stats in gram.values()
            )
        },
    }, indent=2))


if __name__ == "__main__":
    main()
