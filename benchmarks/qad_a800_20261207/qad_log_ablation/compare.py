"""Verify the QAD logging ablation's matched controls and raw tensor bytes."""

import argparse
import json
import mmap
from contextlib import ExitStack
from pathlib import Path


def header(weights):
    length = int.from_bytes(weights[:8], byteorder="little")
    data_start = 8 + length
    tensors = json.loads(weights[8:data_start])
    tensors.pop("__metadata__", None)
    return data_start, tensors


def compare_tensors(control_path, candidate_path):
    with ExitStack() as stack:
        arrays = []
        for path in (control_path, candidate_path):
            handle = stack.enter_context(path.open("rb"))
            arrays.append(stack.enter_context(mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)))
        control, candidate = arrays
        c_start, c_header = header(control)
        t_start, t_header = header(candidate)
        changed = []
        assert c_header.keys() == t_header.keys()
        for name, before in c_header.items():
            after = t_header[name]
            a, b = before["data_offsets"]
            i, j = after["data_offsets"]
            if (
                before["dtype"] != after["dtype"]
                or before["shape"] != after["shape"]
                or control[c_start+a:c_start+b] != candidate[t_start+i:t_start+j]
            ):
                changed.append(name)
    return {"tensors": len(c_header), "changed_tensors": changed}


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    result = {}
    for seed in (42, 43):
        run = args.runs / f"seed-{seed}"
        control, candidate = (load(run / v / "build.json") for v in ("control", "candidate"))
        same_fields = (
            "source_sha", "seed", "train", "init_grid_sha256", "teacher_sha256",
            "scheme", "device", "packages", "arm",
        )
        assert all(control[k] == candidate[k] for k in same_fields)
        a, b = (load(run / f"{v}-audit.json")["blocks"] for v in ("control", "candidate"))
        assert a.keys() == b.keys()
        validation_changed = [name for name in a if a[name]["validation_mse"] != b[name]["validation_mse"]]
        updates_changed = [name for name in a if a[name]["updates"] != b[name]["updates"]]
        result[seed] = {
            "order": (run / "order.txt").read_text().splitlines(),
            "control_s": control["oneshot_s"],
            "candidate_s": candidate["oneshot_s"],
            "saved_s": control["oneshot_s"] - candidate["oneshot_s"],
            "control_peak_allocated_bytes": control["peak_allocated_bytes"],
            "candidate_peak_allocated_bytes": candidate["peak_allocated_bytes"],
            "control_train_mse_calls": sum(len(r["train_mse"]) for r in a.values()),
            "candidate_train_mse_calls": sum(len(r["train_mse"]) for r in b.values()),
            "validation_mse_calls_per_arm": sum(len(r["validation_mse"]) for r in a.values()),
            "validation_mse_changed_blocks": validation_changed,
            "control_optimizer_steps": sum(r["updates"] for r in a.values()),
            "optimizer_steps_changed_blocks": updates_changed,
            "same_checkpoint_sha256": control["checkpoint_sha256"] == candidate["checkpoint_sha256"],
            **compare_tensors(
                run / "control/packed/model.safetensors",
                run / "candidate/packed/model.safetensors",
            ),
        }
    text = json.dumps(result, indent=2) + "\n"
    (args.runs / "comparison.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
