"""Compare QAD with and without its two train-set MSE logging passes."""

import argparse
import difflib
import inspect
import json
import runpy
import sys
import textwrap
from pathlib import Path
from unittest.mock import patch

from llmcompressor.modifiers.qad import QADModifier


def candidate_method(method, diff_path):
    before = textwrap.dedent(inspect.getsource(method))
    after = before
    changes = (
        ("        initial_train = self._evaluate(seq_targets, train)\n", ""),
        ("        final_train = self._evaluate(seq_targets, train)\n", ""),
        ('            "QAD {}: {} updates over {} epochs; train MSE {:.6e} -> {:.6e}, "\n', '            "QAD {}: {} updates over {} epochs; "\n'),
        ("            initial_train,\n            final_train,\n", ""),
    )
    for old, new in changes:
        if after.count(old) != 1:
            raise ValueError(f"Expected one occurrence: {old!r}")
        after = after.replace(old, new)
    diff_path.write_text("".join(difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile="control/_apply_distillation", tofile="candidate/_apply_distillation",
    )))
    definitions = {}
    exec(compile(after, "<QAD logging ablation>", "exec"), method.__globals__, definitions)
    return definitions[method.__name__]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("control", "candidate"), required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("build", type=Path)
    args, forwarded = parser.parse_known_args()
    original_apply = QADModifier._apply_distillation
    original_evaluate = QADModifier._evaluate
    original_train = QADModifier._train_with_validation
    apply = (
        candidate_method(original_apply, args.audit.with_suffix(".diff"))
        if args.variant == "candidate" else original_apply
    )
    blocks = {}
    active = None

    def traced_apply(self, targets, train, validation):
        nonlocal active
        name = self._first_last_name(targets)
        assert name not in blocks and active is None
        record = {"train_mse": [], "validation_mse": [], "updates": None}
        blocks[name] = record
        active = train, validation, record
        try:
            return apply(self, targets, train, validation)
        finally:
            active = None

    def traced_evaluate(self, targets, batches):
        train, validation, record = active
        if batches is train:
            key = "train_mse"
        elif batches is validation:
            key = "validation_mse"
        else:
            raise ValueError("Unexpected QAD evaluation batches")
        value = original_evaluate(self, targets, batches)
        record[key].append(value.hex())
        return value

    def traced_train(self, *args, **kwargs):
        count = original_train(self, *args, **kwargs)
        active[2]["updates"] = count
        return count

    with (
        patch.object(QADModifier, "_apply_distillation", traced_apply),
        patch.object(QADModifier, "_evaluate", traced_evaluate),
        patch.object(QADModifier, "_train_with_validation", traced_train),
        patch.object(sys, "argv", [str(args.build), *forwarded]),
    ):
        runpy.run_path(str(args.build), run_name="__main__")
    expected_train = 2 if args.variant == "control" else 0
    assert len(blocks) == 28
    for record in blocks.values():
        assert len(record["train_mse"]) == expected_train
        assert len(record["validation_mse"]) == 3
        assert record["updates"] > 0
    args.audit.write_text(json.dumps(
        {"variant": args.variant, "blocks": blocks}, indent=2, allow_nan=False
    ) + "\n")


if __name__ == "__main__":
    main()
