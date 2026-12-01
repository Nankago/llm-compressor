"""Check one held-out sequence at every projection in three reloaded exports."""

import argparse
import contextlib
import json
from pathlib import Path

import torch
from activation import READERS, fake_int8
from inputs import TEST, windows
from score import load
from transformers import AutoTokenizer


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "test", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True, nargs="+")
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    ids, _ = windows(a.test, TEST, tok, 1, 64, 7651)
    ids = ids.cuda()

    def predict(path):
        model = load(path, "cuda", False)
        return model(ids, use_cache=False).logits.float().log_softmax(-1)

    ref, again = predict(a.model), predict(a.model)
    assert torch.equal(ref, again)
    data = {
        "independent_bf16_self_kl": (ref.exp() * (ref - again)).sum(-1).mean().item(),
        "candidates": {},
    }
    for path in a.candidates:
        model = load(path, "cuda", True)
        raw = {}
        checks, changed = [], []

        def before(mod, args):
            raw[mod] = args[0]

        def after(mod, args):
            x = raw.pop(mod)
            checks.append((args[0] == fake_int8(x)).all())
            changed.append((args[0] != x).count_nonzero())

        with contextlib.ExitStack() as stack:
            for block in model.model.layers:
                for group in READERS:
                    for name in group:
                        m = block.get_submodule(name)
                        stack.callback(
                            m.register_forward_pre_hook(before, prepend=True).remove
                        )
                        stack.callback(m.register_forward_pre_hook(after).remove)
            model(ids, use_cache=False)
        counts = torch.stack(changed)
        assert (
            not raw
            and len(checks) == 196
            and torch.stack(checks).all()
            and (counts > 0).all()
        )
        data["candidates"][path.name] = {
            "verified_input_calls": len(checks),
            "calls_with_changed_input": (counts > 0).sum().item(),
            "changed_elements": counts.sum().item(),
        }
        del model
    a.out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
