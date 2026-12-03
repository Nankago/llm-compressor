import argparse
import json

import torch
from llmcompressor.modifiers.gptq.helpers import _gram

def timing_pair(base, candidate, loops=150):
    for _ in range(15):
        base()
        candidate()
    samples = []
    for repeat in range(6):
        pair = {}
        order = (("base", base), ("bf16", candidate))
        for name, operation in order if repeat % 2 == 0 else reversed(order):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(loops):
                operation()
            end.record()
            end.synchronize()
            pair[name] = start.elapsed_time(end) * 1000 / loops
        samples.append(pair)
    return samples

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Compare GPTQ Gram precision on CUDA.")
    parser.add_argument("--disable-bf16-reduced-precision-reduction", action="store_true")
    args = parser.parse_args()
    if args.disable_bf16_reduced_precision_reduction:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(42)
    results = []
    for mode in ("highest", "high"):
        torch.set_float32_matmul_precision(mode)
        for features, tokens in ((512, 1024), (1024, 128), (1024, 1024), (2048, 1024)):
            x = torch.randn(tokens, features, device="cuda", dtype=torch.bfloat16).T
            base = lambda: _gram(x)
            candidate = lambda: torch.mm(x, x.T, out_dtype=torch.float32).mul_(2)
            reference = 2 * (x.double() @ x.double().T)
            metrics = {}
            for name, fn in (("base", base), ("bf16", candidate)):
                diff = fn().double() - reference
                metrics[name] = {
                    "relative_fro": (diff.norm() / reference.norm()).item(),
                    "max_abs": diff.abs().max().item(),
                }
            results.append(dict(mode=mode, features=features, tokens=tokens,
                                errors=metrics, paired_us=timing_pair(base, candidate)))
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                          input="seed 42 synthetic BF16 normal", results=results), indent=2))

if __name__ == "__main__":
    main()
