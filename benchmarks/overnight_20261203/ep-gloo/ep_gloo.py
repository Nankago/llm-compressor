"""Compare single-process GPTQ to a two-owner CPU/Gloo calibration fixture."""

import argparse
import json
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from compressed_tensors.compressors import PackedQuantizationCompressor
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from safetensors.torch import load_file, save_file

from llmcompressor.modifiers.gptq.gptq_quantize import quantize_weight
from llmcompressor.modifiers.gptq.helpers import accumulate_hessian, make_empty_hessian
from llmcompressor.observers import Observer

SAMPLES, TOKENS, WIDTH = 5, 21, 32
ARGS = QuantizationArgs(
    num_bits=4,
    type="int",
    strategy="group",
    group_size=16,
    symmetric=True,
    observer="memoryless_minmax",
)
SCHEME = QuantizationScheme(targets=["Linear"], weights=ARGS)


def layer(seed):
    torch.manual_seed(seed)
    return torch.nn.Linear(WIDTH, WIDTH, bias=False).eval()


def inputs(samples):
    # Independent seeds give identical tokens on a single process and either shard.
    return torch.stack(
        [
            torch.randn(
                TOKENS, WIDTH, generator=torch.Generator().manual_seed(9100 + i)
            )
            for i in samples
        ]
    )


def routes(ids):
    # Sample 0 goes only to expert 0; sample 4 goes only to expert 1.
    sample, token = ids // TOKENS, ids % TOKENS
    return torch.where(
        sample == 0, 0, torch.where(sample == 4, 1, (token % (sample + 2) == 0).long())
    )


def statistics(module, values, ids):
    hessian = make_empty_hessian(module)
    samples = torch.zeros(())
    ids, order = ids.sort()
    values = values[order]
    for sample in (ids // TOKENS).unique():
        # A 2D forward is one sample in production GPTQ. Preserve that
        # convention for a partially routed sequence and omit absent sequences.
        subset = values[ids // TOKENS == sample]
        accumulate_hessian(subset, module, hessian, samples)
    return hessian, samples


def solve(module, stats):
    hessian, count = stats
    weight = module.weight.detach()
    observer = Observer.load_from_registry(
        "memoryless_minmax", base_name="weight", args=ARGS
    )
    params = observer(weight).get_qparams()
    scale, zero = params["scale"], params["zero_point"]
    quantized, _, fallback = quantize_weight(
        weight[None].clone(),
        (hessian / count)[None],
        scale[None],
        zero[None],
        None,
        ARGS,
        blocksize=16,
        percdamp=0.01,
    )
    assert not fallback.item(), "Fixture expected the Hessian solve to succeed"
    packed = PackedQuantizationCompressor.compress(
        {"weight": quantized[0], "weight_scale": scale, "weight_zero_point": zero},
        SCHEME,
    )
    diagnostic = {"hessian": hessian, "samples": count, "scale": scale, "zero": zero}
    return diagnostic, packed


def add_layer(name, module, stats, diagnostics, export):
    diag, packed = solve(module, stats)
    diagnostics.update({f"{name}.{key}": tensor for key, tensor in diag.items()})
    export.update({f"{name}.{key}": tensor for key, tensor in packed.items()})


def single(root):
    shared = layer(100)
    tokens = inputs(range(SAMPLES))
    ids = torch.arange(SAMPLES * TOKENS)
    hidden = shared(tokens).flatten(0, 1)
    diagnostic, export = {}, {}
    add_layer(
        "shared",
        shared,
        statistics(shared, tokens.flatten(0, 1), ids),
        diagnostic,
        export,
    )
    for owner in range(2):
        expert = layer(101 + owner)
        chosen = routes(ids) == owner
        add_layer(
            f"experts.{owner}",
            expert,
            statistics(expert, hidden[chosen], ids[chosen]),
            diagnostic,
            export,
        )
    save_file(diagnostic, root / "single-stats.safetensors")
    save_file(export, root / "single-export.safetensors")


def dispatch(hidden, ids):
    destinations = routes(ids)
    send_counts = destinations.bincount(minlength=2)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts)
    order = destinations.argsort(stable=True)
    received = []
    for values in (ids, hidden):
        recv = values.new_empty((recv_counts.sum().item(), *values.shape[1:]))
        dist.all_to_all_single(
            recv, values[order], recv_counts.tolist(), send_counts.tolist()
        )
        received.append(recv)
    return received


def two_rank(root):
    if dist.get_world_size() != 2:
        raise ValueError("Run with two CPU ranks")
    rank = dist.get_rank()
    shared, expert = layer(100), layer(101 + rank)
    samples = list(range(rank, SAMPLES, 2))
    tokens = inputs(samples)
    ids = (torch.tensor(samples)[:, None] * TOKENS + torch.arange(TOKENS)).flatten()
    stats = statistics(shared, tokens.flatten(0, 1), ids)
    # Reduce shared statistics to one solver, then broadcast its result.
    for tensor in stats:
        dist.reduce(tensor, dst=0)
    received_ids, received_hidden = dispatch(shared(tokens).flatten(0, 1), ids)
    all_ids = torch.arange(SAMPLES * TOKENS)
    torch.testing.assert_close(
        received_ids.sort().values, all_ids[routes(all_ids) == rank]
    )
    diagnostic, export = {}, {}
    add_layer(
        f"experts.{rank}",
        expert,
        statistics(expert, received_hidden, received_ids),
        diagnostic,
        export,
    )
    shared_export = [None]
    if rank == 0:
        add_layer("shared", shared, stats, diagnostic, export)
        shared_export[0] = {
            key: value for key, value in export.items() if key.startswith("shared.")
        }
    dist.broadcast_object_list(shared_export, src=0)
    reference = load_file(root / "single-export.safetensors")
    for key, value in shared_export[0].items():
        torch.testing.assert_close(value, reference[key], rtol=0, atol=0)
    save_file(diagnostic, root / f"rank{rank}-stats.safetensors")
    save_file(export, root / f"rank{rank}-export.safetensors")
    dist.barrier()
    if rank == 0:
        compare(root)


def compare(root):
    report = {}
    for kind in ["stats", "export"]:
        reference = load_file(root / f"single-{kind}.safetensors")
        merged = {}
        for rank in range(2):
            shard = load_file(root / f"rank{rank}-{kind}.safetensors")
            assert merged.keys().isdisjoint(shard), "Duplicate shard keys"
            merged.update(shard)
        assert merged.keys() == reference.keys(), "Shard union differs from reference"
        report[kind] = {}
        for key, actual in sorted(merged.items()):
            expected = reference[key]
            tolerance = (
                {"atol": 3e-5, "rtol": 1e-6}
                if key.endswith(".hessian")
                else {"atol": 0, "rtol": 0}
            )
            torch.testing.assert_close(actual, expected, **tolerance)
            report[kind][key] = {
                "shape": list(actual.shape),
                "dtype": str(actual.dtype),
                "max_abs_diff": (actual.double() - expected.double())
                .abs()
                .max()
                .item(),
                "byte_equal": actual.numpy().tobytes() == expected.numpy().tobytes(),
            }
            if key.endswith(".samples"):
                report[kind][key]["count"] = int(actual)
            if kind == "export":
                assert report[kind][key]["byte_equal"], key
    ids = torch.arange(SAMPLES * TOKENS)
    report["routed_tokens"] = {
        "expert0": int((routes(ids) == 0).sum()),
        "expert1": int((routes(ids) == 1).sum()),
    }
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["single", "two-rank"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.mode == "single":
        single(args.output)
    else:
        dist.init_process_group("gloo", timeout=timedelta(seconds=60))
        try:
            two_rank(args.output)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
