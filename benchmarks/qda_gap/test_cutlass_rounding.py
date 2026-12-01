"""Two fixed basis vectors, all 16 signed nibbles, and the real Hopper operator."""

import argparse
import json
import os
import tempfile
import unittest
from importlib.metadata import version
from pathlib import Path

import torch
from kernel_probe import apply
from qda_quant.solve.quant import fp8_scale_parts, fp8_token_parts
from row_shards import pack, unpack
from safetensors.torch import load_file
from torch.utils._python_dispatch import TorchDispatchMode
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)

COLUMNS = [7, 8]
OP = "_C.cutlass_w4a8_mm.default"


class Dispatch(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls += int(str(func) == OP)
        return func(*args, **(kwargs or {}))


class ReconstructionMismatch(AssertionError):
    pass


def compare(actual, predicted):
    if not torch.equal(actual, predicted):
        count = torch.count_nonzero(actual != predicted).item()
        raise ReconstructionMismatch(f"{count} BF16 basis outputs differ")


@torch.inference_mode()
def regression(path, wrong_scale=False):
    assert torch.cuda.get_device_capability() == (9, 0)
    tensors = load_file(path)
    stock, scale, source = (
        tensors[n] for n in ("weight_packed", "weight_scale", "source")
    )
    assert stock.dtype == torch.int32 and scale.dtype == source.dtype == torch.bfloat16
    assert tensors["weight_shape"].tolist() == [128, 256]
    shift = torch.arange(8) * 4
    codes = unpack(stock, shift)
    assert codes[0, COLUMNS].tolist() == [-3, -3]
    target = source[0, COLUMNS]
    assert target.tolist() == [-2.59375, -2.5625]
    assert torch.equal(source[:, COLUMNS], target.expand(128, 2))
    grid = torch.arange(-8, 8)
    # Each output row tests one signed code at both chosen columns. The final
    # 112 rows still contain the untouched GPTQ codes, including nibble offsets.
    sweep = codes.clone()
    sweep[:16, COLUMNS] = grid[:, None].float()
    words = pack(sweep, shift)
    assert torch.equal(unpack(words, shift), sweep)
    dispatch = Dispatch()
    records = {}
    with dispatch:
        for name, width in (("whole", 256), ("local", 128)):
            group_scales = scale[:, : width // 128].contiguous()
            basis = torch.zeros(2, width, dtype=torch.bfloat16, device="cuda")
            basis[torch.arange(2), COLUMNS] = 1
            ref_group, channel = fp8_scale_parts(group_scales.cuda())
            qx, token_scale = fp8_token_parts(basis)
            basis_codes = qx[torch.arange(2), COLUMNS, None]
            # Match the kernel epilogue: accumulator, token scale, channel scale.
            coeff = sweep[:, COLUMNS].cuda() * ref_group[:, :1]
            accum = coeff.to(torch.float8_e4m3fn).float().T * basis_codes
            expected = ((accum * token_scale) * channel.T).bfloat16()
            actual, _, kernel = apply(
                words[:, : width // 8].contiguous(),
                group_scales * (2 if wrong_scale else 1),
                basis,
                global_k=256,
            )
            assert kernel == "CutlassW4A8LinearKernel" and actual.is_cuda
            compare(actual, expected)
            seen = actual[:, :16].cpu()
            errors = (seen.float() - target[:, None]).abs()
            best = errors.argmin(dim=1)
            assert (errors == errors.amin(dim=1, keepdim=True)).sum(dim=1).tolist() == [
                1,
                1,
            ]
            # Rows 16: are genuine, unmodified words from the saved GPTQ fixture.
            assert torch.equal(actual[:, 16:].cpu(), seen[:, 5:6].expand(2, 112))
            records[name] = dict(
                best_codes=grid[best].tolist(),
                outputs_for_minus3=seen[:, 5].tolist(),
                outputs_for_minus4=seen[:, 4].tolist(),
                channels=ref_group[0].tolist(),
                channel_scale=channel[0].item(),
                outputs_checked=actual.numel(),
                kernel=kernel,
            )
    assert records["whole"]["best_codes"] == [-4, -4]
    assert records["local"]["best_codes"][1] == -3
    assert dispatch.calls == 2
    return dict(
        columns=COLUMNS,
        original=target.tolist(),
        stock_codes=[-3, -3],
        layouts=records,
        operator=OP,
        operator_calls=dispatch.calls,
    )


def run(path, wrong_scale=False):
    with tempfile.TemporaryDirectory() as d, set_current_vllm_config(VllmConfig()):
        init_distributed_environment(1, 0, f"file://{d}/init", 0)
        initialize_model_parallel()
        try:
            result = regression(path, wrong_scale)
            # Corrupt the scale passed to vLLM and keep the oracle fixed.
            with unittest.TestCase().assertRaisesRegex(
                ReconstructionMismatch, "BF16 basis outputs differ"
            ) as caught:
                regression(path, True)
            result.update(
                negative_control=str(caught.exception),
                gpu=torch.cuda.get_device_name(),
                capability=list(torch.cuda.get_device_capability()),
                cuda=torch.version.cuda,
                packages={
                    n: version(n) for n in ("torch", "vllm", "compressed-tensors")
                },
            )
            return result
        finally:
            cleanup_dist_env_and_memory()


def test_hopper_w4afp8():
    import pytest

    if not os.environ.get("W4AFP8_FIXTURE") or not torch.cuda.is_available():
        pytest.skip("Set W4AFP8_FIXTURE and expose an idle Hopper GPU")
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Hopper required")
    run(Path(os.environ["W4AFP8_FIXTURE"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--wrong-scale",
        action="store_true",
        help="Inject an error in the primary comparison; expect failure.",
    )
    args = p.parse_args()
    record = json.dumps(run(args.fixture, args.wrong_scale), indent=2)
    print(record)
    if args.out:
        args.out.write_text(record + "\n")
