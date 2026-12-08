"""Single-GPU routed GPTQ regression with a never-routed linear expert."""
import argparse
import json

import torch
from torch import nn
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32, unpack_from_int32
from compressed_tensors.quantization.lifecycle.forward import dequantize, fake_quantize, quantize

import llmcompressor
from llmcompressor.core import State
from llmcompressor.modifiers.gptq import GPTQModifier


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList([nn.Linear(128, 128, bias=False) for _ in range(3)])

    def forward(self, x, routed):
        return self.experts[routed](x)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect", choices=("base", "fixed"), required=True)
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1
    torch.manual_seed(0)
    model = Experts().cuda()
    before = model.experts[2].weight.detach().clone()
    modifier = GPTQModifier(targets=["Linear"], scheme="W4A16", block_size=128)
    state = State(model=model)
    modifier.on_initialize(state)
    modifier.on_calibration_start(state, None)
    for _ in range(4):
        sample = torch.randn(2, 16, 128, device="cuda")
        model(sample, 0)
        model(sample, 1)
    modules = {name: item for name, item in model.named_modules() if isinstance(item, nn.Linear)}
    observed_before_solve = sorted(modifier._module_names[m] for m in modifier._num_samples)
    assert observed_before_solve == ["experts.0", "experts.1"]
    modifier.on_sequential_epoch_end(state, None, modules)
    unrouted = model.experts[2]
    scale = unrouted.weight_scale
    strictly_positive_scales = bool(torch.isfinite(scale).all() and (scale > 0).all())
    named_gptq_rtn = list(modifier._rtn_fallback_module_names)
    unobserved = getattr(modifier, "_unobserved_module_names", [])
    observed_scheme = unrouted.quantization_scheme.weights
    ints = quantize(unrouted.weight, scale, unrouted.weight_zero_point,
                    args=observed_scheme, dtype=torch.int8)
    packed = pack_to_int32(ints, observed_scheme.num_bits)
    decoded = dequantize(
        unpack_from_int32(packed, observed_scheme.num_bits, before.shape),
        scale, args=observed_scheme, dtype=before.dtype,
    )
    expected = None
    if strictly_positive_scales:
        expected = fake_quantize(
            before, scale, unrouted.weight_zero_point, unrouted.quantization_scheme.weights,
        )
    same_as_rtn = bool(expected is not None and torch.allclose(decoded, expected, rtol=0, atol=1e-7))
    print(json.dumps({
        "llmcompressor_path": llmcompressor.__file__,
        "observed_before_solve": observed_before_solve,
        "unobserved_queued_as_rtn": unobserved,
        "zero_hit_positive_scales": strictly_positive_scales,
        "zero_hit_scale_min": float(scale.min()),
        "zero_hit_weight_equals_rtn": same_as_rtn,
        "zero_hit_nonzero_weights": int((decoded != 0).sum()),
        "hessian_inversion_fallbacks": named_gptq_rtn,
    }, indent=2))
    if args.expect == "base":
        assert not unobserved and int((decoded != 0).sum()) == 0
    else:
        assert unobserved == ["experts.2"]
        assert strictly_positive_scales and same_as_rtn
        assert not named_gptq_rtn


if __name__ == "__main__":
    main()
