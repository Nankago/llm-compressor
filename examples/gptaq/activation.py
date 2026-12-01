"""Dynamic INT8 input simulation for the dense Qwen3 study."""

import torch

RULE = "symmetric-int8-token-absmax-v1"
READERS = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)


def fake_int8(x):
    """Quantize independently per token, then return the dequantized input."""
    value = x.float()
    peak = value.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak > 0, peak / 127, 1.0)
    code = (value / scale).round().clamp(-127, 127)
    return (code * scale).to(x.dtype)


def quantize_input(module, args):
    return (fake_int8(args[0]), *args[1:])


def add_input_hooks(block, stack=None):
    for group in READERS:
        for name in group:
            handle = block.get_submodule(name).register_forward_pre_hook(quantize_input)
            if stack is not None:
                stack.callback(handle.remove)
