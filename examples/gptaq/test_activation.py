import contextlib

import pytest
import torch
from activation import READERS, add_input_hooks, fake_int8
from build import run_layer, stats
from refit import refit
from transformers import Qwen3Config, Qwen3ForCausalLM


def test_int8_grid_per_token():
    x = torch.tensor([[0, 0, 0], [127, 2.5, -127], [12.7, 0.73, -6.2]])
    want = torch.tensor([[0, 0, 0], [127, 2, -127], [12.7, 0.7, -6.2]])
    torch.testing.assert_close(fake_int8(x), want)
    torch.testing.assert_close(fake_int8(x[:1]), fake_int8(x)[0:1])
    assert fake_int8(x.bfloat16()).dtype == torch.bfloat16


@torch.inference_mode()
def test_aligned_inputs_and_quantized_prefix():
    torch.manual_seed(42)
    config = Qwen3Config(
        vocab_size=80,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).eval().bfloat16()
    ids = torch.arange(24).reshape(3, 8)
    hidden = model.model.embed_tokens(ids)
    clean, student = hidden, hidden
    with contextlib.ExitStack() as scope:
        for block in model.model.layers:
            teacher, gold = run_layer(block, clean, model, 2, True)
            result, inputs = run_layer(block, student, model, 2, True, True)
            if clean is hidden:
                for x, y in zip(
                    inputs["self_attn.q_proj"], gold["self_attn.q_proj"], strict=True
                ):
                    assert torch.equal(x, fake_int8(y))
                    assert not torch.equal(x, y)
            for group in READERS:
                x = inputs[group[0]]
                h, cross = stats(x, x)
                w = block.get_submodule(group[0]).weight
                assert torch.equal(refit(w, h, cross), w)
                with pytest.raises(ValueError, match="positions"):
                    stats(x, list(reversed(x)))
            assert not torch.equal(result, teacher)
            clean, student = teacher, result
            add_input_hooks(block, scope)
            assert all(
                len(block.get_submodule(n)._forward_pre_hooks) == 1
                for group in READERS
                for n in group
            )
        # Score-time hooks and chunked calibration hooks produce the same stream.
        expected = model.model(input_ids=ids, use_cache=False).last_hidden_state
        torch.testing.assert_close(
            model.model.norm(student), expected, atol=0.032, rtol=0.02
        )
    assert all(not m._forward_pre_hooks for m in model.modules())
