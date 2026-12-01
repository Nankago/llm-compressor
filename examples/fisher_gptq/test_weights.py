import math
from types import SimpleNamespace

import pytest
import torch
from weights import fisher, forward_mean, gram, permutation


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gram(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an available CUDA device")
    torch.set_float32_matmul_precision("highest")
    x = torch.tensor(
        [
            [[1.0, 2.0], [2.0, 0.0]],
            [[3.0, -1.0], [0.0, 4.0]],
            [[0.5, -1.0], [1.5, 2.0]],
        ],
        device=device,
        dtype=torch.bfloat16,
    )
    w = torch.tensor([[0.25, 0.75], [1.0, 2.0], [1.25, 0.75]], device=device)
    module = torch.nn.Linear(2, 3)
    old, n = gram(x.split(2), module)
    unit, m = gram(x.split(2), module, torch.ones_like(w))
    assert n.item() == m.item() == 3
    assert torch.equal(old, unit)
    got, _ = gram(x.split(2), module, w)
    expected = (
        sum(
            2 * w[i, j] * torch.outer(x[i, j].double(), x[i, j].double())
            for i in range(3)
            for j in range(2)
        )
        / 3
    )
    torch.testing.assert_close(got.double(), expected, atol=2e-6, rtol=1e-6)
    with pytest.raises(ValueError):
        gram(x.split(2), module, w[:-1])


def test_qda_window_and_normalization():
    logits = torch.tensor(
        [
            [[0.0, math.log(3.0)], [0.0, 0.0], [0.0, math.log(2.0)]],
            [[0.0, 0.0], [0.0, math.log(4.0)], [0.0, 0.0]],
        ]
    )

    def model(input_ids, use_cache):
        return SimpleNamespace(logits=logits[input_ids[:, 0]])

    weights = fisher(model, [torch.tensor([[0]]), torch.tensor([[1]])])
    rows = [[3 / 8, 1 / 2, 4 / 9], [1 / 2, 8 / 25, 1 / 2]]
    means = torch.tensor(
        [[sum(row[t:]) / len(row[t:]) for t in range(3)] for row in rows]
    )
    torch.testing.assert_close(weights, 0.25 + 0.75 * means / means.mean())
    x = torch.arange(42).reshape(2, 21).float()
    for i in range(21):
        assert torch.equal(forward_mean(x)[:, i], x[:, i : i + 16].mean(1))


def test_sequence_permutation():
    w = torch.arange(32).reshape(8, 4)
    idx = permutation(8)
    assert torch.equal(idx, permutation(8)) and (idx != torch.arange(8)).all()
    assert torch.equal(w[idx].sort(0).values, w.sort(0).values)
