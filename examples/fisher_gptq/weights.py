"""QDA Fisher-trace defaults and LLMC's dense-linear Hessian convention."""

import hashlib

import torch

from llmcompressor.modifiers.gptq.helpers import accumulate_hessian


def forward_mean(scores, width=16):
    prefix = torch.nn.functional.pad(scores.double().cumsum(-1), (1, 0))
    t = torch.arange(scores.shape[-1], device=scores.device)
    high = (t + width).clamp_max(scores.shape[-1])
    return ((prefix[..., high] - prefix[..., t]) / (high - t)).float()


@torch.no_grad()
def fisher(model, batches):
    values = []
    for ids in batches:
        p = model(input_ids=ids, use_cache=False).logits.float().softmax(-1)
        values.append(forward_mean(1.0 - p.square().sum(-1)))
    scores = torch.cat(values)
    mean = scores.mean()
    if not torch.isfinite(scores).all() or mean <= 0:
        raise ValueError("Invalid teacher scores")
    return 0.25 + 0.75 * scores / mean


def permutation(n):
    if n < 2:
        raise ValueError("A derangement needs two or more rows")
    rng = torch.Generator().manual_seed(20261201)
    while True:
        idx = torch.randperm(n, generator=rng)
        if (idx != torch.arange(n)).all():
            return idx


def tensor_hash(tensor):
    buf = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(buf).hexdigest()


def gram(chunks, module, weights=None):
    """Address rows by the physical batch slice in the fixed calibration panel."""
    h = torch.zeros(chunks[0].shape[-1], chunks[0].shape[-1], device=chunks[0].device)
    count = torch.zeros((), dtype=torch.int64, device=h.device)
    start = 0
    for x in chunks:
        end = start + x.shape[0]
        if weights is not None:
            w = weights[start:end]
            if w.shape != x.shape[:-1]:
                raise ValueError("Token and calibration batch dimensions differ")
            x = x.float() * w.sqrt().unsqueeze(-1)
        accumulate_hessian(x, module, h, count)
        start = end
    if weights is not None and start != len(weights):
        raise ValueError("Unused Fisher rows")
    return h / count, count
