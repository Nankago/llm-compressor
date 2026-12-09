
import torch
import torch.distributed as dist
from compressed_tensors.distributed import init_dist
from compressed_tensors.offload.cache.dist_batch import batch_offload_sync
from compressed_tensors.offload.cache.dist_cpu import SharedCPUWriteback
from compressed_tensors.offload.module import (
    offload_module,
    subgraph_offload_modules,
    subgraph_onload_modules,
)


def make_model(device):
    model = torch.nn.Module()
    model.first = torch.nn.Module()
    model.second = torch.nn.Module()
    model.first.weight = torch.nn.Parameter(
        torch.arange(24, dtype=torch.bfloat16).reshape(3, 8).clone()
    )
    alias = torch.arange(16, dtype=torch.bfloat16).reshape(2, 8)
    model.first.register_buffer("alias", alias)
    model.second.register_buffer("alias", alias)
    model.second.register_buffer("dynamic", torch.arange(8, dtype=torch.bfloat16))
    model.second.register_buffer("layout", torch.ones(3, 4, dtype=torch.bfloat16))
    model.second.register_buffer("empty", torch.empty(0))
    model.second.register_buffer("still_cpu", torch.arange(4))
    with batch_offload_sync() as batch:
        for name, module in model.named_children():
            batch.module_name = name
            offload_module(module, onload_device=device, offload_device="cpu")
    return model


def run(device, rank, direct):
    model = make_model(device)
    modules = dict(model.named_children())
    slots = SharedCPUWriteback(model).capture(modules) if direct else {}
    if direct and rank == 0:
        assert ("first", "weight") in slots
        assert all(key[1] not in ("alias", "empty") for key in slots)

    old_storage = slots["first", "weight"].untyped_storage()._cdata if slots else None
    with torch.no_grad():
        restore = subgraph_onload_modules(modules)
        model.first.weight.add_(4 + rank)
        model.first.alias = model.first.alias + 2 + rank
        model.second.alias = model.second.alias + 3 + rank
        model.second.dynamic = torch.arange(24, device=device, dtype=torch.float32) + rank
        model.second.layout = (
            (torch.arange(12, device=device, dtype=torch.bfloat16) + rank)
            .reshape(4, 3)
            .t()
        )
        assert not model.second.layout.is_contiguous()
        model.second.still_cpu = torch.arange(4) + rank
        if direct:
            subgraph_offload_modules(modules, restore, shared_cpu_slots=slots)
        else:
            with batch_offload_sync() as batch:
                for name, module in modules.items():
                    batch.module_name = name
                    offload_module(module, **restore[name])

    out = {}
    for name, module in modules.items():
        for cache in (module._parameters, module._buffers):
            for key, value in cache.offloaded_values.items():
                if old_storage is not None and (name, key) == ("first", "weight"):
                    assert value.untyped_storage()._cdata == old_storage
                out[name, key] = (
                    value.detach().clone(),
                    type(value),
                    value.requires_grad,
                    value.stride(),
                )
    return out


if __name__ == "__main__":
    init_dist()
    rank = dist.get_rank()
    device = torch.device("cuda", rank)
    reference, actual = run(device, rank, False), run(device, rank, True)
    assert reference.keys() == actual.keys()
    for key, value in reference.items():
        result = actual[key]
        assert result[0].dtype == value[0].dtype and torch.equal(result[0], value[0]), key
        assert result[1:] == value[1:], key
    assert actual["first", "weight"][0][0, 0] == 4
    assert actual["second", "dynamic"][0].shape == (24,)
    print(f"rank {rank}: reused storage identity and batched fallback outputs verified", flush=True)
    dist.barrier()
    dist.destroy_process_group()
