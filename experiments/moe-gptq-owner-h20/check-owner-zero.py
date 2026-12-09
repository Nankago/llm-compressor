from types import SimpleNamespace
import torch
import torch.distributed as dist
from compressed_tensors.distributed import init_dist
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from compressed_tensors.compressors import PackedQuantizationCompressor
from owner_candidate import ExpertOwnerGPTQ

init_dist()
rank = dist.get_rank()
device = torch.device("cuda", rank)
modifier = ExpertOwnerGPTQ(scheme="W4A16", targets="Linear")
def activation(src, expert, block):
    rows = ([5, 0], [7, 11], [0, 0])[expert][src]
    return (torch.arange(rows * 128, device=device).reshape(rows, 128) % 27 + block).to(torch.bfloat16)
for block in range(2):
    modules = [torch.nn.Linear(128, 4, bias=False, device=device, dtype=torch.bfloat16) for _ in range(3)]
    owners = {m: (i + 1) % 2 for i, m in enumerate(modules)}
    modifier._experts = modules
    modifier._pending = {m: [inp] for i, m in enumerate(modules) if (inp := activation(rank, i, block)).numel()}
    incoming = modifier._exchange(owners, rank)
    for i, module in enumerate(modules):
        if owners[module] != rank:
            continue
        remote = activation(1-rank, i, block)
        local = activation(rank, i, block)
        assert len(incoming[module]) == bool(remote.numel())
        if remote.numel():
            assert torch.equal(incoming[module][0], remote)
        h, n = modifier._accumulate_source(module, modifier._pending.get(module, ()))
        h_remote, n_remote = modifier._accumulate_source(module, incoming[module])
        expected = sum(2 * x.float().T.matmul(x.float()) for x in (local, remote))
        torch.testing.assert_close(h + h_remote, expected, rtol=1e-6, atol=0.02)
        assert int(n+n_remote) == sum(bool(x.numel()) for x in (local, remote))
        if i == 2:
            args = QuantizationArgs(num_bits=4, symmetric=True, strategy="group", group_size=128)
            module.quantization_scheme = QuantizationScheme(targets=["Linear"], weights=args)
            scale = torch.full((4,1), 0.017578125, device=device, dtype=torch.bfloat16)
            zero = torch.zeros((4,1), device=device, dtype=args.zp_dtype)
            module.register_buffer("weight_scale", scale.clone())
            module.register_buffer("weight_zero_point", zero.clone())
            module.weight_observer = SimpleNamespace(get_qparams=lambda: {"scale": scale, "zero_point": zero})
            original = module.weight.detach().clone()
            def packed(weight):
                return PackedQuantizationCompressor.compress(
                    {"weight": weight, "weight_scale": scale, "weight_zero_point": zero},
                    module.quantization_scheme)
            reference = packed(original)
            modifier._rtn_unseen(module)
            actual = packed(module.weight)
            assert all(torch.equal(actual[k], v) for k,v in reference.items())
        print(f"block={block} owner={rank} expert={i} tokens={len(local) + len(remote)}", flush=True)
    modifier._pending.clear()
dist.barrier()
dist.destroy_process_group()
