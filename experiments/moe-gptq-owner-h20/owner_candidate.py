import os
import re
import torch
import torch.distributed as dist
from pydantic import PrivateAttr
from owner_audit import AuditGPTQ
from llmcompressor.modifiers.gptq.base import _GPTQ_Q_PARAMS, get_current_loss_mask, greedy_bin_packing
from llmcompressor.modifiers.gptq.helpers import accumulate_hessian, make_empty_hessian, update_batch_qparams
from llmcompressor.utils.dist import broadcast_qparams_and_cleanup
from compressed_tensors.quantization.lifecycle.forward import fake_quantize

EXPERT = re.compile(r"(?:^|\.)experts\.(\d+)\.")

class ExpertOwnerGPTQ(AuditGPTQ):
    _pending: dict = PrivateAttr(default_factory=dict)
    _experts: list = PrivateAttr(default_factory=list)

    def calibrate_module(self, module, args, output):
        if EXPERT.search(self._module_names[module]) is None:
            return super().calibrate_module(module, args, output)
        inp = args[0].detach()
        if inp.ndim != 2 or inp.dtype != torch.bfloat16 or not inp.is_contiguous():
            raise ValueError(f"Expected contiguous two-dimensional BF16 expert inputs, got {inp.shape}/{inp.dtype}")
        if get_current_loss_mask() is not None:
            raise ValueError("This experiment requires unmasked expert inputs")
        if inp.shape[0]:
            self._pending.setdefault(module, []).append(inp)
            if os.environ.get("LLMC_OWNER_AUDIT"):
                name = self._module_names[module]
                self._local_tokens[name] = self._local_tokens.get(name, 0) + inp.shape[0]

    def on_sequential_epoch_end(self, state, event, modules, **kwargs):
        self._experts = sorted(
            (m for m in modules.values() if self._is_calibrated(m) and EXPERT.search(self._module_names[m])),
            key=self._module_names.__getitem__,
        )
        return super().on_sequential_epoch_end(state, event, modules, **kwargs)

    def _exchange(self, owners, rank):
        peer = 1 - rank
        device = torch.device("cuda", torch.cuda.current_device())
        slots = torch.tensor(max((len(v) for v in self._pending.values()), default=0), device=device)
        dist.all_reduce(slots, op=dist.ReduceOp.MAX)
        nslots = int(slots.item())
        if not nslots:
            return {}
        # Keep one payload entry per distinct activation storage view.
        ids, payload = {}, []
        layout = [[(-1, 0)] * nslots for _ in self._experts]
        for index, module in enumerate(self._experts):
            if owners[module] != peer:
                continue
            for batch, inp in enumerate(self._pending.get(module, ())):
                key = (inp.data_ptr(), tuple(inp.shape), tuple(inp.stride()))
                if key not in ids:
                    ids[key] = len(payload)
                    payload.append(inp.flatten())
                layout[index][batch] = (ids[key], inp.shape[0])
        metadata = torch.tensor(layout, dtype=torch.int64, device=device)
        rank_metadata = [torch.empty_like(metadata) for _ in range(2)]
        dist.all_gather(rank_metadata, metadata)
        incoming = rank_metadata[peer].tolist()
        shapes = {}
        for index, module in enumerate(self._experts):
            width = module.weight.shape[1]
            for alias, rows in incoming[index]:
                if alias < 0:
                    continue
                if owners[module] != rank:
                    raise ValueError("Received payload for a non-local expert")
                if shapes.setdefault(alias, (rows, width)) != (rows, width):
                    raise ValueError("Activation alias has conflicting shapes")
        send = torch.cat(payload) if payload else torch.empty(0, dtype=torch.bfloat16, device=device)
        remote = torch.empty(sum(rows * width for rows, width in shapes.values()),
                             dtype=torch.bfloat16, device=device)
        send_sizes, recv_sizes = [0, 0], [0, 0]
        send_sizes[peer], recv_sizes[peer] = send.numel(), remote.numel()
        dist.all_to_all_single(remote, send, output_split_sizes=recv_sizes, input_split_sizes=send_sizes)
        unpacked = {}
        offset = 0
        for alias in range(len(shapes)):
            rows, width = shapes[alias]
            unpacked[alias] = remote.narrow(0, offset, rows * width).reshape(rows, width)
            offset += rows * width
        return {
            module: [unpacked[alias] for alias, _ in incoming[index] if alias >= 0]
            for index, module in enumerate(self._experts) if owners[module] == rank
        }

    def _accumulate_source(self, module, batches):
        hessian = make_empty_hessian(module)
        count = torch.zeros((), device=hessian.device)
        for inp in batches:
            hessian, count = accumulate_hessian(inp, module, hessian, count)
        return hessian, count

    def _rtn_unseen(self, module):
        params = module.weight_observer.get_qparams()
        scale, zero = params["scale"], params["zero_point"]
        args = module.quantization_scheme.weights
        weights = fake_quantize(module.weight, scale, zero, args)
        update_batch_qparams([module], weights[None], scale[None], zero[None], None, args)

    def compress_modules(self):
        if dist.get_world_size() != 2:
            raise ValueError("The experiment requires two NCCL ranks")
        if not self._experts:
            if self._pending:
                raise ValueError("Buffered experts are outside the active subgraph")
            return super().compress_modules()
        rank = dist.get_rank()
        shared, assignments, shared_owners = greedy_bin_packing(
            list(self._hessians), 2, item_weight_fn=lambda m: self._hessians[m].shape[0])
        if shared:
            self._reduce_hessian_to_target_rank(shared, shared_owners)
        owners = {m: int(EXPERT.search(self._module_names[m])[1]) % 2 for m in self._experts}
        if self._pending.keys() - owners.keys():
            raise ValueError("Buffered experts are outside the active subgraph")
        incoming = self._exchange(owners, rank)
        observed = []
        for module in self._experts:
            if owners[module] != rank:
                continue
            local = self._pending.get(module, ())
            remote = incoming.get(module, ())
            if not local and not remote:
                self._rtn_unseen(module)
                if os.environ.get("LLMC_OWNER_AUDIT"):
                    self._snapshots[self._module_names[module]] = {"samples": 0, "sha256": None}
                continue
            # Preserve stock DDP's summation order within each source rank.
            h, n = self._accumulate_source(module, local)
            if remote:
                remote_h, remote_n = self._accumulate_source(module, remote)
                h.add_(remote_h)
                n.add_(remote_n)
            self._hessians[module] = h
            self._num_samples[module] = n
            observed.append(module)
        self._pending.clear()
        self._snapshot(observed, owners)
        self.compress_module_list(assignments[rank] + observed)
        broadcast_qparams_and_cleanup(shared + self._experts, shared_owners | owners, _GPTQ_Q_PARAMS)
        self._experts = []
