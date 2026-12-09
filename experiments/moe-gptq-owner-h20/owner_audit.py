import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from pydantic import PrivateAttr
from llmcompressor.modifiers.gptq import GPTQModifier

class AuditGPTQ(GPTQModifier):
    _local_tokens: dict = PrivateAttr(default_factory=dict)
    _snapshots: dict = PrivateAttr(default_factory=dict)

    def calibrate_module(self, module, args, output):
        if os.environ.get("LLMC_OWNER_AUDIT"):
            name = self._module_names[module]
            inp = args[0]
            self._local_tokens[name] = self._local_tokens.get(name, 0) + inp.numel() // inp.shape[-1]
        return super().calibrate_module(module, args, output)

    def _snapshot(self, modules, owners):
        if not os.environ.get("LLMC_OWNER_AUDIT"):
            return
        for module in modules:
            if owners[module] != dist.get_rank():
                continue
            hessian = self._hessians[module].detach().cpu().contiguous()
            self._snapshots[self._module_names[module]] = {
                "samples": int(self._num_samples[module].item()),
                "sha256": hashlib.sha256(memoryview(hessian.numpy())).hexdigest(),
            }

    def _reduce_hessian_to_target_rank(self, modules, owners):
        result = super()._reduce_hessian_to_target_rank(modules, owners)
        self._snapshot(modules, owners)
        return result

    def on_finalize(self, state, **kwargs):
        result = super().on_finalize(state, **kwargs)
        if target := os.environ.get("LLMC_OWNER_AUDIT"):
            output = Path(target) / f"rank-{dist.get_rank()}-owner-audit.json"
            output.write_text(json.dumps({"local_tokens": self._local_tokens,
                                          "stats": self._snapshots}, sort_keys=True) + chr(10))
        return result
