"""Measure LLMC without modifying its checkout or synchronizing individual hooks."""
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps
from time import perf_counter
from unittest.mock import patch

import torch


class Measurements:
    def __init__(self, gram_stride):
        self.gram_stride = gram_stride
        self.stages = {}
        self.calls = Counter()
        self.host_seconds = defaultdict(float)
        self.events = defaultdict(list)
        self.max_boundary_allocated = Counter()
        self.expert_rows = Counter()
        self.rtn = []
        self.write_calls = Counter()
        self.write_bytes = Counter()
        self.write_host_seconds = defaultdict(float)

    @contextmanager
    def stage(self, name):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        yield
        torch.cuda.synchronize()
        self.stages[name] = {
            "wall_seconds": perf_counter() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "ending_allocated_bytes": torch.cuda.memory_allocated(),
        }
        print(name, self.stages[name], flush=True)

    def wrap(self, original, label, stride=1):
        @wraps(original)
        def wrapped(*args, **kwargs):
            name = label(*args, **kwargs) if callable(label) else label
            n = self.calls[name]
            self.calls[name] += 1
            sampled = n % stride == 0
            if sampled:
                before = torch.cuda.Event(enable_timing=True)
                after = torch.cuda.Event(enable_timing=True)
                before.record()
            start = perf_counter()
            result = original(*args, **kwargs)
            self.host_seconds[name] += perf_counter() - start
            if sampled:
                after.record()
                self.events[name].append((before, after))
                self.max_boundary_allocated[name] = max(
                    self.max_boundary_allocated[name], torch.cuda.memory_allocated()
                )
            return result
        return wrapped

    @contextmanager
    def install(self):
        import llmcompressor.modeling.moe.linear_experts as experts
        import llmcompressor.modifiers.gptq.base as gptq
        import llmcompressor.modifiers.gptq.gptq_quantize as solver
        import llmcompressor.modifiers.gptq.helpers as helpers
        from llmcompressor.modifiers.utils.hooks import HooksMixin
        from llmcompressor.pipelines.sequential import pipeline
        from llmcompressor.pipelines.sequential.helpers import Subgraph
        from llmcompressor.pipelines.sequential.restructure import RestructureHandler

        original_hook = gptq.GPTQModifier.calibrate_module
        original_finalize = gptq.GPTQModifier._log_rtn_fallback_summary
        original_write = helpers.update_offload_parameter

        @wraps(original_write)
        def record_write(module, name, data):
            parameters = module._parameters
            offloaded = getattr(parameters, "offloaded_values", None)
            destination = offloaded.get(name) if offloaded is not None else parameters.get(name)
            if destination is None:
                destination = module._buffers.get(name)
            where = destination.device.type if destination is not None else "unknown"
            key = f"{name}:{data.device.type}->{where}"
            start = perf_counter()
            result = original_write(module, name, data)
            self.write_host_seconds[key] += perf_counter() - start
            self.write_calls[key] += 1
            self.write_bytes[key] += data.numel() * data.element_size()
            return result

        @wraps(original_hook)
        def observe(modifier, module, args, output):
            name = modifier._module_names[module]
            if ".experts." in name:
                x = args[0]
                self.expert_rows[name] += x.numel() // x.shape[-1]
            return original_hook(modifier, module, args, output)

        @wraps(original_finalize)
        def fallback(modifier):
            self.rtn.extend(modifier._rtn_fallback_module_names)
            return original_finalize(modifier)

        with ExitStack() as stack:
            stack.enter_context(patch.object(helpers, "update_offload_parameter", record_write))
            stack.enter_context(patch.object(gptq.GPTQModifier, "calibrate_module", observe))
            stack.enter_context(patch.object(gptq.GPTQModifier, "_log_rtn_fallback_summary", fallback))
            for module, name, label, stride in (
                (gptq, "accumulate_hessian",
                 lambda inp, *args, **kwargs: f"gram_hessian/input_width_{inp.shape[-1]}",
                 self.gram_stride),
                (pipeline, "trace_graph", "trace_graph", 1),
                (pipeline, "onload_and_restructure_modules", "layer_onload_and_restructure", 1),
                (pipeline, "subgraph_offload_modules", "layer_offload", 1),
                (RestructureHandler, "restore_modules", "layer_restore", 1),
                (gptq, "prepare_batch", "prepare_solver_batch", 1),
                (gptq, "quantize_weight", "solve", 1),
                (solver, "factorize_hessian", "factorization_inclusive", 1),
                (gptq, "update_batch_qparams", "writeback", 1),
                (experts, "_group_tokens_by_expert",
                 lambda *args, **kwargs: (
                     "routing_group_and_count/propagate" if HooksMixin._HOOKS_DISABLED
                     else "routing_group_and_count/calibration"
                 ), 1),
                (Subgraph, "forward",
                 lambda *args, **kwargs: (
                     "propagate" if HooksMixin._HOOKS_DISABLED else "calibration_forward_inclusive"
                 ), 1),
            ):
                stack.enter_context(patch.object(module, name, self.wrap(getattr(module, name), label, stride)))
            yield

    def report(self):
        torch.cuda.synchronize()
        return {
            "stages": self.stages,
            "intervals": {
                key: {
                    "calls": count,
                    "samples": len(self.events[key]),
                    "host_inclusive_seconds": self.host_seconds[key],
                    "sampled_stream_seconds": sum(a.elapsed_time(b) for a, b in self.events[key]) / 1000,
                    "sample_max_end_allocated_bytes": self.max_boundary_allocated[key],
                }
                for key, count in self.calls.items()
            },
            "expert_projection_rows": dict(sorted(self.expert_rows.items())),
            "rtn_fallback_modules": self.rtn,
            "writeback_by_parameter_and_device": {
                key: {
                    "calls": count, "payload_bytes": self.write_bytes[key],
                    "host_seconds": self.write_host_seconds[key],
                }
                for key, count in self.write_calls.items()
            },
        }
