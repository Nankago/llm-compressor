"""Validate expert-owned GPTQ statistics through OneShot on a tiny routed MoE.

CPU integration prototype. Experts remain replicated for the forward pass.
Only the designated owner accumulates each expert's Hessian and solves GPTQ.
"""

import argparse
import json
import tempfile
from collections import defaultdict
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from compressed_tensors.compressors import PackedQuantizationCompressor
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme, fake_quantize
from datasets import Dataset
from pydantic import PrivateAttr
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, PreTrainedModel, PreTrainedTokenizerFast

from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.gptq.base import _GPTQ_Q_PARAMS
from llmcompressor.modifiers.gptq.helpers import update_batch_qparams
from llmcompressor.utils.dist import broadcast_qparams_and_cleanup

WIDTH = 32
SEQUENCES = 8
TOKENS = 48
SCHEME = QuantizationScheme(
    targets=["Linear"],
    weights=QuantizationArgs(
        num_bits=4, type="int", strategy="group", group_size=16,
        symmetric=True, observer="memoryless_minmax",
    ),
)


class TinyMoE(PreTrainedModel):
    config_class = LlamaConfig

    def __init__(self, config):
        super().__init__(config)
        self.embed = torch.nn.Embedding(config.vocab_size, WIDTH)
        self.shared = torch.nn.Linear(WIDTH, WIDTH, bias=False)
        self.experts = torch.nn.ModuleList(
            torch.nn.Linear(WIDTH, WIDTH, bias=False) for _ in range(3)
        )
        self.calibration_samples = []
        self.post_init()

    def forward(self, input_ids, attention_mask):
        self.sample = int(input_ids[0, 0]) - 1
        self.calibration_samples.append(self.sample)
        hidden = self.shared(self.embed(input_ids))
        # Expert 0 receives only samples in the first partition, assigned to
        # rank 0. Expert 2 receives no tokens on either rank.
        route = ((input_ids % 3 != 0) | (self.sample >= SEQUENCES // 2)).long()
        output = torch.zeros_like(hidden)
        for index, expert in enumerate(self.experts):
            chosen = (route == index) & attention_mask.bool()
            if chosen.any():
                output[chosen] = expert(hidden[chosen])
        return output


class OwnershipGPTQ(GPTQModifier):
    _model: TinyMoE = PrivateAttr()
    _pending: dict = PrivateAttr(default_factory=lambda: defaultdict(list))
    _tokens: dict = PrivateAttr(default_factory=lambda: defaultdict(int))
    _stats: dict = PrivateAttr(default_factory=dict)
    _rtn: dict = PrivateAttr(default_factory=dict)
    _owner: dict = PrivateAttr(default_factory=dict)

    def on_initialize(self, state, **kwargs):
        self._model = state.model
        return super().on_initialize(state, **kwargs)

    def calibrate_module(self, module, args, output):
        self._tokens[module] += args[0].numel() // WIDTH
        if dist.is_initialized() and module in self._model.experts:
            self._pending[module].append((self._model.sample, args[0].detach().clone()))
        else:
            super().calibrate_module(module, args, output)

    def compress_modules(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        shared = self._model.shared
        self._owner = {shared: 0}
        # Choose owners independent of local hits. Expert 0's owner has no
        # local hits and must receive all of its activations from rank 0.
        self._owner.update(
            (expert, (index + 1) % world)
            for index, expert in enumerate(self._model.experts)
        )

        if world > 1:
            for tensor in (self._hessians[shared], self._num_samples[shared]):
                dist.reduce(tensor, dst=0)
            count = torch.tensor(self._tokens[shared], dtype=torch.long)
            dist.reduce(count, dst=0)
            self._tokens[shared] = int(count)
            for expert in self._model.experts:
                owner = self._owner[expert]
                gathered = [None] * world if rank == owner else None
                dist.gather_object(self._pending.pop(expert, []), gathered, dst=owner)
                if rank == owner:
                    batches = sorted(
                        (batch for shard in gathered for batch in shard),
                        key=lambda batch: batch[0],
                    )
                    self._tokens[expert] = sum(len(values) for _, values in batches)
                    for _, values in batches:
                        super().calibrate_module(expert, (values,), None)
            if rank != 0:
                self._hessians.pop(shared)
                self._num_samples.pop(shared)

        seen = []
        for module, owner in self._owner.items():
            if owner != rank:
                continue
            name = self._module_names[module]
            if module in self._num_samples:
                self._stats[name + ".hessian"] = self._hessians[module].clone()
                self._stats[name + ".samples"] = self._num_samples[module].clone()
                seen.append(module)
            else:
                self._stats[name + ".hessian"] = torch.zeros(WIDTH, WIDTH)
                self._stats[name + ".samples"] = torch.tensor(0.0)
                self.quantize_unseen_with_rtn(module, name)
            self._stats[name + ".tokens"] = torch.tensor(self._tokens[module])
        self.compress_module_list(seen)
        if world > 1:
            broadcast_qparams_and_cleanup(
                list(self._owner), self._owner, _GPTQ_Q_PARAMS, skip_cpu=False,
            )

    def quantize_unseen_with_rtn(self, module, name):
        params = module.weight_observer.get_qparams()
        scale, zero = params["scale"], params["zero_point"]
        args = module.quantization_scheme.weights
        original = module.weight.detach().clone()
        quantized = fake_quantize(original, scale, zero, args)
        self._rtn = PackedQuantizationCompressor.compress(
            {"weight": original, "weight_scale": scale, "weight_zero_point": zero},
            module.quantization_scheme,
        )
        self._rtn = {f"{name}.{key}": value for key, value in self._rtn.items()}
        update_batch_qparams([module], quantized[None], scale[None], zero[None], None, args)


def run(output, rank):
    torch.manual_seed(42)
    config = LlamaConfig(
        vocab_size=256, hidden_size=WIDTH, num_attention_heads=4, tie_word_embeddings=False,
    )
    config_dir = output / f"input-config-{rank}"
    config.save_pretrained(config_dir)
    config.name_or_path = str(config_dir.resolve())
    model = TinyMoE(config).eval()
    tokens = torch.randint(10, 256, (SEQUENCES, TOKENS))
    tokens[:, 0] = torch.arange(1, SEQUENCES + 1)
    dataset = Dataset.from_dict({
        "input_ids": tokens.tolist(), "attention_mask": torch.ones_like(tokens).tolist(),
    })
    # Pin each rank's rows explicitly. The sampler in the tested snapshot can
    # return shard-relative indices to a loader that still owns the full dataset
    # (vllm-project/llm-compressor#3413).
    samples = list(range(SEQUENCES))
    if dist.is_initialized():
        per_rank = SEQUENCES // dist.get_world_size()
        samples = samples[rank * per_rank : (rank + 1) * per_rank]
        dataset = dataset.select(samples)
    processor = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1}, unk_token="[UNK]")),
        pad_token="[PAD]", unk_token="[UNK]",
    )
    modifier = OwnershipGPTQ(config_groups={"weights": SCHEME}, block_size=16)
    # LLMC auto-selects MPS on macOS and rejects distributed MPS execution.
    # Keep both arms on the same CPU path, including on accelerator hosts.
    with (
        patch.object(torch.mps, "is_available", return_value=False),
        patch.object(torch.accelerator, "is_available", return_value=False),
    ):
        oneshot(
            model=model, processor=processor, recipe=modifier, dataset=dataset,
            output_dir=str(output / "export"), pipeline="basic",
            num_calibration_samples=len(samples), max_seq_length=TOKENS,
            batch_size=1, shuffle_calibration_samples=False, tie_word_embeddings=False,
            moe_calibrate_all_experts=False,
        )
    assert model.calibration_samples == samples, model.calibration_samples
    (output / f"samples-{rank}.json").write_text(json.dumps(model.calibration_samples))
    save_file(modifier._stats, output / f"stats-{rank}.safetensors")
    save_file({key: tensor.detach().contiguous() for key, tensor in model.state_dict().items()},
              output / f"state-{rank}.safetensors")
    if modifier._rtn:
        save_file(modifier._rtn, output / "rtn.safetensors")


def verify(reference, candidate):
    rank_samples = [json.loads((candidate / f"samples-{rank}.json").read_text()) for rank in (0, 1)]
    assert sum(rank_samples, []) == json.loads((reference / "samples-0.json").read_text())
    expected = load_file(reference / "stats-0.safetensors")
    left = load_file(candidate / "stats-0.safetensors")
    right = load_file(candidate / "stats-1.safetensors")
    assert left.keys().isdisjoint(right)
    actual = left | right
    assert expected.keys() == actual.keys()
    errors = {}
    for key, value in actual.items():
        tolerance = {"rtol": 1e-6, "atol": 1e-6} if key.endswith(".hessian") else {"rtol": 0, "atol": 0}
        torch.testing.assert_close(value, expected[key], **tolerance, msg=key)
        if key.endswith(".hessian"):
            errors[key] = (value - expected[key]).abs().max().item()

    assert "experts.0.tokens" in right and right["experts.0.tokens"] > 0
    assert "experts.2.tokens" in right and right["experts.2.tokens"] == 0
    assert sum(int(actual[f"experts.{index}.tokens"]) for index in range(3)) == SEQUENCES * TOKENS
    exports = [load_file(root / "export/model.safetensors") for root in (reference, candidate)]
    tensors_equal(*exports)
    reference_state = load_file(reference / "state-0.safetensors")
    for rank in (0, 1):
        tensors_equal(reference_state, load_file(candidate / f"state-{rank}.safetensors"))

    rtn = load_file(reference / "rtn.safetensors")
    assert torch.count_nonzero(exports[1]["experts.2.weight_packed"]) > 0
    exported_expert = {key: value for key, value in exports[1].items()
                       if key.startswith("experts.2.")}
    assert {"experts.2.weight_packed", "experts.2.weight_scale"} <= exported_expert.keys()
    tensors_equal({key: rtn[key] for key in exported_expert}, exported_expert)
    report = {
        "passed": True,
        "versions": {package: version(package) for package in
                     ("torch", "transformers", "compressed-tensors", "datasets")},
        "rank_samples": rank_samples,
        "token_counts": {k: int(v) for k, v in actual.items() if k.endswith(".tokens")},
        "sample_counts": {k: int(v) for k, v in actual.items() if k.endswith(".samples")},
        "max_abs_hessian_diff": errors,
        "export_keys_exact": len(exports[0]),
        "rank_states_exact": True,
        "zero_hit_expert_matches_direct_rtn": True,
    }
    (candidate / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def tensors_equal(expected, actual):
    assert expected.keys() == actual.keys()
    for key, tensor in expected.items():
        other = actual[key]
        assert tensor.dtype == other.dtype and tensor.shape == other.shape, key
        assert torch.equal(tensor.reshape(-1).view(torch.uint8),
                           other.reshape(-1).view(torch.uint8)), key


def run_owner(rank, output, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        run(output, rank)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["reference", "owned", "verify"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "verify":
        verify(args.output / "reference", args.output / "owned")
        return
    output = args.output / args.mode
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "reference":
        run(output, 0)
        return
    with tempfile.TemporaryDirectory(dir=output) as directory:
        rendezvous = (Path(directory).resolve() / "rendezvous").as_uri()
        torch.multiprocessing.spawn(run_owner, args=(output, rendezvous), nprocs=2)


if __name__ == "__main__":
    main()
