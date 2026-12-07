"""Score packed Qwen3-MoE exports on the same held-out examples."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, CompressedTensorsConfig


def hash_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    lines = pq.read_table(args.test, columns=["text"])["text"].to_pylist()
    ids = np.asarray(tokenizer.encode("\n\n".join(lines), add_special_tokens=False), dtype=np.int64)
    size = 128
    indexes = np.random.default_rng(7651).choice(len(ids) // size, 64, replace=False)
    blocks = np.stack([ids[i*size:(i+1)*size] for i in sorted(indexes)])
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "heldout.npy", blocks, allow_pickle=False)
    (args.out / "heldout.json").write_text(json.dumps({
        "token_window_shape": list(blocks.shape),
        "token_sha256": hashlib.sha256(blocks.tobytes()).hexdigest(),
        "test_sha256": hash_file(args.test),
        "corpus_window_indexes": sorted(map(int, indexes)),
    }, indent=2) + "\n")


def validate_expert_weights(model, path):
    from compressed_tensors.compressors.pack_quantized import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationScheme

    config = json.loads((path / "config.json").read_text())
    scheme = QuantizationScheme.model_validate(config["quantization_config"]["config_groups"]["group_0"])
    checked = []
    weights = path / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as handle:
        keys = handle.keys()
        packed_count = sum(key.endswith(".weight_packed") for key in keys)
        layers = config["num_hidden_layers"]
        assert packed_count == layers * (config["num_experts"] * 3 + 4), packed_count
        # Cover every layer and cycle through projection types and expert IDs.
        for layer in range(layers):
            index = (layer * 13) % config["num_experts"]
            proj = ("gate_proj", "up_proj", "down_proj")[layer % 3]
            name = f"model.layers.{layer}.mlp.experts.{index}.{proj}"
            state = {key: handle.get_tensor(f"{name}.{key}") for key in ("weight_packed", "weight_scale", "weight_shape")}
            expected = PackedQuantizationCompressor.decompress(state, scheme)["weight"]
            actual = model.get_submodule(name).weight.detach().cpu()
            if not torch.equal(actual, expected.to(actual.dtype)):
                raise ValueError(f"Packed reload differs: {name}")
            checked.append(name)
    return {"packed_projections": packed_count, "raw_cpu_decompression_checked": checked}


@torch.inference_mode()
def score(args):
    from llmcompressor.modeling.moe.linearize import get_linearized_moes, load_quantizable_moe
    from razorcal_domains import mmlu_inputs, score_mmlu

    packed = args.label != "BF16"
    kwargs = {"quantization_config": CompressedTensorsConfig(dequantize=True)} if packed else {}
    checkpoint = args.checkpoint
    t0 = time.monotonic()
    with load_quantizable_moe():
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa",
            local_files_only=True, device_map={"": "cuda:0"}, **kwargs,
        ).eval()
    loaded = time.monotonic() - t0
    assert len(get_linearized_moes(model)) == 48
    print(f"Loaded {args.label} in {loaded:.1f}s", flush=True)
    meta = json.loads((args.inputs / "heldout.json").read_text())
    ids = np.load(args.inputs / "heldout.npy", allow_pickle=False)
    assert hashlib.sha256(ids.tobytes()).hexdigest() == meta["token_sha256"]
    report = {"label": args.label, "loading_s": loaded, "heldout": meta}
    if packed:
        report["reload_check"] = validate_expert_weights(model, checkpoint)
        print(f"Verified 48 expert projections from compressed export {args.label}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    data_info = json.loads((args.datasets / "datasets.json").read_text())
    for suite in ("math","cs"):
        source = args.datasets / f"{suite}.parquet"
        assert hash_file(source) == data_info[suite]["sha256"]
        rows = pq.read_table(source).to_pylist()
        examples, choice_ids = mmlu_inputs(rows, tokenizer)
        labels = [row["answer"] for row in rows]
        report[suite] = score_mmlu(model, examples, choice_ids, labels, tokenizer.pad_token_id)
        report[suite]["labels"] = labels
        print(f"{args.label} {suite}: {report[suite]['correct']}/{len(labels)}", flush=True)
    vocab = model.config.vocab_size
    logits_path = args.scratch / f"{args.label}-logits.npy"
    logits = np.lib.format.open_memmap(
        logits_path, mode="w+", dtype=np.uint16, shape=(len(ids), ids.shape[1]-1, vocab),
    )
    nll = 0.
    for start in range(0, len(ids), 4):
        batch = torch.from_numpy(ids[start:start+4]).cuda()
        output = model(input_ids=batch, use_cache=False).logits[:, :-1].contiguous()
        assert output.dtype == torch.bfloat16
        logits[start:start+len(batch)] = output.view(torch.uint16).cpu().numpy()
        logp = output.float().log_softmax(-1)
        picked = logp.gather(-1, batch[:, 1:, None])
        nll -= picked.sum(dtype=torch.float64).item()
    logits.flush()
    report["positions"] = int(len(ids) * (ids.shape[1] - 1))
    report["wikitext_window_ppl"] = math.exp(nll / report["positions"])
    report["gpu"] = torch.cuda.get_device_name()
    report["evaluation_s"] = time.monotonic() - t0
    (args.out / f"{args.label}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{args.label} PPL {report['wikitext_window_ppl']:.5f}", flush=True)


def compare(args):
    read = lambda path: np.load(path, mmap_mode="r", allow_pickle=False)
    base = read(args.scratch / "BF16-logits.npy")
    result = {}
    for arm in ("samples","tokens"):
        candidate = read(args.scratch / f"{arm}-logits.npy")
        assert base.shape == candidate.shape
        value = 0.
        for row in range(len(base)):
            teacher = torch.from_numpy(np.array(base[row])).view(torch.bfloat16).cuda().float().log_softmax(-1)
            student = torch.from_numpy(np.array(candidate[row])).view(torch.bfloat16).cuda().float().log_softmax(-1)
            value += (torch.exp(teacher) * (teacher - student)).sum(dtype=torch.float64).item()
        d = json.loads((args.out / f"{arm}.json").read_text())
        result[arm] = {
            "positions": d["positions"],
            "teacher_kl_nats": value / d["positions"],
            "ppl": d["wikitext_window_ppl"],
            "math_correct": d["math"]["correct"],
            "cs_correct": d["cs"]["correct"],
        }
    d = json.loads((args.out / "BF16.json").read_text())
    result["BF16"] = {
        "positions": d["positions"],
        "teacher_kl_nats": 0.0,
        "ppl": d["wikitext_window_ppl"],
        "math_correct": d["math"]["correct"],
        "cs_correct": d["cs"]["correct"],
    }
    (args.out / "quality.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))


def main():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(required=True)
    for fn, paths in (
        (prepare, ("model","test","out")),
        (score, ("model","checkpoint","inputs","datasets","scratch","out")),
        (compare, ("scratch","out")),
    ):
        cmd = commands.add_parser(fn.__name__)
        cmd.set_defaults(call=fn)
        for name in paths:
            cmd.add_argument("--"+name, type=Path, required=True)
        if fn is score:
            cmd.add_argument("--label", choices=("BF16","samples","tokens"), required=True)
    args = root.parse_args()
    args.call(args)


if __name__ == "__main__":
    main()
