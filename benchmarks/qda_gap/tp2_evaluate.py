"""Full-vocabulary KL at every held-out prompt position, validated against vLLM."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from qda_kl.vllm_hooks import TAG, KLWorker
from task_accuracy import ARC_SHA
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)


class TPExactWorker(KLWorker):
    """Gather vocabulary logits on both ranks. Reduce only on the reader."""

    def tp2_info(self):
        rows = {}
        for name, module in self.model_runner.model.named_modules():
            if name.endswith((".o_proj", ".down_proj")):
                shape = "/".join(
                    map(
                        str,
                        (
                            type(module).__name__,
                            module.input_size,
                            module.input_size_per_partition,
                        ),
                    )
                )
                rows[shape] = rows.get(shape, 0) + 1
        return dict(
            rank=get_tensor_model_parallel_rank(),
            world=get_tensor_model_parallel_world_size(),
            uuid=str(torch.cuda.get_device_properties(self.model_runner.device).uuid),
            rows=rows,
            bound=self.qda_kl_kernels(),
        )

    def begin_exact(self, key, ids, file, make_reference):
        self._qda_kl().tracks = {key: (ids, file, make_reference)}
        self.exact_result = None

    def _qda_kl_take(self, st, track, hidden, lo, hi, pos0, n_rows, read):
        ids, file, make_reference = track
        assert lo == pos0 == 0 and hi == len(ids)
        assert self.exact_result is None
        model = self.model_runner.model
        logits = model.compute_logits(hidden[: n_rows or hi])
        if not read:
            return
        assert logits.shape[1] == model.config.vocab_size
        lp = logits[: hi - 1].float().log_softmax(-1)
        target = lp.gather(
            1, torch.tensor(ids[1:], device=lp.device)[:, None]
        ).flatten()
        if make_reference:
            np.save(file, lp.cpu().numpy())
        ref = torch.from_numpy(np.load(file)).to(lp.device, torch.float64)
        kl = (ref.exp() * (ref - lp)).sum(-1)
        self.exact_result = (kl.tolist(), target.tolist())

    def end_exact(self):
        self._qda_kl().tracks = {}
        assert (self.exact_result is not None) == self._qda_kl_reader()
        return self.exact_result


def arc_inputs(source, path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ARC_SHA
    tok = AutoTokenizer.from_pretrained(source)
    rows = pq.read_table(path).to_pylist()
    examples, answers = [], []
    for i, r in enumerate(rows):
        prefix = "Question: " + r["question"].strip() + "\nAnswer:"
        begin = tok.encode(prefix, add_special_tokens=False)
        answers.append(r["choices"]["label"].index(r["answerKey"]))
        for choice in r["choices"]["text"]:
            ids = tok.encode(prefix + " " + choice.strip(), add_special_tokens=False)
            assert ids[: len(begin)] == begin and len(ids) > len(begin)
            examples.append((i, len(begin), ids))
    return examples, answers


def arc_scores(engine, source, path):
    examples, answers = arc_inputs(source, path)
    scores = [[] for _ in answers]
    params = SamplingParams(
        max_tokens=1,
        temperature=0,
        prompt_logprobs=0,
        detokenize=False,
        flat_logprobs=True,
    )
    for start in range(0, len(examples), 128):
        if start % 1024 == 0:
            print(f"ARC-Easy choices {start}/{len(examples)}", flush=True)
        batch = examples[start : start + 128]
        outs = engine.generate(
            [{"prompt_token_ids": ids} for _, _, ids in batch], params, use_tqdm=False
        )
        for (i, begin, ids), out in zip(batch, outs, strict=True):
            assert out.prompt_token_ids == ids
            scores[i].append(
                sum(
                    out.prompt_logprobs[j][ids[j]].logprob
                    for j in range(begin, len(ids))
                )
            )
    pred = [max(range(len(s)), key=s.__getitem__) for s in scores]
    correct = [x == y for x, y in zip(pred, answers, strict=True)]
    assert len(correct) == 2376 and len(examples) == 9501
    return dict(
        total=len(correct),
        correct=sum(correct),
        correct_bits_little=np.packbits(correct, bitorder="little").tobytes().hex(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("tokens", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("arc", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--make-reference", action="store_true")
    a = p.parse_args()
    data = a.tokens.read_bytes()
    assert (
        hashlib.sha256(data).hexdigest()
        == "53085231b53b8a54c2550095307e8b4e9ea7aee7fcc448d0d7e02ce8e95c01ca"
    )
    rows = json.loads(data)
    with (Path(a.model) / "model.safetensors").open("rb") as stream:
        model_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    teacher = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
    assert (model_hash == teacher) == a.make_reference
    marker = a.cache / "ref-metadata.json"
    metadata = dict(
        tokens=hashlib.sha256(data).hexdigest(), teacher=teacher, tp=2, positions=9355
    )
    if not a.make_reference:
        assert json.loads(marker.read_text()) == metadata
    load_start = time.perf_counter()
    a.cache.mkdir(exist_ok=True, parents=True)
    engine = LLM(
        model=a.model,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=512,
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        max_num_seqs=32,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.20,
        enable_prefix_caching=False,
        seed=13,
        worker_extension_cls="tp2_evaluate.TPExactWorker",
        disable_log_stats=True,
    )
    runner = engine.collective_rpc("qda_kl_install")
    bound = engine.collective_rpc("tp2_info")
    assert (
        sorted(v["rank"] for v in bound) == [0, 1]
        and len({v["uuid"] for v in bound}) == 2
    )
    for v in bound:
        assert v["world"] == 2 and sum(v["rows"].values()) == 56
        if not a.make_reference:
            assert v["bound"]["dense"] == ["CutlassW4A8LinearKernel"]
    load_s = time.perf_counter() - load_start
    start = time.perf_counter()
    results = []
    max_error = 0.0
    for row in rows:
        key, ids = str(row["row"]), row["ids"]
        engine.collective_rpc(
            "begin_exact",
            args=(key, ids, str(a.cache.resolve() / f"{key}.npy"), a.make_reference),
        )
        params = SamplingParams(
            temperature=0,
            max_tokens=1,
            prompt_logprobs=0,
            detokenize=False,
            extra_args={TAG: {"key": key, "start": 1}},
        )
        result = engine.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0]
        outputs = engine.collective_rpc("end_exact")
        assert len(outputs) == 2 and sum(v is not None for v in outputs) == 1
        kls, target = next(v for v in outputs if v is not None)
        assert len(kls) == len(ids) - 1 and result.prompt_token_ids == ids
        real = [result.prompt_logprobs[i][t].logprob for i, t in enumerate(ids) if i]
        error = float(np.max(np.abs(np.array(real) - target)))
        if error > 5e-5 or not np.isfinite(kls).all():
            raise RuntimeError(
                f"Invalid score for row {key}, target logprob difference {error}"
            )
        max_error = max(max_error, error)
        results.append(
            {
                "row": row["row"],
                "positions": len(kls),
                "kl_sum": sum(kls),
                "nll_sum": -sum(real),
            }
        )
    n = sum(r["positions"] for r in results)
    assert n == 9355
    if a.make_reference:
        assert sum(r["kl_sum"] for r in results) == 0
        marker.write_text(json.dumps(metadata) + "\n")
    kl_s = time.perf_counter() - start
    arc_start = time.perf_counter()
    task = arc_scores(engine, a.model, a.arc)
    a.out.write_text(
        json.dumps(
            {
                "tokens_sha256": hashlib.sha256(data).hexdigest(),
                "model_sha256": model_hash,
                "load_s": load_s,
                "kl_s": kl_s,
                "arc_s": time.perf_counter() - arc_start,
                "arc": task,
                "positions": n,
                "ppl": math.exp(sum(r["nll_sum"] for r in results) / n),
                "runner": runner,
                "bound": bound,
                "max_logprob_difference": max_error,
                "kl": sum(r["kl_sum"] for r in results) / n,
                "nll": sum(r["nll_sum"] for r in results) / n,
                "rows": results,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
