"""Fixed article windows from the public WikiText-2 raw train and test splits."""

import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

WEIGHTS = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
TRAIN = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"
TEST = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_teacher(path):
    """Verify pinned BF16 weights and return their single-file or manifest digest."""
    index = path / "model.safetensors.index.json"
    if not index.exists():
        actual = digest(path / "model.safetensors")
        if actual != WEIGHTS:
            raise ValueError("Unexpected single-file BF16 model")
        return actual

    digests = (
        "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
        "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
        "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1",
    )
    shards = {
        f"model-{i:05d}-of-00003.safetensors": sha
        for i, sha in enumerate(digests, start=1)
    }
    names = set(json.loads(index.read_text())["weight_map"].values())
    if names != set(shards) or (path / "model.safetensors").exists():
        raise ValueError("Unexpected Qwen3-4B shard layout")
    for name, expected in shards.items():
        if digest(path / name) != expected:
            raise ValueError(f"Unexpected Qwen3-4B shard: {name}")
    manifest = json.dumps(shards, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(manifest).hexdigest()


def windows(path, expected, tokenizer, count, length, seed):
    if digest(path) != expected:
        raise ValueError("WikiText parquet digest differs")
    rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
    starts = [
        i
        for i, row in enumerate(rows)
        if re.fullmatch(r"= (?![=]).*? (?<![=] )=", row.strip())
    ]
    articles = list(zip(starts, starts[1:] + [len(rows)]))
    rng = random.Random(seed)
    rng.shuffle(articles)
    data, positions = [], []
    for first, last in articles:
        ids = tokenizer.encode("".join(rows[first:last]), add_special_tokens=False)
        if len(ids) < length:
            continue
        offset = rng.randrange(len(ids) - length + 1)
        data.append(ids[offset : offset + length])
        positions.append([first, offset])
        if len(data) == count:
            break
    arr = np.asarray(data, dtype="<i8")
    if arr.shape != (count, length):
        raise ValueError("Insufficient distinct articles")
    return torch.from_numpy(arr), dict(
        seed=seed,
        shape=list(arr.shape),
        sha256=hashlib.sha256(arr.tobytes()).hexdigest(),
        article_and_offset=positions,
    )
