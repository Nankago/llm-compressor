"""Weight-matrix QET prototype. CPU encoder and PyTorch bare-tensor decoder."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import statistics
import struct
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_REV = "c1899de289a04d12100db370d81485cdf75e47ca"
MODEL_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
LAYERS = (
    "model.layers.0.self_attn.q_proj",
    "model.layers.13.self_attn.k_proj",
    "model.layers.27.mlp.down_proj",
)
PROBE = (
    "The first train left the station just after sunrise. A passenger unfolded a "
    "map and traced the line from the river to the mountains. At the next stop "
    "two children boarded with a box of books. They counted the tunnels until "
    "the windows filled with light again. By noon, the conductor had checked "
    "every ticket twice. Why did the last bridge take so long to cross? "
    "In the workshop, a technician measured the voltage every ten minutes, "
    "then wrote the results in a table. At 09:30 the meter read 2.51 volts. "
    "At 09:40 it read 2.49 volts. The technician repeated both measurements "
    "after replacing the cable."
)
HEADER = struct.Struct("<4sIII")
CENTROIDS = 64
DEPTH = 2
STEPS = 8
SEED = 421


def sha(data):
    return hashlib.sha256(data).hexdigest()


def raw(tensor):
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def pack(x, bits):
    """Least significant bit first for both fields and bytes."""
    fields = (x.to(torch.uint8).reshape(-1, 1) >> torch.arange(bits)) & 1
    return (fields.reshape(-1, 8) << torch.arange(8)).sum(1).to(torch.uint8)


def unpack(data, bits):
    fields = (data[:, None] >> torch.arange(8, device=data.device)) & 1
    return (fields.reshape(-1, bits) << torch.arange(bits, device=data.device)).sum(1)


def partition(x):
    nodes, maps = [x], []
    for _ in range(DEPTH):
        children = []
        for node in nodes:
            left, right = node[:, 0::2], node[:, 1::2]
            maps.append(left > right)
            children.extend([torch.minimum(left, right), torch.maximum(left, right)])
        nodes = children
    return torch.cat(nodes, dim=1), torch.cat([m.reshape(-1) for m in maps])


def restore(ordered, maps):
    rows, cols = ordered.shape
    offset = 0
    levels = []
    for level in range(DEPTH):
        size = rows * cols // 2
        levels.append(maps[offset : offset + size].view(2**level, rows, -1))
        offset += size
    nodes = ordered.chunk(2**DEPTH, dim=1)
    for level in reversed(levels):
        parents = []
        for i, swap in enumerate(level):
            small, large = nodes[2 * i : 2 * i + 2]
            pair = [torch.where(swap, large, small), torch.where(swap, small, large)]
            parents.append(torch.stack(pair, dim=-1).flatten(1))
        nodes = parents
    return nodes[0]


def nearest(vectors, centers):
    return torch.cdist(vectors, centers).argmin(-1)


def qet(x):
    rows, cols = x.shape
    ordered, maps = partition(x)
    vectors = ordered.view(rows, -1, 2).transpose(0, 1)
    init = torch.randperm(rows, generator=torch.Generator().manual_seed(SEED))[
        :CENTROIDS
    ]
    books, codes = [], []
    for group in vectors.split(16):
        group = group.contiguous()
        centers = group[:, init].clone()
        for _ in range(STEPS):
            ids = nearest(group, centers)
            sums = torch.zeros_like(centers)
            sums.scatter_add_(1, ids[..., None].expand_as(group), group)
            counts = torch.zeros_like(centers[..., 0])
            counts.scatter_add_(1, ids, torch.ones_like(ids, dtype=group.dtype))
            centers = torch.where(
                counts[..., None] > 0, sums / counts[..., None].clamp_min(1), centers
            )
        book = centers.half()
        books.append(book)
        codes.append(nearest(group, book.float()))
    return {
        "header": HEADER.pack(b"QET1", rows, cols, DEPTH),
        "codebook": raw(torch.cat(books)),
        "position_maps": raw(pack(maps, 1)),
        "codes": raw(pack(torch.cat(codes), 6)),
    }


def rtn(x):
    rows, cols = x.shape
    # Match the number of FP16 scale bytes to QET's FP16 codebook.
    group_size = rows // CENTROIDS
    groups = x.view(-1, group_size)
    scales = (groups.abs().amax(1, keepdim=True) / 7).half()
    safe = torch.where(scales == 0, torch.ones_like(scales), scales)
    signed_codes = (groups / safe.float()).round().clamp(-7, 7)
    return {
        "header": HEADER.pack(b"RTN1", rows, cols, group_size),
        "scales": raw(scales),
        "codes": raw(pack(signed_codes + 8, 4)),
    }


def decode(blob, device="cpu"):
    kind, rows, cols, param = HEADER.unpack_from(blob)
    body = torch.frombuffer(bytearray(blob[HEADER.size :]), dtype=torch.uint8).to(
        device
    )
    if kind == b"RTN1":
        size = rows * cols // param * 2
        scales = body[:size].view(torch.float16).float()
        codes = unpack(body[size:], 4).view(-1, param) - 8
        return (codes * scales[:, None]).view(rows, cols)
    assert kind == b"QET1" and param == DEPTH
    book_size = cols * CENTROIDS * 2
    maps_size = rows * cols * DEPTH // 16
    books = body[:book_size].view(torch.float16).view(-1, CENTROIDS, 2)
    maps = unpack(body[book_size : book_size + maps_size], 1).bool()
    ids = unpack(body[book_size + maps_size :], 6).view(-1, rows)
    vectors = books.gather(1, ids[..., None].expand(-1, -1, 2))
    ordered = vectors.transpose(0, 1).reshape(rows, cols)
    return restore(ordered, maps).float()


def measure(fn, times):
    elapsed = []
    for _ in range(times):
        start = time.perf_counter()
        value = fn()
        elapsed.append(1000 * (time.perf_counter() - start))
    return value, elapsed


def probe_model(path):
    with (path / "model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == MODEL_SHA256
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ids = tokenizer(PROBE, return_tensors="pt", add_special_tokens=False).input_ids
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    ).eval()
    captured = {}

    def capture(name):
        def hook(module, inputs):
            captured[name] = (
                module.weight.detach().float(),
                inputs[0].flatten(0, 1).float(),
            )

        return hook

    handles = [
        model.get_submodule(name).register_forward_pre_hook(capture(name))
        for name in LAYERS
    ]
    model.model(ids, use_cache=False)
    for handle in handles:
        handle.remove()
    return captured, ids


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument(
        "--artifacts",
        type=Path,
        required=True,
        help="Local directory for encoded binary payloads",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--check-cuda",
        type=Path,
        metavar="CPU_JSON",
        help="Verify the existing CPU payloads and compare on CUDA",
    )
    args = ap.parse_args()
    assert sys.byteorder == "little"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.check_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        assert torch.cuda.is_available()
        cpu_report = json.loads(args.check_cuda.read_text())
        expected = {(r["layer"], r["method"]): r for r in cpu_report["rows"]}
    for bits in (1, 4, 6):
        values = torch.arange(2**bits).repeat(4)
        assert torch.equal(unpack(pack(values, bits), bits), values)
    fixture = torch.tensor([[0.0, 3.0, -2.0, 2.0, 0.0, 1.0, 1.0, -2.0]])
    ordered, maps = partition(fixture)
    assert torch.equal(restore(ordered, maps), fixture)
    captured, ids = probe_model(args.model)
    report = {
        "model": "Qwen/Qwen3-0.6B",
        "revision": MODEL_REV,
        "model_sha256": MODEL_SHA256,
        "script_sha256": sha(Path(__file__).read_bytes()),
        "token_ids_sha256": sha(raw(ids)),
        "num_tokens": ids.numel(),
        "python": platform.python_version(),
        "versions": {
            k: importlib.metadata.version(k)
            for k in ("torch", "numpy", "transformers", "safetensors")
        },
        "cpu_threads": torch.get_num_threads(),
        "seed": SEED,
        "lloyd_steps": STEPS,
        "depth": DEPTH,
        "centroids": CENTROIDS,
        "rows": [],
    }
    if args.check_cuda:
        report["gpu"] = torch.cuda.get_device_name()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    for name in LAYERS:
        weight, inputs = captured[name]
        rows, cols = weight.shape
        assert (
            rows % CENTROIDS == 0 and cols % (rows // CENTROIDS) == 0 and cols % 8 == 0
        )
        reference = F.linear(inputs, weight)
        for encoder in (qet, rtn):
            label = encoder.__name__
            file = args.artifacts / f"{name}.{label}.bin"
            row = {
                "layer": name,
                "method": label,
                "shape": list(weight.shape),
                "input_sha256": sha(raw(inputs)),
                "source_weight_sha256_fp32": sha(raw(weight)),
            }
            if args.check_cuda:
                blob = file.read_bytes()
                cpu_row = expected[name, label]
                assert sha(blob) == cpu_row["payload_sha256"]
                assert row["input_sha256"] == cpu_row["input_sha256"]
                assert (
                    row["source_weight_sha256_fp32"]
                    == cpu_row["source_weight_sha256_fp32"]
                )
                cpu = decode(blob)
                gpu = decode(blob, "cuda")
                torch.testing.assert_close(gpu.cpu(), cpu, rtol=0, atol=0)
                y_gpu = F.linear(inputs.cuda(), gpu).cpu()
                y_cpu = F.linear(inputs, cpu)
                torch.testing.assert_close(y_gpu, y_cpu, rtol=1e-4, atol=1e-4)
                row.update(
                    decode_equal=True,
                    max_output_abs_diff=(y_gpu - y_cpu).abs().max().item(),
                )
            else:
                # An untimed pass per shape warms kernels and the CPU allocator.
                warm = b"".join(encoder(weight).values())
                decode(warm)

                def encode():
                    parts = encoder(weight)
                    return b"".join(parts.values()), {
                        k: len(v) for k, v in parts.items()
                    }

                (blob, sizes), enc_ms = measure(encode, 3)
                assert blob == warm
                file.write_bytes(blob)
                saved = file.read_bytes()
                decoded, dec_ms = measure(lambda: decode(saved), 9)
                output = F.linear(inputs, decoded)
                output_mse = (output - reference).square().mean().item()
                row.update(
                    component_bytes=sizes,
                    total_bytes=len(saved),
                    bits_per_weight=len(saved) * 8 / weight.numel(),
                    weight_mse=(decoded - weight).square().mean().item(),
                    output_mse=output_mse,
                    output_relative_rms=(output_mse / reference.square().mean().item())
                    ** 0.5,
                    encode_ms=enc_ms,
                    decode_ms=dec_ms,
                    encode_median_ms=statistics.median(enc_ms),
                    decode_median_ms=statistics.median(dec_ms),
                )
                if label == "rtn":
                    assert report["rows"][-1]["total_bytes"] == len(saved)
                blob = saved
            row["payload_sha256"] = sha(blob)
            print(json.dumps(row), flush=True)
            report["rows"].append(row)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
