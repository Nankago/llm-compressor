"""Complete slow ModelScope shards with bounded parallel ranges and full SHA-256."""
import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from download import REPO, ROOT, valid

CHUNK = 128 << 20


def fetch(part, url, start, end):
    size = end - start + 1
    if not part.exists() or part.stat().st_size != size:
        partial = part.with_suffix(".partial")
        response = subprocess.check_output([
            "curl", "--noproxy", "*", "-fsSL", "--retry", "3",
            "--connect-timeout", "20", "--speed-time", "90", "--speed-limit", "10000",
            "--range", f"{start}-{end}", "--max-filesize", str(size), "-o", str(partial),
            "-w", "%{http_code}", url,
        ], text=True)
        if response != "206" or partial.stat().st_size != size:
            raise RuntimeError(f"unexpected range response for {part.name}: {response}")
        os.replace(partial, part)
    return part


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "upstream-files.json").read_text())
    if manifest["revision"] != (ROOT / "model-revision.txt").read_text().strip():
        parser.error("upstream manifest revision mismatch")
    base = ROOT / "bf16"
    for index in args.shards:
        name = f"model-{index:05d}-of-00016.safetensors"
        meta = manifest["files"][name]
        dest = base / name
        if valid(dest, meta):
            print(f"VERIFIED {name} {meta['size']} bytes", flush=True)
            continue
        folder = ROOT / "tmp" / f"ranges-{index:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        candidates = sorted(base.glob(f".mirror-*/{name}"), key=lambda path: path.stat().st_size)
        prefix_size = candidates[-1].stat().st_size // CHUNK * CHUNK if candidates else 0
        prefix = folder / "prefix"
        if prefix_size:
            with candidates[-1].open("rb") as source, prefix.open("wb") as out:
                left = prefix_size
                while left:
                    data = source.read(min(left, 8 << 20))
                    if not data:
                        raise RuntimeError(f"short prefix from {name}")
                    out.write(data)
                    left -= len(data)
        print(f"{name}: copied {prefix_size} bytes of existing transfer", flush=True)
        url = f"https://modelscope.cn/models/{REPO}/resolve/master/{name}"
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [
                pool.submit(fetch, folder / f"{start:012d}.part", url,
                            start, min(start + CHUNK, meta["size"]) - 1)
                for start in range(prefix_size, meta["size"], CHUNK)
            ]
            temporary = folder / name
            with temporary.open("wb") as output:
                if prefix_size:
                    with prefix.open("rb") as source:
                        shutil.copyfileobj(source, output, 8 << 20)
                for job in jobs:
                    with job.result().open("rb") as source:
                        shutil.copyfileobj(source, output, 8 << 20)
        if not valid(temporary, meta):
            raise RuntimeError(f"assembled shard does not match pinned SHA-256: {name}")
        os.replace(temporary, dest)
        print(f"VERIFIED {name} {meta['size']} bytes", flush=True)


if __name__ == "__main__":
    main()
