"""Fetch the pinned Qwen3-30B-A3B checkpoint and verify the upstream file hashes."""
import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha1
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent
REPO = "Qwen/Qwen3-30B-A3B"


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    if item["sha256"]:
        with path.open("rb") as source:
            return file_digest(source, "sha256").hexdigest() == item["sha256"]
    payload = path.read_bytes()
    return sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest() == item["git_blob"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelscope-mirror", action="store_true")
    parser.add_argument("--tail-shards", action="store_true")
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "bf16")
    args = parser.parse_args()
    revision = (ROOT / "model-revision.txt").read_text().strip()
    manifest = ROOT / "upstream-files.json"
    if manifest.exists():
        files = json.loads(manifest.read_text())
        if files["revision"] != revision:
            raise ValueError("upstream file manifest revision mismatch")
        files = files["files"]
    else:
        upstream = HfApi().model_info(REPO, revision=revision, files_metadata=True)
        files = {
            f.rfilename: {
                "size": f.size,
                "sha256": f.lfs.sha256 if f.lfs else None,
                "git_blob": f.blob_id,
            }
            for f in upstream.siblings
            if f.rfilename.endswith((".json", ".safetensors", ".txt", ".jinja"))
        }
        manifest.write_text(json.dumps({"revision": revision, "files": files}, indent=2) + "\n")
    if args.tail_shards:
        files = {
            name: item for name, item in files.items()
            if not name.endswith(".safetensors") or int(name.split("-")[1]) >= 9
        }
    args.output.mkdir(parents=True, exist_ok=True)
    if args.modelscope_mirror:
        def fetch(name):
            destination = args.output / name
            if not valid(destination, files[name]):
                with tempfile.TemporaryDirectory(dir=args.output, prefix=".mirror-") as folder:
                    partial = Path(folder) / Path(name).name
                    url = f"https://modelscope.cn/models/{REPO}/resolve/master/{name}"
                    subprocess.run(
                        ["curl", * (["--noproxy", "*"] if args.direct else []),
                         "-fsSL", "--retry", "3", "--connect-timeout", "20",
                         "--speed-limit", "5000", "--speed-time", "90",
                         "-o", str(partial), url], check=True,
                    )
                    if not valid(partial, files[name]):
                        raise RuntimeError(f"mirror bytes fail pinned revision check: {name}")
                    os.replace(partial, destination)
            print(f"VERIFIED {name} {files[name]['size']} bytes", flush=True)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(fetch, sorted(files, key=lambda name: name.endswith(".safetensors"))))
    else:
        snapshot_download(REPO, revision=revision, local_dir=args.output,
                          allow_patterns=list(files))
        for name, item in files.items():
            if not valid(args.output / name, item):
                raise RuntimeError(f"upstream bytes fail pinned revision check: {name}")
            print(f"VERIFIED {name} {item['size']} bytes", flush=True)


if __name__ == "__main__":
    main()
