"""Record both NVML and PyTorch device reports and verify CUDA arithmetic."""
import importlib.metadata
import json
import subprocess
import sys

import torch


if __name__ == "__main__":
    subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total,memory.free,driver_version",
         "--format=csv"], check=True,
    )
    versions = {"python": sys.version.split()[0], "torch_build": torch.__version__,
                "torch_cuda": torch.version.cuda}
    for package in (
        "vllm", "llmcompressor", "transformers", "accelerate", "compressed-tensors",
        "safetensors", "huggingface-hub", "datasets", "peft", "auto-round", "pydantic",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    print(json.dumps(versions, indent=2))
    if torch.cuda.device_count() != 1:
        raise RuntimeError("select exactly one CUDA device")
    print(torch.cuda.get_device_properties(0))
    print("CUDA free,total bytes:", torch.cuda.mem_get_info(0))
    x = torch.arange(16, device="cuda", dtype=torch.float32).reshape(4, 4)
    y = x @ x.T
    torch.cuda.synchronize()
    expected = [[14, 38, 62, 86], [38, 126, 214, 302],
                [62, 214, 366, 518], [86, 302, 518, 734]]
    if y.cpu().tolist() != expected:
        raise RuntimeError("CUDA matmul did not match expected result")
    print("CUDA matmul correct:", y.cpu().tolist())
