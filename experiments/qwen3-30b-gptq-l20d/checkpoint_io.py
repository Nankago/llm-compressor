from dataclasses import dataclass
import json
import struct
from pathlib import Path

class CheckError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise CheckError(message)


@dataclass(frozen=True)
class Tensor:
    path: Path
    dtype: str
    shape: tuple[int, ...]
    start: int
    size: int


def config(directory):
    return json.loads((directory / "config.json").read_text())


def catalog(directory):
    tensors = {}
    for path in sorted(directory.glob("*.safetensors")):
        with path.open("rb") as stream:
            header_size, = struct.unpack("<Q", stream.read(8))
            require(0 < header_size <= 100_000_000, f"invalid header size: {path}")
            header = json.loads(stream.read(header_size))
        file_size = path.stat().st_size
        for name, info in header.items():
            if name == "__metadata__":
                continue
            start, end = info["data_offsets"]
            require(name not in tensors, f"duplicate tensor: {name}")
            require(
                0 <= start <= end <= file_size - 8 - header_size,
                f"invalid data offsets: {path.name}:{name}",
            )
            tensors[name] = Tensor(
                path, info["dtype"], tuple(info["shape"]), 8 + header_size + start, end - start
            )
    require(tensors, f"no safetensors in {directory}")
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        actual = {key: tensor.path.name for key, tensor in tensors.items()}
        expected = json.loads(index.read_text())["weight_map"]
        require(actual == expected, f"index does not match shard headers: {index}")
    return tensors


def same_bytes(left, right):
    if left.size != right.size:
        return False
    with left.path.open("rb") as source, right.path.open("rb") as dest:
        source.seek(left.start)
        dest.seek(right.start)
        remaining = left.size
        while remaining:
            count = min(remaining, 8 << 20)
            chunk = source.read(count)
            if len(chunk) != count or chunk != dest.read(count):
                return False
            remaining -= count
    return True


def expect_tensor(tensors, name, dtypes, shape, required_bytes):
    require(name in tensors, f"missing tensor: {name}")
    entry = tensors[name]
    require(entry.dtype in dtypes, f"{name}: expected dtype in {sorted(dtypes)}, found {entry.dtype}")
    require(entry.shape == shape, f"{name}: expected shape {shape}, found {entry.shape}")
    require(entry.size == required_bytes[entry.dtype], f"{name}: incorrect payload size")
    return entry
