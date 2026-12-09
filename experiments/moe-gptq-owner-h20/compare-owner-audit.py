import hashlib
import json
from pathlib import Path
import sys

job = Path(sys.argv[1])
def load(pattern):
    directory = max((p for p in job.glob(pattern) if (p / "rank-0.json").is_file()), key=lambda p:p.stat().st_mtime)
    audits = [json.loads((directory / f"rank-{rank}-owner-audit.json").read_text()) for rank in range(2)]
    stats = {}
    for audit in audits:
        assert not (stats.keys() & audit["stats"].keys())
        stats.update(audit["stats"])
    output = Path((directory / "output-path.txt").read_text().strip())
    with (output / "export/model.safetensors").open("rb") as file:
        size = int.from_bytes(file.read(8), "little")
        tensors = len(json.loads(file.read(size))) - 1
        file.seek(0)
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return audits, stats, tensors, digest

a, a_stats, a_tensors, a_digest = load("audit-ddp-2.*")
b, b_stats, b_tensors, b_digest = load("ownership-2.*")
differing = [n for n in sorted(a_stats.keys() | b_stats.keys()) if a_stats.get(n) != b_stats.get(n)]
report = {
    "local_token_counts_exact": [x["local_tokens"] == y["local_tokens"] for x,y in zip(a,b,strict=True)],
    "reference_projections": len(a_stats),
    "owner_projections": len(b_stats),
    "different_hessian_or_sample_count": len(differing),
    "first_differences": differing[:20],
    "reference_expert_projections": sum(".experts." in key for key in a_stats),
    "expert_tokens_per_projection": sorted({count for audit in a for key,count in audit["local_tokens"].items() if ".experts." in key}),
    "export_tensor_counts": [a_tensors,b_tensors],
    "export_sha256": [a_digest,b_digest],
    "export_byte_identical": a_digest == b_digest,
}
(job / "ownership-two-layer-audit.json").write_text(json.dumps(report,indent=2) + chr(10))
print(json.dumps(report,indent=2))
assert not differing and all(report["local_token_counts_exact"]) and a_digest == b_digest
