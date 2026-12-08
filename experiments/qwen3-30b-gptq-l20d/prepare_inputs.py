"""Write a fixed 32,768-token calibration stream without padding."""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as parquet
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
BLOCK = 256
TOKENS = 32768
CORPUS = "Salesforce/wikitext"
CORPUS_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
CORPUS_FILE = "wikitext-2-raw-v1/train-00000-of-00001.parquet"
CORPUS_SHA256 = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "bf16")
    parser.add_argument("--download-corpus", action="store_true")
    args = parser.parse_args()
    if args.download_corpus:
        from huggingface_hub import hf_hub_download

        hf_hub_download(CORPUS, CORPUS_FILE, repo_type="dataset",
                        revision=CORPUS_REVISION, local_dir=ROOT / "inputs")
    origin = ROOT / "inputs" / CORPUS_FILE
    origin_sha256 = hashlib.sha256(origin.read_bytes()).hexdigest()
    if origin_sha256 != CORPUS_SHA256:
        raise RuntimeError("calibration parquet hash differs from pinned upstream file")
    (ROOT / "inputs/calibration-revision.txt").write_text(CORPUS_REVISION + "\n")
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    stream = []
    rows = 0
    for batch in parquet.ParquetFile(origin).iter_batches(batch_size=128, columns=["text"]):
        lines = batch.column(0).to_pylist()
        for line, encoded in zip(lines, tokenizer(lines, add_special_tokens=False)["input_ids"]):
            rows += 1
            if line.strip():
                stream.extend(encoded)
                stream.append(tokenizer.eos_token_id)
            if len(stream) >= TOKENS:
                break
        if len(stream) >= TOKENS:
            break
    if len(stream) < TOKENS:
        raise RuntimeError("insufficient calibration tokens")
    stream = stream[:TOKENS]
    payload = json.dumps([stream[i:i + BLOCK] for i in range(0, TOKENS, BLOCK)]) + "\n"
    (ROOT / "inputs/calibration_ids.json").write_text(payload)
    print(json.dumps({
        "token_ids_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "blocks": TOKENS // BLOCK,
        "tokens": TOKENS,
        "block_size": BLOCK,
        "source_rows": rows,
        "source_revision": CORPUS_REVISION,
        "source_parquet_sha256": origin_sha256,
    }, indent=2))


if __name__ == "__main__":
    main()
