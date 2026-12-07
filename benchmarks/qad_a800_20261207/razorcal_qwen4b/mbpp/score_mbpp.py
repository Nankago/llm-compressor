"""Score the two unshown MBPP tests in one restricted subprocess per item."""

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

WORKER = """\
import contextlib
import io
import json
import resource
import sys

code, setup, tests = json.load(sys.stdin)
resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
namespace = {"__name__": "__mbpp__"}
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(compile(setup, "<MBPP imports>", "exec"), namespace)
        exec(compile(code, "<model answer>", "exec"), namespace)
        for test in tests:
            exec(compile(test, "<MBPP held-out test>", "exec"), namespace)
except BaseException as exc:
    print(type(exc).__name__)
    raise SystemExit(1)
print("pass")
"""


def get_code(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    match = re.search(r"```(?:python|py)?[^\S\n]*\n(.*?)(?:```|$)", text, re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip()


def run_one(job):
    profile, row, answer = job
    try:
        ast.parse(answer)
    except SyntaxError:
        return "SyntaxError"
    setup = "\n".join(row["test_imports"])
    tests = row["test_list"][1:]
    assert tests
    try:
        completed = subprocess.run(
            [
                "/usr/bin/sandbox-exec", "-f", str(profile),
                str(Path(sys.executable).resolve()), "-I", "-S", "-B", "-c", WORKER,
            ],
            input=json.dumps([answer, setup, tests]),
            text=True,
            capture_output=True,
            timeout=12,
            cwd="/",
            env={},
        )
    except subprocess.TimeoutExpired:
        return "timeout"
    response = completed.stdout.strip()
    if completed.returncode == 0 and response == "pass":
        return "pass"
    if completed.returncode == 1 and response.isidentifier():
        return response
    if completed.returncode == 71:
        raise RuntimeError(f"Code sandbox could not launch: {completed.stderr.strip()}")
    return "worker_exit_" + str(completed.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--results", nargs="*", type=Path, default=[])
    parser.add_argument("--reference", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert hashlib.sha256(args.parquet.read_bytes()).hexdigest() == "e9e9efa2c0d59ef5e55537a9d126b8f875d5ac010a8d75628d76824884e15850"
    all_rows = pq.read_table(args.parquet).to_pylist()
    rows = {str(row["task_id"]): row for row in all_rows}
    jobs = {}
    if args.reference:
        chosen = random.Random(20261207).sample(all_rows, args.reference)
        jobs["reference"] = {str(row["task_id"]): row["code"] for row in chosen}
    for path in args.results:
        result = json.loads(path.read_text())
        assert sorted(map(int, result["generated"])) == result["code_task_ids"]
        jobs[result["label"]] = {idx: get_code(out) for idx, out in result["generated"].items()}
    output = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for name, answers in jobs.items():
            scores = list(pool.map(run_one, ((args.profile.resolve(), rows[idx], code) for idx, code in answers.items())))
            output[name] = {
                "passes": scores.count("pass"), "total": len(scores),
                "case_results": dict(zip(answers, scores)),
            }
            print(name, scores.count("pass"), len(scores), flush=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
