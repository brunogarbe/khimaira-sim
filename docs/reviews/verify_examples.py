"""Run every example in a child process and retain stdout, stderr, and status.

Usage: .venv/Scripts/python docs/reviews/verify_examples.py
Examples run with their default arguments, a noninteractive plot backend,
UTF-8 output, and one BLAS thread. No library or example source is modified.
"""

import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]


def run_one(source, output, timeout):
    relative = source.relative_to(ROOT).as_posix()
    label = "__".join(source.relative_to(ROOT / "examples").parts).removesuffix(".py")
    log = output / (label + ".log")
    env = dict(os.environ)
    env.update(
        MPLBACKEND="Agg",
        PYVISTA_OFF_SCREEN="true",
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    started = time.perf_counter()
    command = [sys.executable, "-X", "utf8", "-u", str(source)]
    with log.open("w", encoding="utf-8") as stream:
        try:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            code = completed.returncode
            status = "passed" if code == 0 else "failed"
        except subprocess.TimeoutExpired:
            code, status = None, "timeout"
    content = log.read_text(encoding="utf-8", errors="replace")
    if status == "failed" and (
        "ModuleNotFoundError" in content or "No module named" in content
    ):
        status = "missing_dependency"
    return dict(
        path=relative,
        status=status,
        returncode=code,
        seconds=round(time.perf_counter() - started, 3),
        log=str(log.relative_to(ROOT).as_posix()),
        tail=content.splitlines()[-16:],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--match", default="*")
    parser.add_argument("--output", default="docs/reviews/example-verification")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sources = sorted((ROOT / "examples").rglob(args.match + ".py"))
    for source in sources:
        ast.parse(source.read_text(encoding="utf-8-sig"), filename=str(source))
    inventory = {
        str(s.relative_to(ROOT).as_posix()): sum(
            isinstance(n, ast.Assert)
            for n in ast.walk(ast.parse(s.read_text(encoding="utf-8-sig")))
        )
        for s in sources
    }
    results = []
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(run_one, s, output, args.timeout): s for s in sources}
        for future in as_completed(pending):
            row = future.result()
            row["assertion_statements"] = inventory[row["path"]]
            results.append(row)
            print(
                json.dumps({k: row[k] for k in ("path", "status", "seconds")}),
                flush=True,
            )
            payload = dict(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                python=sys.version,
                workers=args.workers,
                timeout=args.timeout,
                elapsed_s=round(time.perf_counter() - start, 3),
                total=len(sources),
                completed=len(results),
                results=sorted(results, key=lambda r: r["path"]),
            )
            (output / "results.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
    print(
        json.dumps(
            {
                "summary": {
                    status: sum(r["status"] == status for r in results)
                    for status in sorted({r["status"] for r in results})
                }
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
