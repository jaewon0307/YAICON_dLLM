"""Use currently idle GPUs; never terminate or modify other users' processes."""

import argparse
import csv
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def available():
    cmd = ["nvidia-smi", "--query-gpu=index,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
    rows = csv.reader(io.StringIO(subprocess.check_output(cmd, text=True)))
    return {int(i): dict(total=int(total), used=int(used), util=int(util)) for i, total, used, util in rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", required=True)
    p.add_argument("--gpus", default="auto")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ar-audit", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    assert "HOME" not in os.environ
    cfg = json.loads((ROOT / "configs/profiles.json").read_text())[args.profile]
    threshold = 60000 if cfg["dtype"] == "fp32" else 40000
    state = available()
    requested = [int(x) for x in args.gpus.split(",")] if args.gpus != "auto" else sorted(state)
    assert len(requested) == len(set(requested)), "Duplicate physical GPU IDs are not allowed."
    ids = [
        i
        for i in requested
        if i in state
        and state[i]["used"] < 256
        and state[i]["util"] < 5
        and state[i]["total"] - state[i]["used"] >= threshold
    ]
    if not ids:
        raise RuntimeError("No eligible idle GPU. Check current nvidia-smi state; no jobs were started.")
    if cfg["limit_per_task"]:
        ids = ids[: cfg["limit_per_task"]]
    plan = dict(profile=args.profile, gpus=ids, initial_snapshot=state, shards=len(ids), require_free_mib=threshold)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "launch.json").write_text(json.dumps(plan, indent=2) + "\n")
    procs = []
    logs = []
    for rank, gpu in enumerate(ids):
        latest = available()[gpu]
        if latest["used"] >= 256 or latest["util"] >= 5:
            raise RuntimeError(f"GPU {gpu} became occupied; existing workers are left running, inspect launch logs.")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        cmd = [
            sys.executable,
            str(ROOT / "scripts/run_benchmark.py"),
            "--profile",
            args.profile,
            "--output",
            str(args.output / f"shard_{rank:02d}"),
            "--shards",
            str(len(ids)),
            "--shard-rank",
            str(rank),
        ]
        if args.ar_audit:
            cmd += ["--ar-audit"]
        log = (args.output / f"shard_{rank:02d}.log").open("w")
        logs.append(log)
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
        print("started GPU", gpu, "PID", procs[-1].pid, flush=True)
    while any(proc.poll() is None for proc in procs):
        time.sleep(5)
    codes = [proc.returncode for proc in procs]
    for f in logs:
        f.close()
    (args.output / "exit_codes.json").write_text(json.dumps(codes) + "\n")
    if any(codes):
        raise RuntimeError(f"Workers failed: {codes}. Original outputs/logs retained.")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/summarize_run.py"),
            "--input",
            str(args.output),
            "--output",
            str(args.output / "combined"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
