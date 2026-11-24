"""Relocatable convenience runner over unchanged frozen decoding algorithms."""

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import random
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard-rank", type=int, default=0)
    p.add_argument("--limit-per-task", type=int)
    p.add_argument("--max-new-tokens", type=int)
    p.add_argument("--ar-audit", action="store_true")
    p.add_argument("--require-ar-match", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--allow-shared-gpu",
        action="store_true",
        help="Explicit opt-in for functional use on an occupied device; timings are not eligible.",
    )
    args = p.parse_args()
    assert "HOME" not in os.environ, "Use env -u HOME after sourcing env.sh"
    profile = json.loads((ROOT / "configs/profiles.json").read_text())[args.profile]
    if args.limit_per_task is not None:
        assert args.limit_per_task >= 0
        profile["limit_per_task"] = args.limit_per_task
    if args.max_new_tokens is not None:
        assert args.max_new_tokens > 0
        profile["max_new_tokens"] = args.max_new_tokens
    assert args.shards > 0 and 0 <= args.shard_rank < args.shards
    records = [json.loads(x) for x in (ROOT / "datasets" / f"{profile['cohort']}.jsonl").read_text().splitlines()]
    selected = []
    for task in sorted({r["task"] for r in records}):
        group = [r for r in records if r["task"] == task]
        if profile["limit_per_task"]:
            group = group[: profile["limit_per_task"]]
        selected.extend(group[args.shard_rank :: args.shards])
    contract = dict(
        profile_name=args.profile,
        profile=profile,
        questions=len(selected),
        task_counts={t: sum(r["task"] == t for r in selected) for t in sorted({r["task"] for r in records})},
        shards=args.shards,
        shard_rank=args.shard_rank,
        source="Portable reduced controller; not historical full-control scheduling or a new confirmatory experiment.",
    )
    if args.dry_run:
        print(json.dumps(contract, indent=2))
        return
    if not selected:
        raise ValueError("Empty shard. Use fewer shards for short smoke profiles.")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise RuntimeError("Inspect nvidia-smi and set CUDA_VISIBLE_DEVICES explicitly, or use launch_shards.py.")
    import csv
    import io

    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(visible) == 1, "One process uses one GPU; use launch_shards.py for replication."
    state = list(
        csv.reader(
            io.StringIO(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,uuid,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                )
            )
        )
    )
    matches = [r for r in state if visible[0].strip() in [r[0].strip(), r[1].strip()]]
    assert len(matches) == 1, "Could not resolve the physical GPU; numeric index or full GPU UUID is required."
    device_snapshot = dict(
        index=matches[0][0].strip(),
        uuid=matches[0][1].strip(),
        used_mib=int(matches[0][2]),
        utilization_percent=int(matches[0][3]),
    )
    occupied = device_snapshot["used_mib"] >= 256 or device_snapshot["utilization_percent"] >= 5
    if occupied and not args.allow_shared_gpu:
        raise RuntimeError(f"GPU became occupied before allocation: {device_snapshot}. No model loaded.")
    sys.path.insert(0, str(ROOT / "runtime"))
    import numpy as np
    import torch
    from baseline import CONFIGS as LINEAR
    from baseline import Decoder as LinearDecoder
    from common import load_model, prompt_ids, timed, upstream
    from corpusfree_only_registry_v1 import CONFIGS as TREE
    from corpusfree_only_registry_v1 import Decoder as TreeDecoder
    from metrics_lib import aggregate

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for generation; use reproduce_metrics.py for CPU-only replay.")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    meta = {
        **contract,
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "gpu": torch.cuda.get_device_name(0),
        "torch_cuda": torch.version.cuda,
        "packages": {n: importlib.metadata.version(n) for n in ["torch", "transformers", "peft", "datasets", "numpy"]},
        "tf32": False,
        "gpu_before_allocation": device_snapshot,
        "timing_eligible": not occupied,
        "runtime_source_hashes": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT / "runtime").glob("*.py")
        },
    }
    (args.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    model, tok = load_model(profile["dtype"], "bundled", profile["head"])
    linear = LinearDecoder(model, True)
    tree = TreeDecoder(model, True)
    registry = {**LINEAR, **TREE}
    configs = [registry[n] for n in profile["methods"]]

    def decoder(config):
        return tree if config.name in TREE else linear

    def reset():
        linear.mode = None
        tree.mode = None

    warm = tok("A short arithmetic problem: 2+2=", return_tensors="pt").input_ids.to("cuda")
    for cfg in configs:
        reset()
        decoder(cfg).generate(warm, cfg, 32, tok.eos_token_id)
    result = []
    mismatches = []
    with (args.output / "samples.jsonl").open("w", buffering=1) as f:
        for index, record in enumerate(selected):
            ids = prompt_ids(tok, record["task"], record["question"])
            reference = None
            if args.ar_audit or args.require_ar_match:
                reset()
                linear.set_mode(False)
                (ref, _), _ = timed(
                    lambda: model.ar_generate(
                        ids, max_new_tokens=profile["max_new_tokens"], eos_token_id=tok.eos_token_id
                    )
                )
                reference = ref[0, ids.shape[1] :].tolist()
            order = list(configs)
            random.Random(20261124 + index * 17 + args.shard_rank * 137).shuffle(order)
            for repeat in range(profile["repeats"]):
                shift = repeat % len(order)
                ordered = order[shift:] + order[:shift]
                for cfg in ordered:
                    reset()
                    (tokens, stats), seconds = timed(
                        lambda: decoder(cfg).generate(ids, cfg, profile["max_new_tokens"], tok.eos_token_id)
                    )
                    values = tokens[0].tolist()
                    text = tok.decode(values, skip_special_tokens=True)
                    scoring = upstream.TASKS[record["prompt_spec"]]
                    row = dict(
                        profile=args.profile,
                        sample_id=record["sample_id"],
                        task=record["task"],
                        config=cfg.name,
                        repeat=repeat,
                        question=record["question"],
                        gold=record["gold"],
                        text=text,
                        token_ids=values,
                        num_tokens=len(values),
                        nfe=stats["nfe"],
                        cycles=stats["cycles"],
                        seconds=seconds,
                        correct=bool(scoring.scorer(text, record["gold"])),
                        eos=bool(values and values[-1] == tok.eos_token_id),
                        matches_ar=(values == reference) if reference is not None else None,
                        order_names=[c.name for c in ordered],
                        order_position=ordered.index(cfg),
                    )
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    result.append(row)
                    if row["matches_ar"] is False:
                        mismatches.append(dict(sample_id=row["sample_id"], config=cfg.name, repeat=repeat))
                    print(
                        record["sample_id"],
                        cfg.name,
                        "tokens",
                        len(values),
                        "NFE",
                        stats["nfe"],
                        "sec",
                        round(seconds, 3),
                        "correct",
                        row["correct"],
                        "AR",
                        row["matches_ar"],
                        flush=True,
                    )
    rows, pairs = aggregate(result, args.profile)
    (args.output / "metrics.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.output / "output_agreement.json").write_text(json.dumps(pairs, indent=2) + "\n")
    (args.output / "AR_MISMATCHES.json").write_text(json.dumps(mismatches, indent=2) + "\n")
    if mismatches and args.require_ar_match:
        raise RuntimeError("AR output differences retained; strict functional audit did not pass.")
    (args.output / "COMPLETED").write_text("success\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
