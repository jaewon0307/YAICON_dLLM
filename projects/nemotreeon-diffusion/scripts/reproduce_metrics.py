"""Rebuild stored TPF/accuracy/TPS without GPU, model, torch, or NumPy."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

from metrics_lib import aggregate


ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "results/offline-replay")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    expected = json.loads((ROOT / "evidence/EXPECTED_METRICS.json").read_text())
    result = []
    pairs = []
    for name in ["c2_fp16", "c2_bf16", "r1_fp32"]:
        with gzip.open(ROOT / "raw" / f"{name}.jsonl.gz", "rt") as f:
            records = [json.loads(x) for x in f]
        rows, match = aggregate(records, name)
        result.extend(rows)
        pairs.extend(dict(profile=name, **r) for r in match)
    fields = [
        "questions",
        "tokens",
        "nfe",
        "seconds",
        "tpf",
        "tokens_per_second",
        "official_accuracy",
        "official_complete_accuracy",
        "caps",
    ]
    for row in result:
        old = next(r for r in expected if all(r[k] == row[k] for k in ["profile", "task", "config"]))
        for k in fields:
            assert math.isclose(row[k], old[k], rel_tol=1e-12, abs_tol=1e-9), (
                row["profile"],
                row["task"],
                row["config"],
                k,
                row[k],
                old[k],
            )
    assert len(result) == len(expected)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "output_agreement.json").write_text(json.dumps(pairs, indent=2) + "\n")
    with gzip.open(ROOT / "evidence/R1_FP32_MATH_VERIFY.jsonl.gz", "rt") as f:
        scored = [json.loads(line) for line in f]
    quality = []
    for config in ["lazy128_h64_k8", "corpusfree_ratio128"]:
        group = [r for r in scored if r["config"] == config]
        assert len(group) == 384
        complete = sum(r["math_verify_correct"] and r["eos"] for r in group)
        assert complete == 346
        quality.append(
            dict(
                profile="r1_fp32",
                task="math-unseen",
                config=config,
                questions=384,
                math_verify_complete_correct=complete,
                accuracy=complete / 384,
            )
        )
    (args.output / "r1_primary_math_quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    with (args.output / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    print("PASS: exact question-level replay of", len(result), "method/task cells.")
    for row in result:
        print(
            row["profile"],
            row["task"],
            row["config"],
            "TPF",
            round(row["tpf"], 6),
            "Acc",
            round(row["official_accuracy"] * 100, 4),
            "TPS",
            round(row["tokens_per_second"], 6),
        )
    print(
        "Math accuracy above is the original repository scorer. Primary R1 MathVerify+EOS: 346/384 for both methods (separate output file)."
    )


if __name__ == "__main__":
    main()
