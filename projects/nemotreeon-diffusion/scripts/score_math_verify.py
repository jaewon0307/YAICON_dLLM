"""Optional same-parser MATH scoring; preserve original raw correct/EOS flags."""

import argparse
import concurrent.futures
import gzip
import importlib.metadata
import json
import os
from pathlib import Path


def initialize():
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))


def score(row):
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    try:
        gold = parse("$" + row["gold"] + "$", extraction_config=[LatexExtractionConfig()], parsing_timeout=2)
        answer = parse(
            row["text"],
            extraction_config=[LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()],
            parsing_timeout=2,
        )
        ok = bool(verify(gold, answer, timeout_seconds=2))
        error = None
    except Exception as e:
        ok = False
        error = repr(e)
    return dict(
        sample_id=row["sample_id"],
        task=row["task"],
        config=row["config"],
        math_verify_correct=ok,
        eos=row["eos"],
        complete_correct=bool(ok and row["eos"]),
        error=error,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    assert "HOME" not in os.environ
    seen = set()
    rows = []
    files = [args.input] if args.input.is_file() else sorted(args.input.rglob("samples.jsonl"))
    for f in files:
        openfile = gzip.open if f.suffix == ".gz" else open
        with openfile(f, "rt") as stream:
            for line in stream:
                r = json.loads(line)
                key = (r["task"], r["config"], r["sample_id"])
                if r["task"] not in ["math-500", "math-unseen"] or r["repeat"] != 0:
                    continue
                assert key not in seen, key
                seen.add(key)
                rows.append(r)
    args.output.mkdir(parents=True, exist_ok=False)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize, max_tasks_per_child=64
    ) as pool:
        scored = list(pool.map(score, rows, chunksize=1))
    with (args.output / "scores.jsonl").open("w") as f:
        for r in scored:
            f.write(json.dumps(r) + "\n")
    summary = []
    for task, config in sorted({(r["task"], r["config"]) for r in scored}):
        g = [r for r in scored if (r["task"], r["config"]) == (task, config)]
        summary.append(
            dict(
                task=task,
                config=config,
                questions=len(g),
                correct=sum(r["math_verify_correct"] for r in g),
                complete_correct=sum(r["complete_correct"] for r in g),
                errors=sum(r["error"] is not None for r in g),
            )
        )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "versions.json").write_text(
        json.dumps(
            {
                n: importlib.metadata.version(n)
                for n in ["math-verify", "latex2sympy2_extended", "sympy", "antlr4-python3-runtime"]
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
