import argparse
import csv
import json
from pathlib import Path

from metrics_lib import aggregate


ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    files = sorted(args.input.rglob("samples.jsonl"))
    assert files, "No sample records"
    profiles = set()
    records = []
    metadata = []
    for f in files:
        assert (f.parent / "COMPLETED").exists(), ("incomplete shard", str(f))
        meta = json.loads((f.parent / "metadata.json").read_text())
        profiles.add(meta["profile_name"])
        metadata.append(meta)
        records.extend(json.loads(x) for x in f.read_text().splitlines())
    assert len(profiles) == 1, "Do not pool precisions/profiles"
    cfg = metadata[0]["profile"]
    assert all(m["profile"] == cfg for m in metadata), "Do not mix modified profile limits/precision/settings"
    shards = metadata[0]["shards"]
    assert all(m["shards"] == shards for m in metadata)
    assert {m["shard_rank"] for m in metadata} == set(range(shards)) and len(metadata) == shards, (
        "Missing or repeated shard"
    )
    cohort = [json.loads(line) for line in (ROOT / "datasets" / f"{cfg['cohort']}.jsonl").read_text().splitlines()]
    expected = set()
    for task in {r["task"] for r in cohort}:
        g = [r for r in cohort if r["task"] == task]
        if cfg["limit_per_task"]:
            g = g[: cfg["limit_per_task"]]
        expected.update(r["sample_id"] for r in g)
    assert len(records) == len(expected) * len(cfg["methods"]) * cfg["repeats"], "Missing/extra observations"
    assert {(r["sample_id"], r["config"], r["repeat"]) for r in records} == {
        (sid, c, rep) for sid in expected for c in cfg["methods"] for rep in range(cfg["repeats"])
    }, "Incomplete method/repeat coverage"
    rows, pairs = aggregate(records, next(iter(profiles)))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metrics.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.output / "output_agreement.json").write_text(json.dumps(pairs, indent=2) + "\n")
    with (args.output / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
