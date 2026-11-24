"""Question-level aggregation shared by offline replay and fresh portable runs."""

from collections import defaultdict
from statistics import mean


def aggregate(records, profile="fresh"):
    grouped = defaultdict(list)
    for r in records:
        grouped[r["task"], r["config"], r["sample_id"]].append(r)
    by_method = defaultdict(list)
    outputs = {}
    for (task, config, sid), group in grouped.items():
        repeats = [r["repeat"] for r in group]
        assert len(set(repeats)) == len(repeats), (task, config, sid)
        g = sorted(group, key=lambda r: r["repeat"])
        first = g[0]
        stable = all(r["token_ids"] == first["token_ids"] for r in g)
        by_method[task, config].append(
            dict(
                tokens=mean(r["num_tokens"] for r in g),
                nfe=mean(r["nfe"] for r in g),
                seconds=mean(r["seconds"] for r in g),
                correct=first["correct"],
                eos=first["eos"],
                stable=stable,
                rounds=mean(len(r["cycles"]) for r in g),
            )
        )
        outputs[task, config, sid] = first["token_ids"]
    result = []
    for (task, config), g in sorted(by_method.items()):
        nt = sum(x["tokens"] for x in g)
        nf = sum(x["nfe"] for x in g)
        sec = sum(x["seconds"] for x in g)
        result.append(
            dict(
                profile=profile,
                task=task,
                config=config,
                questions=len(g),
                tokens=nt,
                nfe=nf,
                seconds=sec,
                tpf=nt / nf,
                tokens_per_second=nt / sec,
                official_accuracy=sum(x["correct"] for x in g) / len(g),
                official_complete_accuracy=sum(x["correct"] and x["eos"] for x in g) / len(g),
                caps=sum(not x["eos"] for x in g),
                repeat_output_instability=sum(not x["stable"] for x in g),
            )
        )
    pairs = []
    for task in sorted({r["task"] for r in records}):
        cf = {sid: out for (t, c, sid), out in outputs.items() if t == task and c == "corpusfree_ratio128"}
        for config in sorted({r["config"] for r in records} - {"corpusfree_ratio128"}):
            base = {sid: out for (t, c, sid), out in outputs.items() if t == task and c == config}
            common = set(cf) & set(base)
            if common:
                pairs.append(
                    dict(
                        task=task,
                        baseline=config,
                        questions=len(common),
                        identical_outputs=sum(cf[s] == base[s] for s in common),
                    )
                )
    return result, pairs
