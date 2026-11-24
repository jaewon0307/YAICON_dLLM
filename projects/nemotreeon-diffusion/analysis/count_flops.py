"""Reconstruct per-request model matmul FLOPs from the frozen generation traces."""

import csv
import gzip
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT
OUT = ROOT / "results/flops"
MODEL = Path(os.environ.get("NEMOTREEON_MODEL_DIR", ROOT / "models/Nemotron-Labs-Diffusion-8B"))
LINEAR = "base_b64"
QTREE = "lazy128_h64_k8"
NEMOTREE = "corpusfree_ratio128"
METHODS = {LINEAR, QTREE, NEMOTREE}
PROFILES = (("c2_fp16", "c2"), ("c2_bf16", "c2"), ("r1_fp32", "r1"))


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    from transformers import AutoTokenizer

    sys.path.insert(0, str(PACKAGE / "upstream"))
    from evaluate import TASKS

    cfg = json.loads((MODEL / "config.json").read_text())
    adapter = json.loads((MODEL / "linear_spec_lora/adapter_config.json").read_text())
    layers = cfg["num_hidden_layers"]
    hidden, intermediate = cfg["hidden_size"], cfg["intermediate_size"]
    head_dim = cfg["head_dim"]
    query, key = cfg["num_attention_heads"] * head_dim, cfg["num_key_value_heads"] * head_dim
    backbone = 2 * layers * hidden * (2 * query + 2 * key + 3 * intermediate)
    assert adapter["target_modules"] == ["o_proj"] and not adapter["rank_pattern"]
    lora = 2 * layers * adapter["r"] * (query + hidden)
    vocab_head = 2 * hidden * cfg["vocab_size"]
    attention = 4 * layers * query  # QK^T plus AV, per query/key pair over all query heads.
    transition = 2 * 63 * 8 * 8 * 128
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=True)
    lengths = {}
    for cohort in ("c2", "r1"):
        for line in (PACKAGE / f"datasets/{cohort}.jsonl").read_text().splitlines():
            row = json.loads(line)
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": TASKS[row["prompt_spec"]].instruction + row["question"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            lengths[cohort, row["sample_id"]] = len(tokenizer(prompt, verbose=False).input_ids)

    model_constants = dict(
        backbone_flops_per_new_position=backbone,
        lora_flops_per_draft_position=lora,
        head_flops_per_position=vocab_head,
        attention_flops_per_query_key_pair=attention,
        transition_bmm_flops_per_nemotree_round=transition,
    )

    def count(row, prefix):
        config = row["config"]
        linear = config == LINEAR
        cycles = row["cycles"]
        assert row["nfe"] == 1 + 2 * len(cycles)
        assert row["num_tokens"] == 1 + sum(c["committed"] for c in cycles)
        assert sum(c["draft_nfe"] for c in cycles) == (len(cycles) if linear else max(0, len(cycles) - 1))
        init = prefix * backbone + vocab_head
        prefill = init + attention * (prefix * (prefix + 1) // 2)
        draft = verify = verify_without_attention = verify_min_attention = 0
        draft_positions = verify_positions = 0
        for c in cycles:
            d = c.get("draft_width", 64)
            v = c.get("packed_positions", c["verified_positions"])
            assert d == 64 and v == c["verified_positions"] == (64 if linear else 128)
            # The baseline projects all draft positions. The tree draft skips the seed's head.
            draft += d * (backbone + lora) + (d if linear else d - 1) * vocab_head
            draft += attention * d * (prefix + d)
            verify_without_attention += v * (backbone + vocab_head)
            # Lower count: logical causality for B64, prefix+self lower bound for tree.
            verify_min_attention += attention * (v * prefix + (v * (v + 1) // 2 if linear else v))
            verify += attention * v * (prefix + v)
            draft_positions += d
            verify_positions += v
            prefix += c["committed"]
        build = transition * len(cycles) if config == NEMOTREE else 0
        return dict(
            prefill=prefill,
            draft=draft,
            verify=verify_without_attention + verify,
            build=build,
            verify_min_attention=verify_without_attention + verify_min_attention,
            draft_positions=draft_positions,
            verify_positions=verify_positions,
            rounds=len(cycles),
        )

    detailed, summary = [], []
    for profile, cohort in PROFILES:
        grouped = defaultdict(dict)
        with gzip.open(PACKAGE / f"raw/{profile}.jsonl.gz", "rt") as stream:
            for line in stream:
                row = json.loads(line)
                if row["config"] in METHODS:
                    key = (row["task"], row["sample_id"], row["repeat"])
                    grouped[key][row["config"]] = row
        comparisons = (LINEAR, QTREE) if cohort == "c2" else (QTREE,)
        for baseline in comparisons:
            identical = defaultdict(lambda: True)
            totals = defaultdict(int)
            for (task, sample, repeat), pair in grouped.items():
                assert len(pair) == (3 if cohort == "c2" else 2)
                identical[task, sample] &= pair[baseline]["token_ids"] == pair[NEMOTREE]["token_ids"]
                totals[task, sample] += 1
            assert set(totals.values()) == {2}
            for (task, sample, repeat), pair in grouped.items():
                prompt_len = lengths[cohort, sample]
                costs = [count(pair[method], prompt_len) for method in (baseline, NEMOTREE)]
                row = dict(
                    profile=profile,
                    task=task,
                    sample_id=sample,
                    repeat=repeat,
                    baseline=baseline,
                    prompt_tokens=prompt_len,
                    identical_both_repeats=identical[task, sample],
                    baseline_tokens=pair[baseline]["num_tokens"],
                    nemotreeon_tokens=pair[NEMOTREE]["num_tokens"],
                )
                for label, cost in zip(("baseline", "nemotreeon"), costs):
                    for phase, value in cost.items():
                        row[f"{label}_{phase}"] = value
                    row[f"{label}_total"] = cost["prefill"] + cost["draft"] + cost["verify"] + cost["build"]
                    row[f"{label}_total_low"] = (
                        cost["prefill"] + cost["draft"] + cost["verify_min_attention"] + cost["build"]
                    )
                detailed.append(row)
            for task in sorted({key[0] for key in grouped}):
                full = [
                    r for r in detailed if r["profile"] == profile and r["baseline"] == baseline and r["task"] == task
                ]
                for matched in (True, False):
                    selected = [r for r in full if r["identical_both_repeats"]] if matched else full
                    if not selected:
                        continue

                    def total(column):
                        return sum(r[column] for r in selected)

                    def percent(num, den):
                        return 100 * (num / den - 1)

                    if matched:
                        assert total("baseline_tokens") == total("nemotreeon_tokens")
                    groups = dict(
                        profile=profile,
                        task=task,
                        baseline=baseline,
                        cohort="exact_output_both_repeats" if matched else "all_requests",
                        questions=len(selected) // 2,
                        full_questions=len(full) // 2,
                    )
                    for label in ("baseline", "nemotreeon"):
                        groups[f"{label}_tf_per_request"] = total(f"{label}_total") / (len(selected) * 1e12)
                        for phase in ("prefill", "draft", "verify", "build"):
                            groups[f"{label}_{phase}_tf_per_request"] = total(f"{label}_{phase}") / (
                                len(selected) * 1e12
                            )
                    groups.update(
                        total_flops_delta_pct=percent(total("nemotreeon_total"), total("baseline_total")),
                        decode_flops_delta_pct=percent(
                            total("nemotreeon_total") - total("nemotreeon_prefill"),
                            total("baseline_total") - total("baseline_prefill"),
                        ),
                        attention_low_delta_pct=percent(total("nemotreeon_total_low"), total("baseline_total")),
                        attention_high_delta_pct=percent(total("nemotreeon_total"), total("baseline_total_low")),
                        round_delta_pct=percent(total("nemotreeon_rounds"), total("baseline_rounds")),
                        flops_per_token_delta_pct=percent(
                            total("nemotreeon_total") / total("nemotreeon_tokens"),
                            total("baseline_total") / total("baseline_tokens"),
                        ),
                    )
                    summary.append(groups)
    OUT.mkdir(parents=True, exist_ok=False)
    write_csv("per_request_flops.csv", detailed)
    write_csv("summary.csv", summary)
    (OUT / "model_constants.json").write_text(json.dumps(model_constants, indent=2) + "\n")
    for row in summary:
        if row["cohort"].startswith("exact"):
            print(
                row["profile"],
                row["task"],
                row["baseline"],
                row["questions"],
                f"{row['baseline_tf_per_request']:.1f}→{row['nemotreeon_tf_per_request']:.1f} TFLOP",
                f"{row['total_flops_delta_pct']:+.2f}%",
                f"rounds {row['round_delta_pct']:+.2f}%",
            )


if __name__ == "__main__":
    main()
