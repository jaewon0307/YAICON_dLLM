"""Paired single-round timing on fixed prompt KV, using frozen decoder operations."""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
METHODS = ("linear_b64", "q_tree_128", "nemotreeon_128")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=["fp16", "bf16"], required=True)
    parser.add_argument("--prefix", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert "HOME" not in os.environ
    physical_id = os.environ["CUDA_VISIBLE_DEVICES"]
    command = [
        "nvidia-smi",
        "-i",
        physical_id,
        "--query-gpu=name,memory.used,utilization.gpu,driver_version",
        "--format=csv,noheader,nounits",
    ]
    snapshot = subprocess.check_output(command, text=True).strip().split(", ")
    assert int(snapshot[1]) < 256 and int(snapshot[2]) < 5, snapshot

    sys.path.insert(0, str(PACKAGE / "runtime"))
    import torch
    from baseline import Decoder as LinearDecoder
    from common import load_model
    from corpusfree_only_registry_v1 import CONFIGS
    from corpusfree_only_registry_v1 import Decoder as TreeDecoder
    from transformers.cache_utils import DynamicCache

    head = "fp32" if args.dtype == "fp16" else "native"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer = load_model(args.dtype, "bundled", head)
    linear = LinearDecoder(model, True)
    tree_decoder = TreeDecoder(model, True)
    configs = {"q_tree_128": CONFIGS["lazy128_h64_k8"], "nemotreeon_128": CONFIGS["corpusfree_ratio128"]}
    dataset = [json.loads(line) for line in (PACKAGE / "datasets/c2.jsonl").read_text().splitlines()]
    prefix_blocks = ["\n".join(r["question"] for r in dataset[start : start + 48]) for start in (0, 48, 120)]

    @torch.no_grad()
    def profile(prefix_text, sample_index):
        prompt = tokenizer(prefix_text, return_tensors="pt").input_ids[:, : args.prefix].cuda()
        assert prompt.shape[1] == args.prefix
        linear.mode = tree_decoder.mode = None
        linear.set_mode(False)
        base_output = model.encoder(
            input_ids=prompt, past_key_values=DynamicCache(), use_cache=True, use_causal_mask=True
        )
        base_cache = base_output.past_key_values
        seed = model.diffusion_head(base_output.last_hidden_state[:, -1:]).argmax(-1)

        def trial(method, staged):
            # Fork shares prefix tensors; verifier writes only to the fork.
            cache = LinearDecoder.fork_cache(base_cache, 1)
            linear.mode = tree_decoder.mode = None
            torch.cuda.synchronize()
            start = last = time.perf_counter()
            stages = {}

            def finish(name):
                nonlocal last
                if staged:
                    torch.cuda.synchronize()
                    now = time.perf_counter()
                    stages[name] = 1000 * (now - last)
                    last = now

            if method == "linear_b64":
                block = torch.full((1, 64), model.mask_token_id, device=seed.device, dtype=seed.dtype)
                block[:, :1] = seed
                linear.set_mode(True)
                masked = block == model.mask_token_id
                candidate, _ = linear.predict(block, cache)
                block[masked] = candidate[masked]
                finish("draft")
                linear.set_mode(False)
                forward = model.encoder(input_ids=block, past_key_values=cache, use_cache=True, use_causal_mask=True)
            else:
                logits = tree_decoder.draft_logits(seed, cache, 64)
                finish("draft")
                config = configs[method]
                tree = tree_decoder.build_tree(logits, seed, config)
                finish("build_tree")
                block, positions, mask, _ = tree_decoder.tree_pack(tree, args.prefix, config, seed.device)
                finish("pack_tree")
                tree_decoder._mode(False, False)
                forward = model.encoder(
                    input_ids=block,
                    attention_mask=mask,
                    position_ids=positions[None],
                    cache_position=positions,
                    past_key_values=cache,
                    use_cache=True,
                    use_causal_mask=True,
                )
            cache = forward.past_key_values
            finish("verify_encoder")
            target = model.diffusion_head(forward.last_hidden_state).argmax(-1)
            finish("verify_head")
            if method == "linear_b64":
                matched = (target[:, :-1] == block[:, 1:]).long().cumprod(-1).sum(-1).tolist()[0]
                committed = matched + 1
                cache.crop(args.prefix + committed)
            else:
                predictions = target[0].tolist()
                path = [0]
                node = 0
                while predictions[node] in tree["children"][node]:
                    node = tree["children"][node][predictions[node]]
                    path.append(node)
                committed = len(path)
                tree_decoder.compact_cache(cache, args.prefix, path, seed.device)
            finish("accept_and_cache")
            torch.cuda.synchronize()
            assert base_cache.get_seq_length() == args.prefix
            return {
                "method": method,
                "sample": sample_index,
                "mode": "staged" if staged else "whole",
                "total_ms": 1000 * (time.perf_counter() - start),
                "stages_ms": stages,
                "positions": block.shape[1],
                "greedy_emits_without_eos_truncation": committed,
            }

        for method in METHODS:
            for _ in range(3):
                trial(method, False)
        rows = []
        for staged in (False, True):
            for repeat in range(8):
                order = list(METHODS)
                random.Random(1000 * sample_index + repeat).shuffle(order)
                for method in order:
                    row = trial(method, staged)
                    row["repeat"] = repeat
                    rows.append(row)
        return rows

    records = []
    for i, text in enumerate(prefix_blocks):
        records.extend(profile(text, i))
        print(f"{args.dtype}, prefix {args.prefix}: sample {i + 1}/3", flush=True)
    args.output.write_text(
        json.dumps(
            {
                "dtype": args.dtype,
                "head": head,
                "prefix_tokens": args.prefix,
                "gpu_index": physical_id,
                "device_before": snapshot,
                "device_after": subprocess.check_output(command, text=True).strip(),
                "whole_round_excludes_prefill": True,
                "records": records,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
