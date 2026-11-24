"""Render the reference linear-B64 bar plots with correct per-cell head labels."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    data = json.loads(args.metrics.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    colors = ["#0072B2", "#00836B"]
    names = ["base_b64", "corpusfree_ratio128"]
    tasks = ["gsm8k", "math-500"]
    x = np.arange(2)
    width = 0.33
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.subplots_adjust(left=0.075, right=0.97, top=0.86, bottom=0.20, wspace=0.28, hspace=0.46)
        for row, profile in enumerate(["c2_fp16", "c2_bf16"]):
            for col, metric in enumerate(["tpf", "official_accuracy"]):
                ax = axes[row, col]
                isacc = metric != "tpf"
                ax.set_title(
                    profile.upper().replace("_", " ") + (" — Accuracy" if isacc else " — TPF"),
                    loc="left",
                    fontweight="bold",
                    fontsize=16,
                )
                for i, config in enumerate(names):
                    rs = [
                        next(r for r in data if (r["profile"], r["task"], r["config"]) == (profile, task, config))
                        for task in tasks
                    ]
                    vals = [r[metric] * (100 if isacc else 1) for r in rs]
                    bars = ax.bar(x + (i - 0.5) * width, vals, width, color=colors[i], zorder=3)
                    for b, r, v in zip(bars, rs, vals):
                        ax.text(
                            b.get_x() + b.get_width() / 2,
                            v - 2 if isacc else v + 0.12,
                            f"{v:.2f}%" if isacc else f"{v:.3f}",
                            ha="center",
                            va="top" if isacc else "bottom",
                            fontsize=12,
                            fontweight="bold",
                            color="white" if isacc else "#17344D",
                        )
                ax.set_ylim(0, 100 if isacc else 10.5)
                ax.set_ylabel("Accuracy (%)" if isacc else "Tokens / encoder call")
                ax.set_xticks(x, ["GSM8K (N=128)", "MATH-500 (N=64)"])
                ax.grid(axis="y", color="#DDE5EC", zorder=0)
                ax.set_axisbelow(True)
        fig.legend(
            [Patch(color=c) for c in colors],
            ["Nemotron linear B64", "NemoTreeon Diffusion"],
            loc="upper center",
            ncol=2,
            frameon=False,
            fontsize=15,
        )
        fig.text(
            0.075,
            0.105,
            "FP16: FP32 accumulation/output head. BF16: native BF16 head. Same bundled LoRA; greedy; cap4096.",
            fontsize=11,
            color="#526777",
        )
        fig.text(
            0.075,
            0.074,
            "Acc = original repository scorer / all questions (EOS not required). TPF includes prefill, draft and verification.",
            fontsize=11,
            color="#526777",
        )
        fig.text(
            0.075,
            0.043,
            "Existing C2 descriptive comparison. Outputs can differ; these point estimates do not establish quality equivalence.",
            fontsize=11,
            color="#526777",
        )
        for ext in ["pdf", "svg", "png"]:
            fig.savefig(args.output / f"NemoTreeon_Results.{ext}", dpi=180, facecolor="white")
        plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
