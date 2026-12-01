"""Plot both measured throughput metrics, retaining invalid/OOM gaps."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from compare_five_systems import NAMES, ORDER

COLORS = {
    "ar": "#6B7280",
    "dflash": "#277DA1",
    "loopcache": "#D97706",
    "fixed": "#8055A5",
    "lcs": "#00856A",
}


def plot(data, output, host):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for column, length in enumerate((2048, 4096)):
        rows = sorted(
            (row for row in data["rows"] if row["length"] == length),
            key=lambda row: row["bs"],
        )
        assert [row["bs"] for row in rows] == [1, 2, 4, 8, 16, 32]
        for index, metric in enumerate(("decode_tokens_s", "e2e_tokens_s")):
            ax = axes[index, column]
            for system in ORDER:
                values, low, high = [], [], []
                for row in rows:
                    cell = row["systems"][system]
                    if cell["status"] != "ok":
                        values.append(float("nan"))
                        low.append(0)
                        high.append(0)
                        continue
                    value = cell[metric]
                    lower, upper = cell["ranges"][metric]
                    assert lower <= value <= upper
                    values.append(value)
                    low.append(value - lower)
                    high.append(upper - value)
                ax.errorbar(
                    [row["bs"] for row in rows],
                    values,
                    yerr=[low, high],
                    color=COLORS[system],
                    label=NAMES[system],
                    marker="o",
                    markersize=4,
                    capsize=3,
                    linewidth=2.5 if system == "lcs" else 1.6,
                )
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8, 16, 32], labels=[1, 2, 4, 8, 16, 32])
            ax.set_ylim(bottom=0)
            ax.set_xlabel("Requested batch size")
            ax.set_ylabel("Output tokens / second")
            metric_name = "Client-wall decode" if index == 0 else "Whole-request E2E"
            ax.set_title(f"Input {length}, output 512 | {metric_name}")
            ax.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle(
        f"Ouro-2.6B-Thinking | {host} | TP=2 | BF16 weights/KV\n"
        "512-token warmup + 3 measured runs; greedy, ignore_eos\n"
        "Medians with min/max whiskers (not confidence intervals); invalid/OOM points omitted",
        fontsize=11,
    )
    fig.supxlabel(
        f"LCS source: {data['source_sha'][:10]}. E2E includes prefill/admission. "
        "LoopCache uses its official numerical/runtime profile.",
        fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg", ".pdf"):
        fig.savefig(output.with_suffix(suffix), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--host", required=True, help="Measured host and physical GPU pair"
    )
    args = parser.parse_args()
    plot(json.loads(args.comparison.read_text()), args.output, args.host)
