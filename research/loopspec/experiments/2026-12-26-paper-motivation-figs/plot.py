"""Rebuild all figures from the adjacent CSVs using matplotlib and numpy."""

from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
DARK = "#172E48"
GRAY = "#4C647B"
TEAL = "#087F82"
GOLD = "#CD6026"
BLUE = "#315EAF"
VIOLET = "#8B4A90"
PALE = "#C6D9E9"
MODELS = {
    "ouro26": "Ouro-2.6B-Thinking",
    "dory": "Dory 1.0-4B",
    "huginn": "Huginn-3.5B",
    "raven": "Raven-Llama-3.2",
}
COLORS = [TEAL, GOLD, BLUE, VIOLET]
KINDS = ["K", "V", "Hidden"]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#C3CFD8",
        "text.color": DARK,
        "axes.labelcolor": DARK,
        "axes.titlecolor": DARK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "lines.linewidth": 2.3,
    }
)


def read(name):
    with (HERE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def write(name, labels, rows):
    with (HERE / (name + ".csv")).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(labels.split())
        w.writerows(rows)


def finish(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / f"{name}.{ext}",
            dpi=360,
            bbox_inches="tight",
            pad_inches=0.16,
            metadata={"Creator": "SGLang • MT-Bench / HumanEval"},
        )
    plt.close(fig)


def frame(ax):
    ax.grid(axis="y", color="#E0E7ED", lw=0.85)
    ax.tick_params(pad=6)


def a():
    data = {}
    summary = []
    for key in MODELS:
        raw = read("A_" + key)
        depth = max(int(x["loop_j"]) for x in raw)
        layers = max(int(x["layer"]) for x in raw)
        shape = (3, layers, depth, depth, 2)
        table = np.full(shape, np.nan)
        for x in raw:
            index = (
                KINDS.index(x["tensor"]),
                int(x["layer"]) - 1,
                int(x["loop_i"]) - 1,
                int(x["loop_j"]) - 1,
            )
            assert np.isnan(table[index]).all()
            table[index] = [float(x["cosine"]), float(x["relative_l2"])]
        assert np.isfinite(table).all() and np.all(table[..., 1] >= 0)
        np.testing.assert_allclose(
            table[..., 0], table[..., 0].swapaxes(-1, -2), atol=1e-5
        )
        np.testing.assert_allclose(
            table[..., 0].diagonal(axis1=-2, axis2=-1), 1, atol=1e-5
        )
        np.testing.assert_allclose(
            table[..., 1].diagonal(axis1=-2, axis2=-1), 0, atol=1e-5
        )
        data[key] = table
        for i, k in enumerate(KINDS):
            for sl, label in [(slice(0, 2), "1-2"), (slice(2, None), "3+")]:
                summary.append(
                    [key, k, label, 1, depth, *table[i, sl, 0, -1].mean(axis=0)]
                )
    write("A_depth", "model tensor layers loop_i loop_j cosine relative_l2", summary)
    for metric, field in enumerate(["cosine", "relative_l2"]):
        label = ["Cosine similarity", "Relative L2 distance"][metric]
        fig, axs = plt.subplots(2, 2, figsize=(11, 6.8))
        fig.subplots_adjust(wspace=0.23, hspace=0.47, top=0.85, bottom=0.11)
        for ax, (key, table) in zip(axs.flat, data.items()):
            x = np.arange(1, table.shape[1] + 1)
            if key == "ouro26":
                ax.axvspan(0.5, 2.5, color="#FAE4CA")
            for i, (kind, color) in enumerate(zip(KINDS, COLORS)):
                ax.plot(
                    x,
                    table[i, :, 0, -1, metric],
                    color=color,
                    label=["Keys", "Values", "Hidden states"][i],
                    marker="o",
                    ms=3 if len(x) > 10 else 5,
                    markevery=1 if len(x) < 21 else 3,
                )
            frame(ax)
            ax.set_title(
                MODELS[key] + "   ·   1 vs " + str(table.shape[2]), loc="left", pad=9
            )
            ax.set_xlim(0.5, len(x) + 0.5)
            ax.set_xticks(
                x
                if len(x) < 10
                else [1, 5, 10, 15, 20]
                if len(x) == 20
                else [1, 8, 16, 24, 32, 40, 48]
            )
            if metric == 0:
                ax.set_ylim(top=1.035)
            if ax in axs[:, 0]:
                ax.set_ylabel(label)
            if ax in axs[1]:
                ax.set_xlabel("Recurrent block layer")
        fig.legend(
            *axs[0, 0].get_legend_handles_labels(),
            loc="upper center",
            ncol=3,
            bbox_to_anchor=(0.5, 1),
        )
        finish(fig, "A_layers_" + field)
        fig, axs = plt.subplots(3, 4, figsize=(11.8, 8.3))
        fig.subplots_adjust(
            wspace=0.19, hspace=0.26, left=0.08, right=0.92, top=0.93, bottom=0.09
        )
        maximum = (
            1
            if metric == 0
            else max(t[..., 1].mean(axis=1).max() for t in data.values())
        )
        for col, (key, table) in enumerate(data.items()):
            n = table.shape[2]
            ticks = np.array([1, 2, 3, 4] if n == 4 else [1, 8, 16, 24, 32])
            for i in range(3):
                ax = axs[i, col]
                val = table[i, ..., metric].mean(axis=0)
                im = ax.imshow(
                    val,
                    vmin=0,
                    vmax=maximum,
                    cmap="viridis" if metric == 0 else "magma_r",
                    interpolation="nearest",
                )
                ax.set_xticks(ticks - 1, ticks)
                ax.set_yticks(ticks - 1, ticks)
                ax.tick_params(labelsize=9)
                if i == 0:
                    ax.set_title(MODELS[key], fontsize=11.5, pad=10)
                if col == 0:
                    ax.set_ylabel(
                        ["Keys", "Values", "Hidden states"][i] + "  ·  Loop i",
                        fontweight="bold",
                    )
                if i == 2:
                    ax.set_xlabel("Loop j")
                if n == 4:
                    for (r, c), value in np.ndenumerate(val):
                        color = (
                            "white"
                            if (value < 0.54 if metric == 0 else value > maximum * 0.45)
                            else DARK
                        )
                        ax.text(
                            c,
                            r,
                            f"{value:.2f}",
                            ha="center",
                            va="center",
                            fontsize=9,
                            color=color,
                        )
        cb = fig.colorbar(im, cax=fig.add_axes([0.936, 0.17, 0.014, 0.68]))
        cb.set_label(label, labelpad=10)
        cb.outline.set_visible(False)
        finish(fig, "A_loops_" + field)


def b():
    summary = []
    for key, fixlen, fixbs in [("ouro26", 1024, 8), ("dory", 2048, 16)]:
        raw = read("B_" + key + "_full")
        points = {}
        for x in raw:
            coord = (int(x["batch"]), int(x["context"]))
            points.setdefault(coord, []).append(x)
        panels = [
            ("B1", fixlen, [1, 2, 4, 8, 16, 32]),
            ("B2", fixbs, [256, 512, 1024, 2048, 4096]),
        ]
        if key == "ouro26":
            panels.extend(
                [("B1", 2048, [1, 2, 4, 8, 16]), ("B2", 16, [256, 512, 1024, 2048])]
            )
        for name, fixed, ticks in panels:
            series = []
            for tick in ticks:
                bs, n = (tick, fixed) if name == "B1" else (fixed, tick)
                records = points[bs, n]
                assert len(records) == 30 and {int(x["rep"]) for x in records} == set(
                    range(30)
                )
                values = np.array(
                    [
                        [float(r[k]) for k in ["attention_ms", "other_ms", "total_ms"]]
                        for r in records
                    ]
                )
                assert (values > 0).all()
                np.testing.assert_allclose(
                    values[:, 0] + values[:, 1], values[:, 2], atol=1e-6
                )
                # Paired median: average the two central total-time observations.
                attn, other, total = values[np.argsort(values[:, 2])[14:16]].mean(0)
                mem = int(records[0]["logical_kv_bytes"])
                if not series:
                    base = mem
                ratio = mem / base
                series.append([attn, other, total, ratio, 100 * attn / total])
                summary.append(
                    [
                        key,
                        name,
                        bs,
                        n,
                        mem,
                        ratio,
                        attn,
                        other,
                        total,
                        100 * attn / total,
                        *np.percentile(values[:, 2], [25, 75]),
                    ]
                )
            fig, ax = plt.subplots(figsize=(8.0, 4.85))
            fig.subplots_adjust(top=0.79, bottom=0.15, left=0.1, right=0.98)
            frame(ax)
            x = np.arange(len(ticks))
            attn, other, total, ratio, share = np.array(series).T
            ax.bar(x, attn, 0.67, color=TEAL, label="Attention")
            ax.bar(x, other, 0.67, bottom=attn, color=PALE, label="Other")
            ymax = total.max()
            for j in x:
                ax.text(
                    j,
                    total[j] + ymax * 0.022,
                    f"{ratio[j]:g}×  ·  {share[j]:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=10.5,
                    weight="bold",
                )
            ax.set_ylim(0, ymax * 1.16)
            ax.set_xticks(x, [str(i) for i in ticks])
            ax.set_ylabel("Decode time (ms / step)")
            ax.set_xlabel(
                "Batch size (lanes)" if name == "B1" else "Context length (tokens)",
                labelpad=9,
            )
            note = f"{fixed:,} tokens" if name == "B1" else f"Batch size {fixed}"
            fig.text(
                0.10, 0.94, MODELS[key] + "   ·   " + note, fontsize=14, weight="bold"
            )
            fig.text(
                0.10,
                0.866,
                "Labels show relative KV reads and attention time share.",
                color=GRAY,
                fontsize=10.5,
            )
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="upper right",
                bbox_to_anchor=(1, 0.999),
                ncol=2,
                columnspacing=1,
            )
            finish(fig, f"{name}_{key}_{fixed}")
    write(
        "B_summary",
        "model sweep batch context kv_bytes kv_ratio attention_ms other_ms total_ms attention_pct p25_ms p75_ms",
        summary,
    )


def c():
    fig, axs = plt.subplots(2, 3, figsize=(12.8, 6.4))
    fig.subplots_adjust(
        left=0.065, right=0.983, top=0.86, bottom=0.105, wspace=0.25, hspace=0.5
    )
    summary = []
    for index, key in enumerate(MODELS):
        raw = read("C_" + key)
        depth = max(int(r["loop"]) for r in raw)
        series = []
        for step in range(1, depth + 1):
            r = [x for x in raw if int(x["loop"]) == step]
            assert len(r) == 80 and len({x["prompt"] for x in r}) == 80
            n = sum(int(x["tokens"]) for x in r)
            rates = [
                sum(float(x[k]) for x in r) / n
                for k in ["top1_hits", "top5_hits", "overlap_sum"]
            ]
            assert 0 <= rates[0] <= rates[1] <= 1 and 0 <= rates[2] <= 1.000001
            summary.append([key, step, n, *rates])
            series.append(rates)
        np.testing.assert_allclose(series[-1], 1, atol=1e-5)
        for j, ax in enumerate(axs[index // 2]):
            x = np.arange(1, depth + 1)
            ax.plot(
                x,
                np.array(series)[:, j] * 100,
                label=MODELS[key],
                color=COLORS[index],
                marker=["o", "s", "D", "^"][index],
                markevery=1 if depth == 4 else [0, 3, 7, 11, 15, 19, 23, 27, 31],
                ms=5 if depth == 4 else 4,
                fillstyle="none" if index % 2 else "full",
                linestyle="--" if index % 2 else "-",
            )
            ax.set_xticks(x if depth == 4 else [1, 4, 8, 12, 16, 20, 24, 28, 32])
            ax.set_ylim(
                ([90, 99.4, 90] if depth == 4 else [30, 60, 30])[j],
                100.05 if depth == 4 and j == 1 else 100.6 if depth == 4 else 104,
            )
            if index % 2 == 0:
                frame(ax)
                ax.set_xlabel("Loop")
                ax.set_title(
                    ["Top-1 agreement", "Top-5 hit rate", "Sampling overlap"][j],
                    loc="left",
                    pad=9,
                )
                ax.yaxis.set_major_formatter(
                    PercentFormatter(100, decimals=1 if depth == 4 and j == 1 else 0)
                )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="--" if i % 2 else "-",
                color=COLORS[i],
                marker=["o", "s", "D", "^"][i],
                label=name,
            )
            for i, name in enumerate(MODELS.values())
        ],
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 1.01),
    )
    finish(fig, "C_next_token")
    write("C_summary", "model loop tokens top1 top5 overlap", summary)


def d():
    summary = []
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.65), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.15, top=0.74, wspace=0.085)
    fig.text(
        0.075, 0.942, "Ouro-2.6B-Thinking   ·   HumanEval", fontsize=15, weight="bold"
    )
    fig.text(
        0.075,
        0.862,
        "164 prompts   /   512-token limit   /   Verify width 8   /   Includes the correction or bonus token",
        color=GRAY,
        fontsize=11,
    )
    for ax, mode in zip(axs, ["greedy", "sampling"]):
        frame(ax)
        ax.set_title(
            "Greedy" if mode == "greedy" else "Sampling   ·   T = 1, top-p = 0.7",
            loc="left",
            pad=10,
        )
        x = np.arange(1, 9)
        for i, (kind, title, color) in enumerate(
            [("DFLASH", "Pure DFlash2", BLUE), ("LCSH", "LCSH (with DFlash2)", GOLD)]
        ):
            raw = [r for r in read("D_" + kind) if r["mode"] == mode]
            assert len(raw) == 164 * 8 and {int(r["width"]) for r in raw} == {8}
            counts = np.zeros(8, dtype=int)
            for q in range(164):
                rows = [r for r in raw if int(r["request"]) == q]
                assert [int(r["accept_length"]) for r in rows] == list(x)
                assert sum(int(r["count"]) for r in rows) == int(rows[0]["cycles"])
                counts += [int(r["count"]) for r in rows]
            p = 100 * counts / counts.sum()
            mean = (p * x).sum() / 100
            ax.bar(
                x + (i - 0.5) * 0.39,
                p,
                width=0.36,
                color=color,
                label=f"{title}   ·   E[AL] = {mean:.2f}",
            )
            for k in range(8):
                summary.append([kind, mode, k + 1, counts[k], counts.sum(), p[k], mean])
        ax.set_xticks(x)
        ax.set_xlabel("Tokens committed per verify")
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.legend(loc="upper left", fontsize=10, handlelength=1.2)
    axs[0].set_ylabel("Share of verify cycles")
    axs[0].set_ylim(0, max(r[5] for r in summary) * 1.48)
    finish(fig, "D_accept_length")
    write(
        "D_summary",
        "method mode accept_length count cycles percentage mean_al",
        summary,
    )


if __name__ == "__main__":
    for fn in (a, b, c, d):
        fn()
        print(fn.__name__, "validated", flush=True)
