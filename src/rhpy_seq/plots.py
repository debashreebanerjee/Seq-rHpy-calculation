"""Static figures (matplotlib) saved to figures/.  Colours: validated categorical order
(blue, orange, aqua, ...), recessive grid, 2 px lines, legends for >= 2 series."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _fig(w=7, h=4.5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(w, h), facecolor=SURFACE)
    return plt, fig, ax


def plot_switching(path, r_in=4.55, r_out=4.75):
    from .switching import switching_weight, switching_weight_derivative
    plt, fig, ax = _fig()
    d = np.linspace(4.2, 5.1, 2000)
    ax.plot(d, (d <= r_in).astype(float), color=SERIES[1], lw=2, label="hard cutoff at 4.55 Å (step)")
    ax.plot(d, switching_weight(d), color=SERIES[0], lw=2, label="Eq. 2 switch, 4.55–4.75 Å (C¹)")
    ax.plot(d, switching_weight(d, kind="quintic_c2"), color=SERIES[2], lw=2, ls="--", label="quintic alternative (C², not the paper's)")
    ax.axvspan(r_in, r_out, color=GRID, alpha=0.6, lw=0)
    ax.text(4.65, 1.04, "transition\nregion", ha="center", va="bottom", color=INK2, fontsize=8)
    _style(ax, "Switching weight w(d) versus a hard contact cutoff", "heavy-atom distance d (Å)", "weight w(d)")
    ax.set_ylim(-0.05, 1.2)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    plt2, fig2, ax2 = _fig()
    ax2.plot(d, switching_weight_derivative(d), color=SERIES[0], lw=2, label="cubic dw/dd")
    ax2.plot(d, switching_weight_derivative(d, kind="quintic_c2"), color=SERIES[2], lw=2, ls="--", label="quintic dw/dd")
    _style(ax2, "First derivative: continuous (zero) at 4.55 and 4.75 Å", "d (Å)", "dw/dd (1/Å)")
    ax2.legend(frameon=False, fontsize=8)
    fig2.tight_layout()
    fig2.savefig(Path(path).with_name(Path(path).stem + "_derivative.png"), dpi=160, facecolor=SURFACE)
    plt2.close(fig2)


def plot_pr_from_chains(chains, models, key_fmt, task_fn, title, path):
    from sklearn.metrics import average_precision_score, precision_recall_curve
    plt, fig, ax = _fig()
    prev = None
    for k, m in enumerate(models):
        y = np.concatenate([task_fn(c["res_cls"][c["res_known"]]) for c in chains])
        s = np.concatenate([c[key_fmt.format(m)][c["res_known"]].astype(np.float64) for c in chains])
        if y.sum() == 0:
            continue
        p, r, _ = precision_recall_curve(y, s)
        step = max(1, len(p) // 4000)
        ax.plot(r[::step], p[::step], color=SERIES[k], lw=2, label=f"{m} (AP={average_precision_score(y, s):.3f})")
        prev = y.mean()
    if prev is not None:
        ax.axhline(prev, color=INK2, lw=1, ls=":", label=f"prevalence {prev:.3f}")
    _style(ax, title, "recall", "precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_metric_bars(df, label_col, metrics, title, path):
    plt, fig, ax = _fig(8, 4.5)
    x = np.arange(len(df))
    wbar = 0.8 / max(1, len(metrics))
    for k, m in enumerate(metrics):
        vals = df[m].astype(float).to_numpy()
        ax.bar(x + k * wbar - 0.4 + wbar / 2, vals, width=wbar - 0.02, color=SERIES[k], label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(df[label_col].astype(str), rotation=20, ha="right")
    _style(ax, title, "", "score")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, ncol=min(4, len(metrics)))
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_weight_calibration(df, path):
    plt, fig, ax = _fig(5.5, 5)
    for k, (m, g) in enumerate(df.groupby("method")):
        ax.plot(g.mean_predicted, g.observed_frequency, marker="o", ms=5, color=SERIES[k], lw=2, label=f"method {m}")
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":", label="ideal")
    _style(ax, "Expected-weight calibration (S2 validation)", "mean predicted E[w]", "mean true w(d)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
