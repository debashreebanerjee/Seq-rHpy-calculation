"""Figures for the probabilistic strip smoothing (PNG 300 dpi + PDF).

Every figure says in its title whether it shows ACTUAL structural distances (S2 structures) or
SEQUENCE-ONLY predictions.  Colours: Method A blue, B orange, D aqua (validated categorical
slots 1-3); references in grey.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from .config import P
from .probsmooth_apply import FILES, bin_edges, bin_integrated_weights, invert_strip_weight
from .switching import switching_weight

COL = dict(A="#2a78d6", B="#eb6834", D="#1baf7a", ref="#898781", ink="#0b0b0b", ink2="#52514e", grid="#e1e0d9",
           axis="#c3c2b7", strip="#f3f2ee")
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
NAMES = dict(A="A: S2 mean weight", B="B: direct regression", D="D: 4-bin distribution")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": COL["axis"],
                         "axes.labelcolor": COL["ink"], "xtick.color": COL["ink2"], "ytick.color": COL["ink2"],
                         "axes.titlesize": 10, "axes.titleweight": "normal", "legend.frameon": False})
    return plt


def _style(ax, grid_y=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_y:
        ax.yaxis.grid(True, color=COL["grid"], linewidth=0.6)
        ax.set_axisbelow(True)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return str(path)


def fig1_switching_function(path, kind="charmm_cubic"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    d = np.linspace(4.40, 4.90, 1001)
    ax.axvspan(4.55, 4.75, color=COL["strip"], zorder=0)
    for e in bin_edges(4):
        ax.axvline(e, color=COL["axis"], linewidth=0.6, zorder=1)
    ax.plot(d, switching_weight(d, kind=kind), color=COL["ink"], linewidth=2, zorder=3)
    for x in (4.60, 4.65, 4.70):
        y = float(switching_weight(x, kind=kind))
        ax.plot([x], [y], "o", color=COL["ink"], markersize=4, zorder=4)
        ax.annotate(f"w({x:.2f}) = {y:.3f}", (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8,
                    color=COL["ink2"])
    ax.set_xlabel("Heavy-atom distance d (Å)")
    ax.set_ylabel("Switching weight w(d)")
    ax.set_ylim(-0.03, 1.08)
    ax.text(4.41, 0.06, "w = 1 for d ≤ 4.55 Å\nw = 0 for d ≥ 4.75 Å", fontsize=8, color=COL["ink2"])
    ax.set_title("Analytical switching function, fixed-cutoff adaptation\n"
                 "w(d) = 1 − 3t² + 2t³, t = (d − 4.55)/0.20  (paper: atom-type-dependent r_m, r_e = r_m + 0.2 Å)",
                 fontsize=8.5)
    _style(ax)
    return _save(fig, path)


def fig2_s2_distance_distribution(d, wn, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    m = (d > 4.55) & (d <= 4.75)
    edges = np.linspace(4.55, 4.75, 21)
    h, _ = np.histogram(d[m], bins=edges, weights=wn[m])
    dens = h / (h.sum() * np.diff(edges))
    ax.bar(edges[:-1], dens, width=np.diff(edges) * 0.9, align="edge", color=SEQ[3], label="S2 strip pairs (0.01 Å bins)")
    x = np.linspace(4.55, 4.75, 200)
    ax.plot(x, np.full_like(x, 1 / 0.2), "--", color=COL["ink2"], linewidth=1.2, label="uniform in d")
    r2 = x ** 2 / ((4.75 ** 3 - 4.55 ** 3) / 3)
    ax.plot(x, r2, ":", color=COL["ink"], linewidth=1.4, label="∝ d² (uniform in volume)")
    for e in bin_edges(4)[1:-1]:
        ax.axvline(e, color=COL["axis"], linewidth=0.8)
    ax.set_xlabel("Actual heavy-atom distance d (Å), S2 structures")
    ax.set_ylabel("Probability density (1/Å)")
    ax.set_title(f"ACTUAL structural distances inside the strip (S2 calibration fold, n = {int(m.sum()):,} pairs,\n"
                 "natural-prevalence weights)", fontsize=8.5)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    _style(ax)
    return _save(fig, path)


def fig3_example_distributions(q, true_bin, w_true, path, s4_examples=None, n_per_bin=1, seed=0):
    plt = _plt()
    rng = np.random.default_rng(seed)
    picks = []
    for k in range(q.shape[1] if len(q) else 4):
        idx = np.flatnonzero(true_bin == k)
        if len(idx):
            picks += list(rng.choice(idx, size=min(n_per_bin, len(idx)), replace=False))
    n_s4 = 0 if s4_examples is None else len(s4_examples)
    ncol = 4
    nrow = int(np.ceil((len(picks) + n_s4) / ncol)) or 1
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 2.0 * nrow + 0.4), sharey=True, squeeze=False)
    labels = ["4.55–\n4.60", "4.60–\n4.65", "4.65–\n4.70", "4.70–\n4.75"]
    k = 0
    for i in picks:
        ax = axes.flat[k]
        k += 1
        ax.bar(range(4), q[i], color=COL["D"], width=0.7)
        tb = int(true_bin[i])
        ax.bar([tb], [q[i][tb]], color="none", edgecolor=COL["ink"], linewidth=1.6, width=0.7)
        d = float(invert_strip_weight(np.array([w_true[i]]))[0])
        ax.set_title(f"S2 validation pair\ntrue d = {d:.3f} Å (structure)", fontsize=7.5)
        ax.set_xticks(range(4), labels, fontsize=6.5)
        _style(ax)
    if s4_examples is not None:
        for r in s4_examples.itertuples():
            ax = axes.flat[k]
            k += 1
            ax.bar(range(4), [r.q_bin1, r.q_bin2, r.q_bin3, r.q_bin4], color=COL["D"], width=0.7, alpha=0.75,
                   hatch="////", edgecolor="white")
            ax.set_title(f"S4 {r.chain_uid}: {r.res_i_aa}{r.res_i_seqpos1} {r.atom_i} – {r.res_j_aa}{r.res_j_seqpos1} "
                         f"{r.atom_j}\nsequence only, no true d", fontsize=6.8)
            ax.set_xticks(range(4), labels, fontsize=6.5)
            _style(ax)
    for j in range(k, nrow * ncol):
        axes.flat[j].axis("off")
    axes[0][0].set_ylabel("q_k = P(bin | strip, sequence)")
    fig.suptitle("SEQUENCE-ONLY predicted conditional distance distributions (Method D). "
                 "Black outline = true bin from the S2 structure", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, path)


def fig4_bin_weights(path, kind="charmm_cubic"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    d = np.linspace(4.55, 4.75, 400)
    ax.plot(d, switching_weight(d, kind=kind), color=COL["ink"], linewidth=2, label="w(d)")
    e = bin_edges(4)
    wk = bin_integrated_weights(4, kind)
    for k in range(4):
        ax.hlines(wk[k], e[k], e[k + 1], color=COL["D"], linewidth=3, label="bin average w̄_k (exact integral)"
                  if k == 0 else None)
        top = max(wk[k], float(switching_weight(e[k] + 1e-9, kind=kind)))
        ax.text(0.5 * (e[k] + e[k + 1]), top + 0.03, f"{wk[k]:.4f} ({int(round(wk[k] * 128))}/128)",
                ha="center", fontsize=7.5, color=COL["ink"])
        ax.axvline(e[k], color=COL["axis"], linewidth=0.6)
    ax.axvline(e[-1], color=COL["axis"], linewidth=0.6)
    ax.set_xlabel("Heavy-atom distance d (Å)")
    ax.set_ylabel("Switching weight")
    ax.set_ylim(-0.03, 1.15)
    ax.set_title("Bin-integrated switching weights w̄_k = (1/0.05 Å) ∫ w(d) dd over each bin", fontsize=8.5)
    ax.legend(fontsize=7.5, loc="upper right")
    _style(ax)
    return _save(fig, path)


def fig5_pred_vs_true(SR, path):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
    w = SR["val_w"]
    for ax, m in zip(axes, ("A", "B", "D")):
        p = SR[f"val_{m}"]
        if len(w):
            ax.hist2d(p, w, bins=[np.linspace(0, 1, 26), np.linspace(0, 1, 26)], cmap=_cmap(), cmin=1)
            mae = float(np.abs(p - w).mean())
            ax.text(0.03, 0.93, f"MAE {mae:.3f}\nn = {len(w):,}", transform=ax.transAxes, fontsize=7.5, va="top")
        ax.plot([0, 1], [0, 1], color=COL["ink2"], linewidth=0.8, linestyle="--")
        ax.set_title(NAMES[m], fontsize=8.5, color=COL[m])
        _style(ax, grid_y=False)
    axes[0].set_ylabel("True w(d) (S2 structure)")
    fig.supxlabel("Predicted E[w | strip, sequence] (sequence only)", fontsize=8.5)
    fig.suptitle("S2 validation, true strip pairs: SEQUENCE-ONLY prediction vs ACTUAL structural weight", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, path)


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seqblue", SEQ)


def _ci(s):
    try:
        lo, hi = ast.literal_eval(str(s))
        return float(lo), float(hi)
    except Exception:
        return np.nan, np.nan


def fig6_error_comparison(comp, path):
    plt = _plt()
    metrics = [("strip_weight_mae", "strip_weight_mae_ci95", "Strip weight MAE\n(true strip pairs)"),
               ("strip_weight_rmse", None, "Strip weight RMSE"),
               ("atom_sum_mae", "atom_sum_mae_ci95", "Per-atom summed rHpy1\ncontribution MAE")]
    schemes = [("A", COL["A"]), ("B", COL["B"]), ("D", COL["D"]), ("midpoint_0p5", COL["ref"]),
               ("hard_4p55", "#c3c2b7")]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))
    c = comp.set_index("scheme")
    for ax, (col, cicol, title) in zip(axes, metrics):
        xs, labels = [], []
        for i, (s, colr) in enumerate(schemes):
            if s not in c.index or pd.isna(c.loc[s].get(col, np.nan)):
                continue
            v = float(c.loc[s, col])
            ax.bar(i, v, color=colr, width=0.72, hatch=None if s in ("A", "B", "D") else "////",
                   edgecolor="white" if s not in ("A", "B", "D") else None)
            top = v
            if cicol and cicol in c.columns:
                lo, hi = _ci(c.loc[s, cicol])
                if np.isfinite(lo):
                    ax.errorbar(i, v, yerr=[[max(v - lo, 0)], [max(hi - v, 0)]], color=COL["ink"], capsize=2,
                                linewidth=0.8)
                    top = max(v, hi)
            ax.text(i, top * 1.02, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, color=COL["ink"])
            xs.append(i)
            labels.append({"midpoint_0p5": "w=0.5", "hard_4p55": "no\nstrip"}.get(s, s))
        ax.set_xticks(xs, labels, fontsize=7.5)
        ax.set_title(title, fontsize=8)
        _style(ax)
    fig.suptitle("Smoothing error on S2 VALIDATION (PDB-grouped bootstrap 95% CI); hatched = reference, "
                 "not selectable", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, path)


def make_all(cfg, log=print, s4_examples=4):
    fdir = P(cfg, "figures", "probabilistic_smoothing")
    vdir = P(cfg, "validation_results", "probabilistic_smoothing")
    kind = cfg["SWITCH_FUNCTION"]
    out = [fig1_switching_function(fdir / "fig1_switching_function.png", kind)]
    z = np.load(vdir / "figure_data_s2.npz", allow_pickle=False)
    SR = {k: z[k] for k in z.files}
    out.append(fig2_s2_distance_distribution(SR["cal_d"], SR["cal_wn"], fdir / "fig2_s2_strip_distance_distribution.png"))
    s4ex = None
    part = P(cfg, "s4_probabilistic_smoothing") / f"{FILES['C']}_parts"
    parts = sorted(part.glob("*.parquet")) if part.exists() else []
    if parts and s4_examples:
        C = pd.read_parquet(parts[0])
        if len(C):
            s4ex = C.sample(n=min(s4_examples, len(C)), random_state=cfg["SEED"])
    out.append(fig3_example_distributions(SR["val_q"], SR["val_bin"], SR["val_w"],
                                          fdir / "fig3_example_predicted_distributions.png", s4ex, seed=cfg["SEED"]))
    out.append(fig4_bin_weights(fdir / "fig4_bin_integrated_weights.png", kind))
    out.append(fig5_pred_vs_true(SR, fdir / "fig5_predicted_vs_true_weight_S2_validation.png"))
    comp = pd.read_csv(vdir / "method_comparison.csv")
    out.append(fig6_error_comparison(comp, fdir / "fig6_smoothing_error_comparison.png"))
    log(f"figures written to {fdir}")
    return out
