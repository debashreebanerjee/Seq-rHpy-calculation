"""Figures that need the full MENV reference output.

Produces Figure 3 (distribution of structure-derived rHpy1), Figure 6 (accuracy of
the sequence-based buried fraction) and Figure 7 (predicted against structure-derived
values).  Run scripts/extract_menv.py and scripts/rsa_analysis.py first; they build
menv_groups.parquet, rsa_joined.parquet and rsa_by_group.csv from menv_results.json
and the predicted-accessibility files.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np, pandas as pd, os
from PIL import Image

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.labelsize": 9.5, "axes.titlesize": 10, "axes.titleweight": "bold",
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "savefig.dpi": 600,
})
OUT = "/home/claude/msfigs/"
R = "/home/claude/work/r2/RESULTS 2"
TEAL = "#1b7f79"; RUST = "#c0532f"; SLATE = "#4a5a66"; GREY = "#b8c2c9"; AMBER = "#d9a441"
BACKBONE = ["AM", "CM", "AP"]


def save(fig, name):
    fig.savefig(OUT + name + ".png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT + name + ".pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ============================== distribution of structure-derived rHpy1
def fig_distribution():
    g = pd.read_parquet("/home/claude/newdata/menv_groups.parquet",
                        columns=["group_type", "rhpy"])
    g["group_type"] = g["group_type"].astype(str)
    stats, order = [], []
    for gt, d in g.groupby("group_type"):
        q = np.percentile(d.rhpy.values, [5, 25, 50, 75, 95])
        stats.append(dict(label=gt, whislo=q[0], q1=q[1], med=q[2], q3=q[3],
                          whishi=q[4], fliers=[]))
        order.append((gt, q[2]))
    order = [gt for gt, _ in sorted(order, key=lambda x: x[1])]
    stats = sorted(stats, key=lambda s: order.index(s["label"]))

    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    bp = ax.bxp(stats, showfliers=False, patch_artist=True, widths=0.62,
                medianprops=dict(color="white", lw=1.3),
                whiskerprops=dict(color="#20262b", lw=0.9),
                capprops=dict(color="#20262b", lw=0.9))
    for patch, s in zip(bp["boxes"], stats):
        patch.set_facecolor(RUST if s["label"] in BACKBONE else TEAL)
        patch.set_edgecolor("#20262b"); patch.set_linewidth(0.6)
    ax.axhline(1.0, color=SLATE, ls=":", lw=1.0)
    ax.text(len(stats) - 0.35, 1.02, "rHpy1 = 1 (as polar as water)", fontsize=7.0,
            color=SLATE, ha="right", va="bottom")
    ax.set_ylabel("Structure-derived rHpy1")
    ax.set_xlabel("Functional-group type (boxes 25\u201375 %, whiskers 5\u201395 %)")
    ax.set_ylim(-0.45, 1.18)
    ax.grid(axis="y", alpha=0.25, lw=0.6); ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=TEAL, label="side-chain groups"),
                       Patch(facecolor=RUST, label="backbone groups")],
              frameon=False, fontsize=7.6, loc="lower right", ncol=2,
              bbox_to_anchor=(1.0, -0.02))
    save(fig, "Fig3_rhpy_distribution")


# ============================== buried fraction: hexbin + per-group accuracy
def fig_buried():
    m = pd.read_parquet("/home/claude/newdata/rsa_joined.parquet",
                        columns=["group_type", "rsa_true", "pal"])
    m["group_type"] = m["group_type"].astype(str)
    t = pd.read_csv("/home/claude/newdata/rsa_by_group.csv")

    fig = plt.figure(figsize=(7.1, 5.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.52, wspace=0.38)

    bins = np.linspace(0, 1, 121)
    for col, (name, sel) in enumerate(
            [("side-chain groups", ~m.group_type.isin(BACKBONE)),
             ("backbone groups (AM, CM, AP)", m.group_type.isin(BACKBONE))]):
        d = m[sel]
        r = np.corrcoef(d.pal, d.rsa_true)[0, 1]
        ax = fig.add_subplot(gs[0, col])
        H, xe, ye = np.histogram2d(np.clip(d.pal, 0, 1), d.rsa_true, bins=[bins, bins])
        pc = ax.pcolormesh(xe, ye, H.T, norm=LogNorm(vmin=1, vmax=max(H.max(), 10)),
                           cmap="Blues", shading="auto", rasterized=True)
        ax.plot([0, 1], [0, 1], "--", color="#20262b", lw=0.9)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_title("(%s) %s   (r = %.2f)" % ("ab"[col], name, r), loc="left",
                     fontsize=8.6)
        ax.set_xlabel("Predicted RSA (one value per residue)")
        if col == 0:
            ax.set_ylabel("Structure-derived RSA\nof the group (1 \u2212 BF)")
        cb = fig.colorbar(pc, ax=ax, pad=0.02, fraction=0.046)
        cb.set_label("groups (log scale)", fontsize=7.6)
        cb.ax.tick_params(labelsize=7)

    t = t.sort_values("pal_r", ascending=False)
    x = np.arange(len(t))
    cols = [RUST if g_ in BACKBONE else TEAL for g_ in t.group]
    c = fig.add_subplot(gs[1, 0])
    c.bar(x, t.pal_r, color=cols)
    c.axhline(0.528, color=SLATE, ls="--", lw=1.0)
    c.text(-0.4, 0.468, "all groups pooled, r = 0.53", fontsize=6.8,
           color=SLATE, va="top")
    c.set_xticks(x); c.set_xticklabels(t.group, fontsize=6.8)
    c.set_ylabel("Pearson r, predicted vs\nstructure-derived group burial")
    c.set_xlabel("Functional-group type")
    c.set_ylim(0, 0.80); c.grid(axis="y", alpha=0.25, lw=0.6); c.set_axisbelow(True)
    c.set_title("(c)", loc="left")

    d_ = fig.add_subplot(gs[1, 1])
    d_.bar(x, t.pal_mae, color=cols)
    d_.axhline(0.113, color=SLATE, ls="--", lw=1.0)
    d_.text(-0.4, 0.246,
            "dashed line: smallest error any predictor that gives\n"
            "one value per residue could reach", fontsize=6.4, color=SLATE,
            va="top", linespacing=1.4)
    d_.set_xticks(x); d_.set_xticklabels(t.group, fontsize=6.8)
    d_.set_ylabel("Mean absolute error\n(RSA units)")
    d_.set_xlabel("Functional-group type")
    d_.set_ylim(0, 0.26); d_.grid(axis="y", alpha=0.25, lw=0.6); d_.set_axisbelow(True)
    d_.set_title("(d)", loc="left")
    save(fig, "Fig6_buried_fraction")


# ============================== predicted vs structure-derived, three panels
def fig_scatter3():
    p1 = Image.open(f"{R}/figures/rhpy_comparison/rhpy_predicted_vs_actual.png").convert("RGB")
    p2 = Image.open(f"{R}/figures/rhpy_comparison/hpya_and_bf_predicted_vs_actual.png").convert("RGB")
    W = 2000
    p1 = p1.resize((int(p1.width * (W * 0.55) / p1.width),
                    int(p1.height * (W * 0.55) / p1.width)), Image.LANCZOS)
    p2 = p2.resize((W, int(p2.height * W / p2.width)), Image.LANCZOS)
    pad = 40
    canvas = Image.new("RGB", (W, p1.height + p2.height + pad + 60), "white")
    canvas.paste(p1, ((W - p1.width) // 2, 50))
    canvas.paste(p2, (0, p1.height + pad + 60))
    fig, ax = plt.subplots(figsize=(7.0, 7.0 * canvas.height / canvas.width))
    ax.imshow(np.asarray(canvas)); ax.axis("off")
    yb = (p1.height + pad + 55) / canvas.height
    ax.text(0.20, 0.995, "(a)", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")
    ax.text(0.005, 1 - yb, "(b)", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")
    ax.text(0.515, 1 - yb, "(c)", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")
    save(fig, "Fig7_predicted_vs_actual")


fig_distribution(); fig_buried(); fig_scatter3()
print("done")
