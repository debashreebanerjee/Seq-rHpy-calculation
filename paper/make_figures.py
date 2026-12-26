"""Figures of the manuscript, rebuilt from the result files.

Usage:
    python paper/make_figures.py <RESULTS_dir> <EXPERIMENTS_dir> [output_dir]

<RESULTS_dir>     the RESULTS folder written by the pipeline (00_SUMMARY.json,
                  01_model_selection/, 02_contact_prediction_S4/, 03_neighbour_lists/,
                  04_rhpy_comparison/, figures/)
<EXPERIMENTS_dir> the folder holding exp1_baselines/ ... exp6_reproducibility/
[output_dir]      where the figures are written (default: paper/figures)
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.labelsize": 9.5, "axes.titlesize": 10, "axes.titleweight": "bold",
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "savefig.dpi": 600,
})
import os

if len(sys.argv) < 3:
    print(__doc__)
    raise SystemExit(2)
R = sys.argv[1].rstrip("/")
E = sys.argv[2].rstrip("/")
OUT = (sys.argv[3].rstrip("/") if len(sys.argv) > 3
       else os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")) + "/"
os.makedirs(OUT, exist_ok=True)

TEAL = "#1b7f79"; RUST = "#c0532f"; SLATE = "#4a5a66"; GREY = "#b8c2c9"; AMBER = "#d9a441"
LTEAL = "#d8ece9"; LRUST = "#f7e2d9"; LGREY = "#eef1f3"


def save(fig, name):
    fig.savefig(OUT + name + ".png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT + name + ".pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ===================================================== Figure 1: pipeline
def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 6.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 112); ax.axis("off")

    def box(x, y, w, h, txt, fc, ec, fs=7.4, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.45, color="#20262b")

    def arrow(x1, y1, x2, y2, c=SLATE, lw=0.9):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, shrinkA=0, shrinkB=0))

    def elbow(pts, c=SLATE, lw=0.9):
        xs_, ys_ = zip(*pts[:-1])
        ax.plot(xs_, ys_, color=c, lw=lw, solid_capstyle="round")
        arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], c, lw)

    ax.add_patch(FancyBboxPatch((0.5, 22.0), 99, 89, boxstyle="round,pad=0,rounding_size=1",
                                fc="#fbfcfc", ec=TEAL, lw=0.8, ls=(0, (4, 2))))
    ax.text(2.2, 108.2, "SEQUENCE-BASED PREDICTION", fontsize=7.4, fontweight="bold", color=TEAL)
    ax.add_patch(FancyBboxPatch((0.5, 0.5), 99, 19.5, boxstyle="round,pad=0,rounding_size=1",
                                fc="#fbfcfc", ec=RUST, lw=0.8, ls=(0, (4, 2))))
    ax.text(2.2, 17.2, "STRUCTURE-BASED REFERENCE (used only for evaluation)",
            fontsize=7.4, fontweight="bold", color=RUST)

    LX, RX, W, H = 4.0, 55.0, 41.0, 9.0
    box(29.5, 98.0, 41.0, 7.0, "Protein sequence (single chain)", LGREY, SLATE, 8.4, True)
    arrow(42.0, 97.8, 28.0, 92.4); arrow(58.0, 97.8, 72.0, 92.4)

    left = [(83.4, "ESM-2 (frozen, 650 M parameters)\n660 attention maps per residue pair"),
            (70.8, "Residue-pair model\nP(d \u2264 4.55 \u00c5) and P(d \u2264 4.75 \u00c5)\nfor every residue pair"),
            (58.2, "Atom-pair model, 40 features per pair\nof heavy atoms; chemical connectivity\ntaken from the sequence"),
            (45.6, "Inner list (\u2264 4.55 \u00c5, weight 1) and\nouter shell (4.55\u20134.75 \u00c5, weight 0.479)"),
            (33.0, "Non-redundant environment of each\nfunctional group  \u2192  Hpy$_A$ = $\\Sigma_b$ RF$_b$ $w_b$")]
    for i, (yy, t) in enumerate(left):
        box(LX, yy, W, H, t, LTEAL, TEAL)
        if i:
            arrow(LX + W / 2, left[i - 1][0] - 0.2, LX + W / 2, yy + H + 1.4)

    right = [(83.4, "PaleAle 6.0\nrelative solvent accessibility (RSA)\nfor every residue"),
             (70.8, "Buried fraction of the group\nBF = 1 \u2212 RSA, clipped to [0, 1]")]
    for i, (yy, t) in enumerate(right):
        box(RX, yy, W, H, t, LTEAL, TEAL)
        if i:
            arrow(RX + W / 2, right[i - 1][0] - 0.2, RX + W / 2, yy + H + 1.4)
    box(RX, 33.0, W, H,
        "Tables of the MENV method:\nRekker fragment constants RF$_b$\nand reference values Hpy$_S$",
        "#fdf6e3", AMBER, 7.4)
    arrow(RX - 0.4, 37.5, LX + W + 0.4, 37.5, AMBER)

    box(8.0, 24.0, 73.0, 7.2,
        "rHpy1 = (1 \u2212 BF) + BF $\\cdot$ Hpy$_A$ / Hpy$_S$   for every functional group",
        "#e4edf7", "#2f6ca8", 8.1, True)
    arrow(LX + W / 2, 32.8, LX + W / 2, 31.6, "#2f6ca8")
    arrow(RX + W / 2, 32.8, RX + W / 2, 31.6, "#2f6ca8")
    elbow([(RX + W + 0.4, 75.3), (98.2, 75.3), (98.2, 27.6), (81.4, 27.6)], "#2f6ca8")

    yr, hr = 3.0, 11.0
    xs2 = [2.5, 27.0, 51.5, 76.0]
    lab2 = ["Experimental\n3D structure (PDB)",
            "MENV program\n(GEPOL surface, real\ninteratomic distances)",
            "Structure-derived rHpy1\nfor every functional group",
            "Comparison\nPearson r, MAE, bias"]
    for i, (x, t) in enumerate(zip(xs2, lab2)):
        box(x, yr, 21.5, hr, t, LRUST if i < 3 else "#dfeeec",
            RUST if i < 3 else TEAL, 7.0, bold=(i == 3))
    for x in xs2[:-1]:
        arrow(x + 21.7, yr + hr / 2, x + 24.3, yr + hr / 2)
    elbow([(74.0, 23.8), (74.0, 21.0), (86.8, 21.0), (86.8, 14.3)], "#2f6ca8")
    ax.text(48.0, 20.6, "predicted values", fontsize=7.0, color="#2f6ca8", style="italic")
    save(fig, "Fig1_pipeline")


# ======================================== Figure 2: microenvironment definition
def fig2():
    fig = plt.figure(figsize=(7.1, 3.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.08, 1.22], wspace=0.34,
                          left=0.015, right=0.985, top=0.86, bottom=0.03)

    # ---------------- (a) two shells
    a = fig.add_subplot(gs[0]); a.set_aspect("equal"); a.axis("off")
    a.set_xlim(-13, 13); a.set_ylim(-16.5, 11.5)
    a.set_title("(a) Two shells around an atom", loc="left", fontsize=8.4, pad=5)
    a.add_patch(plt.Circle((0, 0), 9.6, fc=LRUST, ec=RUST, lw=1.0))
    a.add_patch(plt.Circle((0, 0), 7.4, fc=LTEAL, ec=TEAL, lw=1.0))
    a.plot(0, 0, "o", color="#20262b", ms=7)
    a.text(0.9, -1.9, "atom $a$", ha="left", va="center", fontsize=7.2)
    for x, y in [(-3.4, 2.6), (2.9, 3.6), (4.0, -4.2)]:
        a.plot(x, y, "o", color=TEAL, ms=5.5)
    for x, y in [(-8.2, -2.6), (3.1, 8.1)]:
        a.plot(x, y, "o", color=RUST, ms=5.5)
    a.plot(11.6, 5.4, "o", color=GREY, ms=5.5)
    a.annotate("", xy=(-5.23, 5.23), xytext=(0, 0),
               arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8))
    a.annotate("4.55 \u00c5", xy=(-5.23, 5.23), xytext=(-12.6, 8.0), fontsize=7.0,
               color=TEAL, ha="left",
               arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.6))
    a.annotate("4.75 \u00c5", xy=(-6.79, 6.79), xytext=(-12.6, 10.3), fontsize=7.0,
               color=RUST, ha="left",
               arrowprops=dict(arrowstyle="-", color=RUST, lw=0.6))
    for yy, col, lab in [(-12.2, TEAL, "$w_b$ = 1 (inner shell)"),
                         (-14.0, RUST, "$w_b$ = 0.479 (outer shell)"),
                         (-15.8, "#8d99a3", "$w_b$ = 0 (beyond 4.75 \u00c5)")]:
        a.plot(-12.0, yy, "o", color=col, ms=5.0)
        a.text(-10.6, yy, lab, fontsize=6.9, va="center")

    # ---------------- (b) group environment
    b = fig.add_subplot(gs[1]); b.set_aspect("equal"); b.axis("off")
    b.set_xlim(-11.5, 11.5); b.set_ylim(-16.0, 9.0)
    b.set_title("(b) Group environment", loc="left", fontsize=8.4, pad=5)
    nx, axx = -4.6, 4.6
    for x in (nx, axx):
        b.add_patch(plt.Circle((x, 0), 7.6, fill=False, ec="#7aa9d6", lw=0.8, ls=(0, (3, 2))))
    b.plot([nx, axx], [0, 0], color="#20262b", lw=1.5)
    b.plot([nx - 4.6, nx], [-3.8, 0], color="#20262b", lw=1.2)
    for x, lab in [(nx, "N"), (axx, "C$\\alpha$")]:
        b.plot(x, 0, "o", color="#20262b", ms=7.5)
        b.text(x, 1.6, lab, fontsize=8, fontweight="bold", ha="center")
    for yy, lab in [(5.2, "$b_1$"), (-5.2, "$b_2$")]:
        b.plot(0.0, yy, "o", color=TEAL, ms=6.5)
        b.text(0.9, yy, lab, fontsize=7.4, color=TEAL, fontweight="bold", va="center")
    for yy, lab in [(4.2, "$b_3$"), (-4.2, "$b_4$")]:
        b.plot(9.0, yy, "o", color=AMBER, ms=6.5)
        b.text(9.9, yy, lab, fontsize=7.4, color="#9c7318", fontweight="bold", va="center")
    b.text(-9.8, -5.6, "rest of the\nresidue", fontsize=6.8, color=SLATE,
           ha="center", va="top", linespacing=1.3)
    b.text(0.0, -11.2,
           "$b_1$ and $b_2$ lie inside the shell of both atoms\n"
           "of the group; each is counted once, with its\n"
           "largest weight $w_b$",
           fontsize=6.9, ha="center", va="top", linespacing=1.7)

    # ---------------- (c) worked example
    c = fig.add_subplot(gs[2]); c.axis("off")
    c.set_xlim(0, 1); c.set_ylim(0, 1)
    c.set_title("(c) Worked example: backbone amide (AM)\n     of Trp1 in chain 12CA_A",
                loc="left", fontsize=8.4, pad=5, linespacing=1.5)
    cols = [0.00, 0.30, 0.50, 0.75, 1.00]
    al = ["left", "left", "center", "right", "right"]
    hdr = ["Atom", "Shell", "$w_b$", "RF$_b$", "RF$_b\\,w_b$"]
    rows = [["Gly2 N", "inner", "1", "\u22120.550", "\u22120.550"],
            ["Gly2 C$\\alpha$", "inner", "1", "+0.530", "+0.530"],
            ["Gly2 C", "inner", "1", "0.000", "0.000"],
            ["Gly2 O", "inner", "1", "\u22121.010", "\u22121.010"]]
    for x, aa, t in zip(cols, al, hdr):
        c.text(x, 0.90, t, fontsize=6.9, ha=aa, va="center", fontweight="bold")
    c.plot([-0.01, 1.01], [0.795, 0.795], color="#20262b", lw=0.8, clip_on=False)
    for i, r in enumerate(rows):
        yy = 0.735 - i * 0.075
        for x, aa, t in zip(cols, al, r):
            c.text(x, yy, t, fontsize=6.9, ha=aa, va="center")
    c.plot([-0.01, 1.01], [0.425, 0.425], color="#20262b", lw=0.6, clip_on=False)
    c.text(0.0, 0.372, "Hpy$_A$", fontsize=6.9, fontweight="bold", va="center")
    c.text(1.0, 0.372, "\u22121.030", fontsize=6.9, fontweight="bold",
           ha="right", va="center")
    c.plot([-0.01, 1.01], [0.318, 0.318], color="#20262b", lw=0.8, clip_on=False)
    c.text(0.0, 0.255,
           "BF = 1 \u2212 0.489 = 0.511,  Hpy$_S$ = \u22128.314\n"
           "rHpy1 = (1 \u2212 0.511)\n"
           "          + 0.511 \u00d7 (\u22121.030)/(\u22128.314) = 0.552\n"
           "structure-derived value: 0.576",
           fontsize=6.9, va="top", linespacing=1.8)
    save(fig, "Fig2_definition")


# ============================== Figure 3: contact-shell prediction (test set)
def fig3():
    d = pd.read_csv(f"{R}/02_contact_prediction_S4/s4_metrics_by_stratum.csv")
    d = d[d.stratum == "all"].set_index("task")
    res = d.loc["residue_le_4p55_selected"]; atm = d.loc["atom_inner_le_4p55"]
    metrics = ["average_precision_hist", "precision", "recall", "f1"]
    names = ["Average\nprecision", "Precision", "Recall", "F1"]
    rv = [float(res[m]) for m in metrics]
    av = [float(atm[m]) for m in metrics]

    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    x = np.arange(len(names)); w = 0.36
    b1 = ax.bar(x - w / 2, rv, w, color=TEAL, label="Residue pairs (14,823 chains)")
    b2 = ax.bar(x + w / 2, av, w, color="#2f6ca8", label="Heavy-atom pairs (14,823 chains)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                f"{b.get_height():.3f}", ha="center", fontsize=7.2)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("Value of the metric (0\u20131)")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower left", fontsize=7.4,
              bbox_to_anchor=(0.0, 1.01, 1.0, 0.1), mode="expand", borderaxespad=0, ncol=2)
    ax.text(0.0, -0.235, "Fraction of pairs that are genuine contacts: "
            "2.65 % of residue pairs, 0.38 % of heavy-atom pairs",
            transform=ax.transAxes, fontsize=7.0, color=SLATE)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "Fig3_contact_prediction")


# ============================== Figure 4: buried fraction by functional group
def fig4():
    # Values of the RSA comparison (PaleAle 6.0 vs structure-derived group burial)
    rows = [  # code, n, pearson r, MAE
        ("CM", 3634837, 0.404, 0.207), ("AM", 3472684, 0.461, 0.183),
        ("HP", 2585138, 0.705, 0.138), ("OL", 499486, 0.708, 0.146),
        ("RS", 424282, 0.606, 0.131), ("CO", 414612, 0.709, 0.146),
        ("AD", 311180, 0.693, 0.148), ("AS", 204596, 0.544, 0.228),
        ("AP", 185807, 0.405, 0.208), ("GS", 169412, 0.632, 0.181),
        ("PH", 145302, 0.536, 0.144), ("HS", 83842, 0.636, 0.171),
        ("TE", 66719, 0.665, 0.118), ("TD", 54001, 0.520, 0.074),
        ("TO", 27848, 0.664, 0.112)]
    df = pd.DataFrame(rows, columns=["g", "n", "r", "mae"]).sort_values("r", ascending=False)
    backbone = {"AM", "CM", "AP"}
    cols = [RUST if g in backbone else TEAL for g in df.g]

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    fig.subplots_adjust(wspace=0.30)
    a, b = axs
    x = np.arange(len(df))
    a.bar(x, df.r, color=cols)
    a.axhline(0.528, color=SLATE, ls="--", lw=1.0)
    a.text(len(df) - 0.4, 0.548, "all groups pooled, r = 0.53", fontsize=6.8, color=SLATE, ha="right")
    a.set_xticks(x); a.set_xticklabels(df.g, fontsize=6.8)
    a.set_ylabel("Pearson r, predicted vs\nstructure-derived group burial")
    a.set_xlabel("Functional-group type")
    a.set_ylim(0, 0.80); a.grid(axis="y", alpha=0.25, lw=0.6); a.set_axisbelow(True)
    a.set_title("(a)", loc="left")

    b.bar(x, df.mae, color=cols)
    b.axhline(0.124, color=SLATE, ls="--", lw=1.0)
    b.text(-0.4, 0.246, "dashed line: smallest error any predictor that gives\n"
           "one value per residue could reach", fontsize=6.4, color=SLATE,
           va="top", linespacing=1.4)
    b.set_xticks(x); b.set_xticklabels(df.g, fontsize=6.8)
    b.set_ylabel("Mean absolute error\n(buried-fraction units)")
    b.set_xlabel("Functional-group type")
    b.set_ylim(0, 0.26); b.grid(axis="y", alpha=0.25, lw=0.6); b.set_axisbelow(True)
    b.set_title("(b)", loc="left")

    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color=TEAL, label="side-chain groups"),
                      Patch(color=RUST, label="backbone groups")],
             frameon=False, fontsize=6.8, loc="upper right", ncol=2,
             bbox_to_anchor=(1.02, 1.0))
    save(fig, "Fig4_buried_fraction")


# ====================== Figure 5: rHpy1 and HpyA predicted vs structure-derived
def fig5():
    from PIL import Image
    p1 = f"{R}/figures/rhpy_comparison/rhpy_predicted_vs_actual.png"
    p2 = f"{R}/figures/rhpy_comparison/hpya_and_bf_predicted_vs_actual.png"
    im1 = Image.open(p1).convert("RGB")
    im2 = Image.open(p2).convert("RGB")
    # left half of the second image = HpyA panel
    w2, h2 = im2.size
    im2 = im2.crop((0, 0, int(w2 * 0.52), h2))
    H = 1500
    im1 = im1.resize((int(im1.width * H / im1.height), H), Image.LANCZOS)
    im2 = im2.resize((int(im2.width * H / im2.height), H), Image.LANCZOS)
    pad = 60
    canvas = Image.new("RGB", (im1.width + im2.width + pad, H + 70), "white")
    canvas.paste(im1, (0, 70)); canvas.paste(im2, (im1.width + pad, 70))
    canvas.save(OUT + "_f5_raw.png")

    fig, ax = plt.subplots(figsize=(7.2, 7.2 * canvas.height / canvas.width))
    ax.imshow(np.asarray(canvas)); ax.axis("off")
    ax.text(0.005, 0.985, "(a)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
    ax.text(im1.width / canvas.width + 0.012, 0.985, "(b)", transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="top")
    save(fig, "Fig5_rhpy_scatter")
    os.remove(OUT + "_f5_raw.png")


# ============================== Figure 6: where the error comes from
def fig6():
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], hspace=0.72, wspace=0.32)

    # (a) per group type, pipeline + two structure-informed diagnostics
    a = fig.add_subplot(gs[0, :])
    m = pd.read_csv(f"{E}/exp4_functional_groups/metrics_by_group_type_all_methods.csv")
    n = pd.read_csv(f"{E}/exp4_functional_groups/TABLE_pipeline_by_group_type.csv")[
        ["group_type", "n_groups"]]
    piv = m.pivot_table(index="group_code", columns="method", values="pearson_r")
    piv = piv.join(n.set_index("group_type")).sort_values("n_groups", ascending=False)
    x = np.arange(len(piv)); w = 0.27
    a.bar(x - w, piv["PIPELINE (sequence only)"], w, color=TEAL, label="sequence only (this work)")
    a.bar(x, piv["ORACLE: predicted contacts + actual BF"], w, color="#2f6ca8",
          label="structure burial + predicted contacts")
    a.bar(x + w, piv["ORACLE: true contacts + predicted BF"], w, color=AMBER,
          label="structure contacts + predicted burial")
    a.set_xticks(x); a.set_xticklabels(piv.index, fontsize=8)
    a.set_ylabel("Pearson r with structure-\nderived rHpy1")
    a.set_xlabel("Functional-group type (ordered by number of groups)")
    a.set_ylim(0, 1.0)
    a.legend(frameon=False, fontsize=6.9, ncol=3, loc="lower left",
             bbox_to_anchor=(0.055, 1.01, 0.945, 0.12), mode="expand", borderaxespad=0)
    a.grid(axis="y", alpha=0.25, lw=0.6); a.set_axisbelow(True)
    a.text(-0.055, 1.165, "(a)", transform=a.transAxes, fontsize=10, fontweight="bold")

    # (b) ablation ladder
    b = fig.add_subplot(gs[1, 0])
    ab = pd.read_csv(f"{E}/exp3_ablation/ablation_metrics.csv")
    ab = ab[ab.family.str.startswith("physics")].set_index("column")
    keys = ["phys_sequence_only", "phys_neighbours_only", "phys_burial_only", "rhpy"]
    labs = ["amino acid type\nonly", "+ predicted\nneighbours",
            "+ predicted\nburial", "both (full\npipeline)"]
    vals = [float(ab.loc[k, "pearson_r"]) for k in keys]
    cols = [GREY, AMBER, "#2f6ca8", TEAL]
    bars = b.bar(np.arange(4), vals, 0.6, color=cols)
    for bb in bars:
        b.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.012,
               f"{bb.get_height():.3f}", ha="center", fontsize=7.4)
    b.set_xticks(np.arange(4))
    b.set_xticklabels(labs, fontsize=7.0)
    b.set_ylabel("Pearson r with structure-\nderived rHpy1")
    b.set_ylim(0, 0.62); b.grid(axis="y", alpha=0.25, lw=0.6); b.set_axisbelow(True)
    b.set_title("(b)", loc="left")

    # (c) accuracy vs predicted burial
    c = fig.add_subplot(gs[1, 1])
    rs = pd.read_csv(f"{R}/04_rhpy_comparison/by_predicted_rsa.csv")
    xr = np.arange(len(rs))
    c.bar(xr, rs.pearson_r, 0.6, color=TEAL, label="Pearson r")
    c.plot(xr, rs.bias, "o--", color=RUST, ms=4, lw=1.0, label="bias (predicted \u2212 reference)")
    c.axhline(0, color="#20262b", lw=0.6)
    c.set_xticks(xr)
    c.set_xticklabels(["0\u20130.05", "0.05\u20130.2", "0.2\u20130.4", "0.4\u20130.6", "0.6\u20131"],
                      fontsize=7.4, rotation=20)
    c.set_xlabel("Predicted relative solvent accessibility")
    c.set_ylabel("Pearson r  /  bias\n(rHpy1 units)")
    c.set_ylim(-0.15, 0.75); c.legend(frameon=False, fontsize=7.4, loc="upper right")
    c.grid(axis="y", alpha=0.25, lw=0.6); c.set_axisbelow(True)
    c.set_title("(c)", loc="left")
    save(fig, "Fig6_error_sources")


# ================================================== Supplementary figures
def figS():
    # S1: residue + atom model comparison on the held-out validation subset
    rm = pd.read_csv(f"{R}/01_model_selection/s2_validation/residue_model_comparison.csv")
    rm = rm[(rm.probabilities == "cal") & (rm.task == "residue_le_4p55")]
    am = pd.read_csv(f"{R}/01_model_selection/s2_validation/atom_system_comparison.csv")
    am = am[(am.probabilities == "cal") & (am.task == "atom_inner_le_4p55")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    axs[0].bar(rm.model, rm.average_precision, 0.55, color=TEAL)
    for i, v in enumerate(rm.average_precision):
        axs[0].text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=7.4)
    axs[0].set_ylabel("Average precision\n(residue pairs \u2264 4.55 \u00c5)")
    axs[0].set_xlabel("Residue-pair model")
    axs[0].set_ylim(0, 0.95); axs[0].set_title("(a)", loc="left")
    axs[0].grid(axis="y", alpha=0.25, lw=0.6); axs[0].set_axisbelow(True)
    am2 = am[am.atom_model != "D0"]
    axs[1].bar(am2.atom_model, am2.average_precision, 0.55, color="#2f6ca8")
    for i, v in enumerate(am2.average_precision):
        axs[1].text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=7.4)
    axs[1].set_ylabel("Average precision\n(heavy-atom pairs \u2264 4.55 \u00c5)")
    axs[1].set_xlabel("Atom-pair model")
    axs[1].set_ylim(0, 0.85); axs[1].set_title("(b)", loc="left")
    axs[1].grid(axis="y", alpha=0.25, lw=0.6); axs[1].set_axisbelow(True)
    save(fig, "FigS1_model_selection")

    # S2: robustness
    ms = pd.read_csv(f"{E}/exp5_robustness/metrics_by_stratum.csv")
    ms = ms[ms.method == "PIPELINE (sequence only)"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ib = ms[ms.stratum == "identity_bin_train"]
    order_i = ["<30%", "30-50%", "50-70%", "70-90%", "90-95%", ">=95%"]
    ib = ib.set_index("stratum_value").reindex([o for o in order_i if o in set(ib.stratum_value)])
    axs[0].bar(range(len(ib)), ib.pearson_r, 0.6, color=TEAL,
               yerr=[ib.pearson_r - ib.pearson_r_lo, ib.pearson_r_hi - ib.pearson_r],
               capsize=2, error_kw=dict(lw=0.8))
    axs[0].axhline(0.5233, color=SLATE, ls="--", lw=1.0)
    axs[0].set_xticks(range(len(ib))); axs[0].set_xticklabels(ib.index, rotation=25, fontsize=7.4)
    axs[0].set_xlabel("Maximum sequence identity to any training chain")
    axs[0].set_ylabel("Pearson r with structure-\nderived rHpy1")
    axs[0].set_ylim(0, 0.65); axs[0].set_title("(a)", loc="left")
    axs[0].grid(axis="y", alpha=0.25, lw=0.6); axs[0].set_axisbelow(True)

    lb = ms[ms.stratum == "length_bin"]
    order_l = ["<100", "100-199", "200-299", "300-499", ">=500"]
    lb = lb.set_index("stratum_value").reindex([o for o in order_l if o in set(lb.stratum_value)])
    axs[1].bar(range(len(lb)), lb.pearson_r, 0.6, color="#2f6ca8",
               yerr=[lb.pearson_r - lb.pearson_r_lo, lb.pearson_r_hi - lb.pearson_r],
               capsize=2, error_kw=dict(lw=0.8))
    axs[1].axhline(0.5233, color=SLATE, ls="--", lw=1.0)
    axs[1].set_xticks(range(len(lb))); axs[1].set_xticklabels(lb.index, rotation=25, fontsize=7.4)
    axs[1].set_xlabel("Chain length (residues)")
    axs[1].set_ylabel("Pearson r with structure-\nderived rHpy1")
    axs[1].set_ylim(0, 0.65); axs[1].set_title("(b)", loc="left")
    axs[1].grid(axis="y", alpha=0.25, lw=0.6); axs[1].set_axisbelow(True)
    save(fig, "FigS2_robustness")


fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); figS()
print("done")
