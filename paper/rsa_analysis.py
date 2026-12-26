"""Per-functional-group accuracy of the sequence-based buried fraction."""
import json, numpy as np, pandas as pd

g = pd.read_parquet("/home/claude/newdata/menv_groups.parquet")
g["chain_uid"] = g["chain_uid"].astype(str)
g["group_type"] = g["group_type"].astype(str)
print("groups:", len(g), " chains:", g.chain_uid.nunique())

# ---------------- predicted RSA (PaleAle 6.0), one value per residue
pred = json.load(open("/mnt/user-data/uploads/rsa_predictions_raw.json"))
ids, poss, vals = [], [], []
for rec in pred:
    v = rec["true_pred"]
    ids.extend([rec["id"]] * len(v))
    poss.extend(range(1, len(v) + 1))
    vals.extend(v)
p = pd.DataFrame({"chain_uid": ids, "fasta_pos": np.asarray(poss, dtype=np.int32),
                  "rsa_paleale": np.asarray(vals, dtype=np.float32)})
print("PaleAle rows:", len(p), " chains:", p.chain_uid.nunique())

# ---------------- E-pRSA
ep = pd.read_csv("/home/claude/newdata/eprsa/combined_epRSA_15_files.tsv",
                 sep="\t", dtype=str, engine="python", on_bad_lines="skip")
col = ep.columns[-1]
parts = ep[col].str.strip('"').str.split("\t", expand=True)
ep = pd.DataFrame({"chain_uid": parts[0],
                   "fasta_pos": pd.to_numeric(parts[1], errors="coerce"),
                   "aa": parts[2],
                   "rsa_eprsa": pd.to_numeric(parts[3], errors="coerce")})
ep = ep.dropna(subset=["fasta_pos", "rsa_eprsa"])
ep["fasta_pos"] = ep["fasta_pos"].astype(np.int32)
ep["rsa_eprsa"] = ep["rsa_eprsa"].astype(np.float32)
print("E-pRSA rows:", len(ep), " chains:", ep.chain_uid.nunique())

# ---------------- join
m = g.merge(p, on=["chain_uid", "fasta_pos"], how="inner")
print("matched to PaleAle:", len(m))
m = m.merge(ep[["chain_uid", "fasta_pos", "rsa_eprsa"]], on=["chain_uid", "fasta_pos"],
            how="left")
print("also matched to E-pRSA:", int(m.rsa_eprsa.notna().sum()))

m["rsa_true"] = np.clip(1.0 - m.buried_fraction, 0.0, 1.0)
m["pal"] = np.clip(m.rsa_paleale, 0.0, 1.0)
m["epr"] = np.clip(m.rsa_eprsa, 0.0, 1.0)

BACKBONE = {"AM", "CM", "AP"}


def metrics(df, pcol):
    d = df.dropna(subset=[pcol])
    if len(d) < 3:
        return dict(n=len(d), r=np.nan, mae=np.nan, bias=np.nan)
    r = np.corrcoef(d[pcol], d.rsa_true)[0, 1]
    return dict(n=len(d), r=r,
                mae=float(np.mean(np.abs(d[pcol] - d.rsa_true))),
                bias=float(np.mean(d[pcol] - d.rsa_true)))


rows = []
for gt, d in m.groupby("group_type", observed=True):
    a = metrics(d, "pal"); b = metrics(d, "epr")
    rows.append([gt, a["n"], a["r"], a["mae"], a["bias"], b["r"], b["mae"], b["bias"],
                 "backbone" if gt in BACKBONE else "side chain"])
t = pd.DataFrame(rows, columns=["group", "n", "pal_r", "pal_mae", "pal_bias",
                                "ep_r", "ep_mae", "ep_bias", "kind"])
t = t.sort_values("n", ascending=False)
pd.set_option("display.width", 220)
print("\n=== per functional-group type ===")
print(t.to_string(index=False, float_format=lambda x: "%.4f" % x))

print("\n=== pooled ===")
for name, c in (("PaleAle 6.0", "pal"), ("E-pRSA", "epr")):
    a = metrics(m, c)
    print("  %-12s n=%d  r=%.4f  MAE=%.4f  bias=%+.4f"
          % (name, a["n"], a["r"], a["mae"], a["bias"]))

# ceiling: best achievable by one value per residue (mean, and median)
m["res_key"] = m.chain_uid + "|" + m.fasta_pos.astype(str)
gb = m.groupby("res_key", observed=True)["rsa_true"]
mean_pred = gb.transform("mean")
med_pred = gb.transform("median")
print("  ceiling MAE (per-residue mean)  : %.4f" % np.mean(np.abs(mean_pred - m.rsa_true)))
print("  ceiling MAE (per-residue median): %.4f" % np.mean(np.abs(med_pred - m.rsa_true)))
print("  baseline MAE (global group mean): %.4f"
      % np.mean(np.abs(m.groupby("group_type", observed=True)["rsa_true"]
                       .transform("mean") - m.rsa_true)))

# backbone vs side chain
for kind, sel in (("backbone (AM, CM, AP)", m.group_type.isin(BACKBONE)),
                  ("side-chain groups", ~m.group_type.isin(BACKBONE))):
    d = m[sel]
    a = metrics(d, "pal")
    print("  %-24s n=%9d  r=%.4f  MAE=%.4f  bias=%+.4f  mean true RSA=%.3f"
          % (kind, a["n"], a["r"], a["mae"], a["bias"], d.rsa_true.mean()))

t.to_csv("/home/claude/newdata/rsa_by_group.csv", index=False)
m[["chain_uid", "fasta_pos", "group_type", "rsa_true", "pal", "epr", "rhpy"]].to_parquet(
    "/home/claude/newdata/rsa_joined.parquet", index=False)
print("\nsaved rsa_by_group.csv and rsa_joined.parquet")
